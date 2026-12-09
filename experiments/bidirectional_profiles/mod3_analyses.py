"""Module 3 — Analyses of Module 1 (SWORDS 3a), Module 2 (CoarseWSD 3b), and power-law fits (3c)."""
from collections import defaultdict
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm as normal_dist
import torch

from library.taggers.linear import folds as stratified_folds
from experiments.bidirectional_profiles.common import CAT_NAMES, atomic_torch_save

MODE_NAMES = ("recv_vis", "emit_vis", "emit_msk")
CELL_NAMES = ("FORM", "MEANING", "PURE_FORM")


# ---------------------------------------------------------------------------
# Exact 1-random-intercept REML linear mixed model: y ~ X beta + u_group + e
# ---------------------------------------------------------------------------

def fit_reml_random_intercept(y, X, groups, col_names):
    """Exact REML fit for y = X beta + u_g + eps with u_g ~ N(0, sigma_u^2), eps ~ N(0, sigma_e^2)."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    groups = np.asarray(groups)
    N, p = X.shape
    if N <= p + 2:
        return {"ok": False, "reason": f"insufficient rows N={N}, p={p}"}

    # Group indices
    uniq_g, g_inv = np.unique(groups, return_inverse=True)
    n_g = len(uniq_g)
    grp_rows = [np.where(g_inv == g)[0] for g in range(n_g)]
    grp_sizes = np.array([len(r) for r in grp_rows], dtype=np.float64)
    Xg_list = [X[r] for r in grp_rows]
    yg_list = [y[r] for r in grp_rows]
    Xg_sum = [xg.sum(axis=0) for xg in Xg_list]
    yg_sum = [float(yg.sum()) for yg in yg_list]

    def _eval(tau):
        XtViX = np.zeros((p, p), dtype=np.float64)
        XtViy = np.zeros(p, dtype=np.float64)
        logdet_V = 0.0
        for g in range(n_g):
            ng = grp_sizes[g]
            c = tau / (1.0 + ng * tau)
            logdet_V += math.log(1.0 + ng * tau)
            Xg, yg = Xg_list[g], yg_list[g]
            xs, ys = Xg_sum[g], yg_sum[g]
            XtViX += Xg.T @ Xg - c * np.outer(xs, xs)
            XtViy += Xg.T @ yg - c * ys * xs
        sign, logdet_XtViX = np.linalg.slogdet(XtViX)
        if sign <= 0:
            return 1e30, None, None, None
        beta = np.linalg.solve(XtViX, XtViy)
        rtr = 0.0
        for g in range(n_g):
            ng = grp_sizes[g]
            c = tau / (1.0 + ng * tau)
            rg = yg_list[g] - Xg_list[g] @ beta
            rs = float(rg.sum())
            rtr += float(rg @ rg) - c * rs * rs
        sigma2_e = max(1e-12, rtr / (N - p))
        nll = 0.5 * (logdet_V + logdet_XtViX + (N - p) * math.log(sigma2_e))
        return nll, beta, sigma2_e, XtViX

    # Optimize over log(tau) + check boundary tau=0
    res = minimize_scalar(lambda lt: _eval(math.exp(lt))[0], bounds=(-16.0, 8.0), method="bounded")
    tau_opt = math.exp(res.x)
    nll_opt, beta, s2_e, XtViX = _eval(tau_opt)
    nll_0, beta0, s2_e0, XtViX0 = _eval(0.0)
    if nll_0 <= nll_opt:
        tau_opt, nll_opt, beta, s2_e, XtViX = 0.0, nll_0, beta0, s2_e0, XtViX0

    cov_beta = s2_e * np.linalg.inv(XtViX)
    se = np.sqrt(np.maximum(1e-18, np.diag(cov_beta)))
    z_vals = beta / se
    p_vals = 2.0 * (1.0 - normal_dist.cdf(np.abs(z_vals)))

    effects = {}
    for i, name in enumerate(col_names):
        effects[name] = {
            "coef": float(beta[i]), "se": float(se[i]),
            "z": float(z_vals[i]), "p_value": float(p_vals[i]),
        }
    return {
        "ok": True, "n_obs": int(N), "n_groups": int(n_g),
        "sigma2_u": float(tau_opt * s2_e), "sigma2_e": float(s2_e),
        "icc": float(tau_opt / (1.0 + tau_opt)),
        "effects": effects, "cov_beta": cov_beta.tolist(), "col_names": list(col_names),
    }


# ---------------------------------------------------------------------------
# Module 3a — SWORDS: c(d), rho, mixed model, p25-filtered cosines, categories
# ---------------------------------------------------------------------------

def run_module3a_swords(mod1_path, cfg):
    t0 = time.monotonic()
    art = torch.load(mod1_path, map_location="cpu", weights_only=False)
    lags = list(art["lags"])
    records = art["records"]
    near_mask = np.array([abs(d) <= 2 for d in lags], dtype=bool)
    far_mask = np.array([abs(d) >= 3 for d in lags], dtype=bool)
    n_boot = int(cfg.profiles.bootstrap_resamples)
    rng = np.random.default_rng(int(cfg.seed) + 310)

    out = {"n_instances": len(records), "lags": lags, "modes": {}}

    for m_i, mname in enumerate(MODE_NAMES):
        # Compute p25 threshold of ORIG fisher_norm per offset d (for cosine filtering)
        orig_fn_by_d = [[] for _ in range(len(lags))]
        for r in records:
            for l_i in range(len(lags)):
                if r["valid"][m_i, l_i] and np.isfinite(r["fisher_norm"][0, m_i, l_i]):
                    orig_fn_by_d[l_i].append(float(r["fisher_norm"][0, m_i, l_i]))
        p25_by_d = [float(np.percentile(v, 25)) if v else 0.0 for v in orig_fn_by_d]

        c_by_cell_d = {c: [[] for _ in range(len(lags))] for c in CELL_NAMES}
        cE_by_cell_d = {c: [[] for _ in range(len(lags))] for c in CELL_NAMES}
        cos_by_cell_d = {c: [[] for _ in range(len(lags))] for c in CELL_NAMES}
        cos_excl_counts = {c: 0 for c in CELL_NAMES}
        cos_kept_counts = {c: 0 for c in CELL_NAMES}
        cat_delta_near = {c: [] for c in CELL_NAMES}
        cat_delta_far = {c: [] for c in CELL_NAMES}

        # Rows for rho & mixed model
        rho_rows = []  # (inst_idx, cell, rho, log_rho)
        rho_by_cell = {c: [] for c in CELL_NAMES}

        for inst_i, r in enumerate(records):
            v_ok = r["valid"][m_i]
            orig_fn = r["fisher_norm"][0, m_i]
            orig_cp = r["cat_pos"][0, m_i]
            for v_i in range(1, len(r["versions"])):
                cell = r["versions"][v_i]["cell"]
                if cell not in c_by_cell_d:
                    continue
                c_vec = r["c_F_vs_orig"][v_i, m_i]
                cE_vec = r["c_E_vs_orig"][v_i, m_i]
                cos_vec = r["cos_F_vs_orig"][v_i, m_i]
                ver_cp = r["cat_pos"][v_i, m_i]

                near_vals, far_vals = [], []
                for l_i in range(len(lags)):
                    if not v_ok[l_i] or not np.isfinite(c_vec[l_i]):
                        continue
                    cv = float(c_vec[l_i])
                    c_by_cell_d[cell][l_i].append(cv)
                    if m_i != 2 and np.isfinite(cE_vec[l_i]):
                        cE_by_cell_d[cell][l_i].append(float(cE_vec[l_i]))
                    if near_mask[l_i]:
                        near_vals.append(cv)
                        if np.all(np.isfinite(ver_cp[l_i])) and np.all(np.isfinite(orig_cp[l_i])):
                            cat_delta_near[cell].append(ver_cp[l_i] - orig_cp[l_i])
                    else:
                        far_vals.append(cv)
                        if np.all(np.isfinite(ver_cp[l_i])) and np.all(np.isfinite(orig_cp[l_i])):
                            cat_delta_far[cell].append(ver_cp[l_i] - orig_cp[l_i])
                    # Cosine: apply > p25(offset) Fisher norm filter
                    if np.isfinite(cos_vec[l_i]) and np.isfinite(orig_fn[l_i]):
                        if orig_fn[l_i] > p25_by_d[l_i]:
                            cos_by_cell_d[cell][l_i].append(float(cos_vec[l_i]))
                            cos_kept_counts[cell] += 1
                        else:
                            cos_excl_counts[cell] += 1

                if near_vals and far_vals:
                    mn = float(np.median(near_vals))
                    mf = float(np.median(far_vals))
                    if mn > 1e-12 and mf > 1e-12:
                        rho = mn / mf
                        rho_rows.append((inst_i, cell, rho, math.log(rho)))
                        rho_by_cell[cell].append(rho)

        # Fit exact REML mixed model: log(rho) ~ 1 + I(FORM) + I(PURE_FORM) + (1 | instance)
        # Reference cell = MEANING
        present_cells = [c for c in CELL_NAMES if len(rho_by_cell[c]) >= 5]
        y_mm = np.array([x[3] for x in rho_rows if x[1] in present_cells], dtype=np.float64)
        g_mm = np.array([x[0] for x in rho_rows if x[1] in present_cells], dtype=np.int64)
        c_mm = [x[1] for x in rho_rows if x[1] in present_cells]
        ref_cell = "MEANING" if "MEANING" in present_cells else present_cells[0]
        other_cells = [c for c in present_cells if c != ref_cell]
        X_mm = np.zeros((len(y_mm), 1 + len(other_cells)), dtype=np.float64)
        X_mm[:, 0] = 1.0
        for ci, cn in enumerate(other_cells):
            X_mm[:, 1 + ci] = np.array([1.0 if x == cn else 0.0 for x in c_mm])
        mm_res = fit_reml_random_intercept(y_mm, X_mm, g_mm, [f"Intercept({ref_cell})"] + [f"{c}_minus_{ref_cell}" for c in other_cells])

        # Cluster bootstrap over instances for median rho per cell & FORM - MEANING median log(rho)
        by_inst = defaultdict(list)
        for inst_i, cell, rho, lrho in rho_rows:
            by_inst[inst_i].append((cell, rho, lrho))
        inst_keys = sorted(by_inst.keys())
        boot_med_rho = {c: [] for c in CELL_NAMES}
        boot_diff_fm = []
        if inst_keys:
            for _ in range(n_boot):
                pick = rng.integers(0, len(inst_keys), size=len(inst_keys))
                b_c = {c: [] for c in CELL_NAMES}
                for pi in pick:
                    for cell, rho, lrho in by_inst[inst_keys[pi]]:
                        b_c[cell].append(rho)
                for c in CELL_NAMES:
                    if b_c[c]:
                        boot_med_rho[c].append(float(np.median(b_c[c])))
                if b_c["FORM"] and b_c["MEANING"]:
                    boot_diff_fm.append(math.log(float(np.median(b_c["FORM"]))) - math.log(float(np.median(b_c["MEANING"]))))

        def _qsum(vals):
            if not vals:
                return {"n": 0, "p25": float("nan"), "median": float("nan"), "p75": float("nan")}
            a = np.asarray(vals, dtype=np.float64)
            return {
                "n": int(len(a)),
                "p25": float(np.percentile(a, 25)),
                "median": float(np.median(a)),
                "p75": float(np.percentile(a, 75)),
            }

        cell_summary = {}
        for c in CELL_NAMES:
            cell_summary[c] = {
                "rho": {
                    **_qsum(rho_by_cell[c]),
                    "boot_ci95_median": [float(np.percentile(boot_med_rho[c], 2.5)), float(np.percentile(boot_med_rho[c], 97.5))] if boot_med_rho[c] else [float("nan"), float("nan")],
                },
                "c_F_by_lag": {str(lags[l_i]): _qsum(c_by_cell_d[c][l_i]) for l_i in range(len(lags))},
                "c_E_by_lag": ({str(lags[l_i]): _qsum(cE_by_cell_d[c][l_i]) for l_i in range(len(lags))} if m_i != 2 else None),
                "cos_F_p25_filtered_by_lag": {str(lags[l_i]): _qsum(cos_by_cell_d[c][l_i]) for l_i in range(len(lags))},
                "cos_p25_kept": int(cos_kept_counts[c]),
                "cos_p25_excluded": int(cos_excl_counts[c]),
                "cat_pos_delta_near_mean": (np.mean(cat_delta_near[c], axis=0).tolist() if cat_delta_near[c] else [float("nan")] * 4),
                "cat_pos_delta_far_mean": (np.mean(cat_delta_far[c], axis=0).tolist() if cat_delta_far[c] else [float("nan")] * 4),
            }

        out["modes"][mname] = {
            "p25_orig_fisher_norm_by_lag": {str(lags[l_i]): p25_by_d[l_i] for l_i in range(len(lags))},
            "by_cell": cell_summary,
            "mixed_model_log_rho": mm_res,
            "boot_log_median_rho_FORM_minus_MEANING_ci95": (
                [float(np.percentile(boot_diff_fm, 2.5)), float(np.percentile(boot_diff_fm, 97.5))] if boot_diff_fm else [float("nan"), float("nan")]
            ),
        }

    out["elapsed_seconds"] = float(time.monotonic() - t0)
    return out


# ---------------------------------------------------------------------------
# Module 3b — CoarseWSD-20: GPU batched 5-fold class-balanced logistic probes
# ---------------------------------------------------------------------------

def _fit_eval_balanced_logreg_5fold(X_cpu, y_cpu, assignment_cpu, C=1.0, device="cuda:0", seed=0):
    """5-fold class-balanced L2 multinomial logistic regression on GPU -> (accuracy, balanced_accuracy)."""
    x = X_cpu.to(device=device, dtype=torch.float32)
    y = y_cpu.to(device=device, dtype=torch.long)
    asgn = assignment_cpu.to(device=device, dtype=torch.long)
    N, D = x.shape
    K = int(y.max().item()) + 1
    F = 5

    # Standardize per-fold on train split? Mean-centering + global std preconditioning (no leakage: mean per fold!)
    train_mask = torch.arange(F, device=device)[:, None] != asgn[None, :]  # [F, N]
    # Per-fold class-balanced sample weights: w_{f, i} = 1 / (K * count(f, y_i))
    sample_w = torch.zeros(F, N, device=device, dtype=torch.float32)
    for f in range(F):
        tm = train_mask[f]
        yf = y[tm]
        counts = torch.bincount(yf, minlength=K).float().clamp_min(1.0)
        n_present = float((counts > 0).sum().item())
        sample_w[f, tm] = 1.0 / (n_present * counts[yf])

    # Center x by fold-train mean (exact no-leakage preconditioning)
    t_cnt = train_mask.float().sum(-1, keepdim=True).clamp_min(1.0)
    means = (train_mask.float() @ x) / t_cnt  # [F, D]

    torch.manual_seed(seed)
    weight = torch.zeros(F, D, K, device=device, requires_grad=True)
    bias = torch.zeros(F, K, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=80, tolerance_grad=1e-5, tolerance_change=1e-8, line_search_fn="strong_wolfe")

    # Precompute centered x per fold [F, N, D] (for N~600, F=5, D=1024 -> 12 MB!)
    xc = x[None, :, :] - means[:, None, :]
    n_eff = train_mask.float().sum(-1)  # [F]

    def closure():
        opt.zero_grad()
        logits = torch.bmm(xc, weight) + bias[:, None, :]  # [F, N, K]
        nll = -logits.log_softmax(-1).gather(2, y[None, :, None].expand(F, -1, 1)).squeeze(-1)  # [F, N]
        data_loss = (nll * sample_w).sum()
        reg_loss = (weight.square().sum((1, 2)) / (2.0 * C * n_eff)).sum()
        loss = data_loss + reg_loss
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        logits = torch.bmm(xc, weight) + bias[:, None, :]
        pred = logits[asgn, torch.arange(N, device=device)].argmax(-1)
        acc = float((pred == y).float().mean().item())
        recalls = []
        for c in range(K):
            mc = y == c
            if mc.any():
                recalls.append(float((pred[mc] == c).float().mean().item()))
        bal_acc = float(np.mean(recalls)) if recalls else acc
    return acc, bal_acc


def run_module3b_coarsewsd(mod2_path, cfg):
    t0 = time.monotonic()
    device = cfg.runtime.device
    art = torch.load(mod2_path, map_location="cpu", weights_only=False)
    lags = list(art["lags"])
    meta = art["meta"]
    U_B = art["U_B"]              # [N, 3, 12, 1024] fp16
    ell_B = art["ell_all_w_B"]    # [N, 1024] fp16
    near_idx = [i for i, d in enumerate(lags) if abs(d) <= 2]
    far_idx = [i for i, d in enumerate(lags) if abs(d) >= 3]
    n_boot = int(cfg.profiles.bootstrap_resamples)
    seed = int(cfg.seed) + 320

    by_word = defaultdict(list)
    for i, m in enumerate(meta):
        by_word[m["word"]].append(i)
    words = sorted(by_word.keys())

    per_word = {}
    for w_i, word in enumerate(words):
        idxs = torch.tensor(by_word[word], dtype=torch.long)
        y = torch.tensor([meta[i]["sense"] for i in by_word[word]], dtype=torch.long)
        # Re-index senses to contiguous 0..K-1 in case a sense had 0 valid single-WP items
        uniq_y, y_contig = torch.unique(y, sorted=True, return_inverse=True)
        if len(uniq_y) < 2:
            continue
        counts = torch.bincount(y_contig)
        maj_acc = float(counts.max().item() / len(y_contig))
        asgn = stratified_folds(y_contig, 5, seed + w_i)

        w_res = {"n": int(len(idxs)), "n_senses": int(len(uniq_y)), "majority_baseline": maj_acc, "modes": {}, "references": {}}
        u_w = U_B[idxs]  # [Nw, 3, 12, 1024]
        e_w = ell_B[idxs].float()

        # Reference representations at w's slot (using R_w = mode 0)
        R_near = u_w[:, 0, near_idx, :].float().sum(dim=1)
        R_far = u_w[:, 0, far_idx, :].float().sum(dim=1)
        for rname, feat in (
            ("ell_all", e_w),
            ("near_filtered", e_w - R_near),
            ("far_filtered", e_w - R_far),
        ):
            acc, bacc = _fit_eval_balanced_logreg_5fold(feat, y_contig, asgn, C=1.0, device=device, seed=seed)
            w_res["references"][rname] = {"acc": acc, "bal_acc": bacc, "gain_over_maj": acc - maj_acc}

        for m_i, mname in enumerate(MODE_NAMES):
            m_res = {"by_lag": {}, "bands": {}}
            for l_i, d in enumerate(lags):
                acc, bacc = _fit_eval_balanced_logreg_5fold(u_w[:, m_i, l_i, :].float(), y_contig, asgn, C=1.0, device=device, seed=seed)
                m_res["by_lag"][str(d)] = {"acc": acc, "bal_acc": bacc, "gain_over_maj": acc - maj_acc}
            for bname, b_idxs in (("near_sum", near_idx), ("far_sum", far_idx)):
                feat = u_w[:, m_i, b_idxs, :].float().sum(dim=1)
                acc, bacc = _fit_eval_balanced_logreg_5fold(feat, y_contig, asgn, C=1.0, device=device, seed=seed)
                m_res["bands"][bname] = {"acc": acc, "bal_acc": bacc, "gain_over_maj": acc - maj_acc}
            w_res["modes"][mname] = m_res
        per_word[word] = w_res

    # Word-level average + 1,000 word-level bootstrap 95% CIs
    kept_words = sorted(per_word.keys())
    rng = np.random.default_rng(seed + 99)
    boot_idx = rng.integers(0, len(kept_words), size=(n_boot, len(kept_words)))

    def _agg_words(vals_list):
        arr = np.asarray(vals_list, dtype=np.float64)
        b_means = arr[boot_idx].mean(axis=1)
        return {
            "mean": float(arr.mean()),
            "ci_low": float(np.percentile(b_means, 2.5)),
            "ci_high": float(np.percentile(b_means, 97.5)),
        }

    summary = {
        "n_words": len(kept_words),
        "lags": lags,
        "majority_baseline": _agg_words([per_word[w]["majority_baseline"] for w in kept_words]),
        "references": {},
        "modes": {},
        "per_word": per_word,
    }
    for rname in ("ell_all", "near_filtered", "far_filtered"):
        summary["references"][rname] = {
            "acc": _agg_words([per_word[w]["references"][rname]["acc"] for w in kept_words]),
            "bal_acc": _agg_words([per_word[w]["references"][rname]["bal_acc"] for w in kept_words]),
            "gain_over_maj": _agg_words([per_word[w]["references"][rname]["gain_over_maj"] for w in kept_words]),
        }
    for mname in MODE_NAMES:
        m_agg = {"by_lag": {}, "by_abs_d": {}, "bands": {}}
        for d in lags:
            sd = str(d)
            m_agg["by_lag"][sd] = {
                "acc": _agg_words([per_word[w]["modes"][mname]["by_lag"][sd]["acc"] for w in kept_words]),
                "bal_acc": _agg_words([per_word[w]["modes"][mname]["by_lag"][sd]["bal_acc"] for w in kept_words]),
                "gain_over_maj": _agg_words([per_word[w]["modes"][mname]["by_lag"][sd]["gain_over_maj"] for w in kept_words]),
            }
        for ad in range(1, 7):
            m_agg["by_abs_d"][str(ad)] = {
                "acc": _agg_words([0.5 * (per_word[w]["modes"][mname]["by_lag"][str(-ad)]["acc"] + per_word[w]["modes"][mname]["by_lag"][str(ad)]["acc"]) for w in kept_words]),
                "bal_acc": _agg_words([0.5 * (per_word[w]["modes"][mname]["by_lag"][str(-ad)]["bal_acc"] + per_word[w]["modes"][mname]["by_lag"][str(ad)]["bal_acc"]) for w in kept_words]),
            }
        for bname in ("near_sum", "far_sum"):
            m_agg["bands"][bname] = {
                "acc": _agg_words([per_word[w]["modes"][mname]["bands"][bname]["acc"] for w in kept_words]),
                "bal_acc": _agg_words([per_word[w]["modes"][mname]["bands"][bname]["bal_acc"] for w in kept_words]),
                "gain_over_maj": _agg_words([per_word[w]["modes"][mname]["bands"][bname]["gain_over_maj"] for w in kept_words]),
            }
        summary["modes"][mname] = m_agg

    summary["elapsed_seconds"] = float(time.monotonic() - t0)
    return summary


# ---------------------------------------------------------------------------
# Module 3c — Offset-wise power-law fits: log(KL(d) + eps) ~ a - b * log|d|
# ---------------------------------------------------------------------------

def _ols_powerlaw_side(kl_vec, valid_vec, abs_ds, eps):
    mask = valid_vec & np.isfinite(kl_vec)
    if mask.sum() < 4:
        return None
    x = np.log(abs_ds[mask])
    y = np.log(np.maximum(0.0, kl_vec[mask]) + eps)
    xm, ym = x.mean(), y.mean()
    vx = ((x - xm) ** 2).sum()
    if vx <= 1e-12:
        return None
    slope = ((x - xm) * (y - ym)).sum() / vx
    a = ym - slope * xm
    b = -slope  # y ≈ a - b * log|d|
    yhat = a - b * x
    ss_tot = ((y - ym) ** 2).sum()
    r2 = float(1.0 - ((y - yhat) ** 2).sum() / ss_tot) if ss_tot > 1e-12 else 0.0
    return float(a), float(b), float(r2)


def run_module3c_powerlaw(mod1_path, mod2_path, forge_dir):
    t0 = time.monotonic()
    saved_fits = {}
    out = {}

    if mod1_path is not None and Path(mod1_path).exists():
        art1 = torch.load(mod1_path, map_location="cpu", weights_only=False)
        lags = list(art1["lags"])
        left_i = np.array([i for i, d in enumerate(lags) if d < 0])
        right_i = np.array([i for i, d in enumerate(lags) if d > 0])
        left_ad = np.array([abs(lags[i]) for i in left_i], dtype=np.float64)
        right_ad = np.array([abs(lags[i]) for i in right_i], dtype=np.float64)

        m1_fits = []
        m1_sum = {}
        for m_i, mname in enumerate(MODE_NAMES):
            all_kl = [r["kl"][:, m_i][np.isfinite(r["kl"][:, m_i])] for r in art1["records"]]
            pooled = np.concatenate(all_kl) if all_kl else np.array([1e-3])
            eps = 1e-6 * max(1e-8, float(np.median(pooled)))
            by_cell_side = {c: {"left_b": [], "left_r2": [], "right_b": [], "right_r2": []} for c in ("ORIG", *CELL_NAMES)}
            for r in art1["records"]:
                vm = r["valid"][m_i]
                for v_i, ver in enumerate(r["versions"]):
                    cell = ver["cell"]
                    klv = r["kl"][v_i, m_i]
                    fl = _ols_powerlaw_side(klv[left_i], vm[left_i], left_ad, eps)
                    fr = _ols_powerlaw_side(klv[right_i], vm[right_i], right_ad, eps)
                    if fl:
                        by_cell_side[cell]["left_b"].append(fl[1]); by_cell_side[cell]["left_r2"].append(fl[2])
                    if fr:
                        by_cell_side[cell]["right_b"].append(fr[1]); by_cell_side[cell]["right_r2"].append(fr[2])
                    m1_fits.append({"inst_id": r["inst_id"], "cell": cell, "mode": mname, "left": fl, "right": fr})
            m1_sum[mname] = {
                "eps": eps,
                "by_cell": {
                    c: {
                        "n_left": len(d["left_b"]), "left_b_med": float(np.median(d["left_b"])) if d["left_b"] else float("nan"),
                        "left_r2_med": float(np.median(d["left_r2"])) if d["left_r2"] else float("nan"),
                        "n_right": len(d["right_b"]), "right_b_med": float(np.median(d["right_b"])) if d["right_b"] else float("nan"),
                        "right_r2_med": float(np.median(d["right_r2"])) if d["right_r2"] else float("nan"),
                    }
                    for c, d in by_cell_side.items()
                },
            }
        out["swords"] = m1_sum
        saved_fits["swords"] = m1_fits

    if mod2_path is not None and Path(mod2_path).exists():
        art2 = torch.load(mod2_path, map_location="cpu", weights_only=False)
        lags = list(art2["lags"])
        left_i = np.array([i for i, d in enumerate(lags) if d < 0])
        right_i = np.array([i for i, d in enumerate(lags) if d > 0])
        left_ad = np.array([abs(lags[i]) for i in left_i], dtype=np.float64)
        right_ad = np.array([abs(lags[i]) for i in right_i], dtype=np.float64)
        meta2 = art2["meta"]
        kl2 = art2["kl"]
        val2 = art2["valid"]

        m2_fits = []
        m2_sum = {}
        for m_i, mname in enumerate(MODE_NAMES):
            pooled = kl2[:, m_i][np.isfinite(kl2[:, m_i])]
            eps = 1e-6 * max(1e-8, float(np.median(pooled)))
            all_b_l, all_r2_l, all_b_r, all_r2_r = [], [], [], []
            by_ws = defaultdict(lambda: defaultdict(list))
            for i in range(len(meta2)):
                fl = _ols_powerlaw_side(kl2[i, m_i, left_i], val2[i, m_i, left_i], left_ad, eps)
                fr = _ols_powerlaw_side(kl2[i, m_i, right_i], val2[i, m_i, right_i], right_ad, eps)
                if fl:
                    all_b_l.append(fl[1]); all_r2_l.append(fl[2])
                    by_ws[meta2[i]["word"]][meta2[i]["sense"]].append(fl[1])
                if fr:
                    all_b_r.append(fr[1]); all_r2_r.append(fr[2])
                m2_fits.append({"inst_id": meta2[i]["inst_id"], "word": meta2[i]["word"], "sense": meta2[i]["sense"], "mode": mname, "left": fl, "right": fr})
            # Cross-sense spread of median b within each word
            sense_spreads = []
            for w, sd in by_ws.items():
                meds = [float(np.median(v)) for v in sd.values() if len(v) >= 10]
                if len(meds) >= 2:
                    sense_spreads.append(max(meds) - min(meds))
            m2_sum[mname] = {
                "eps": eps,
                "left_b_med": float(np.median(all_b_l)) if all_b_l else float("nan"),
                "left_r2_med": float(np.median(all_r2_l)) if all_r2_l else float("nan"),
                "right_b_med": float(np.median(all_b_r)) if all_b_r else float("nan"),
                "right_r2_med": float(np.median(all_r2_r)) if all_r2_r else float("nan"),
                "within_word_sense_b_spread_med": float(np.median(sense_spreads)) if sense_spreads else float("nan"),
            }
        out["coarsewsd"] = m2_sum
        saved_fits["coarsewsd"] = m2_fits

    fit_path = Path(forge_dir) / "module3c_powerlaw_fits.pt"
    atomic_torch_save(saved_fits, fit_path)
    out["artefact_path"] = str(fit_path)
    out["elapsed_seconds"] = float(time.monotonic() - t0)
    return out
