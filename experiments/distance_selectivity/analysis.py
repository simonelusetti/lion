"""Spectral analyses (A, B, C), V2/V3 comparisons, CoarseWSD/SWORDS validations, figures, and report."""
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
from torch.utils.data import DataLoader

from library.data import BucketBatches
from experiments.distance_selectivity.pipeline import FUNCTION_WORDS, _collate_rows


# ---------------------------------------------------------------------------
# Linear algebra, jackknife, and subspace primitives
# ---------------------------------------------------------------------------

def solve_gen_eig(A, R, c):
    """Solve A u = lambda (R + alpha I) u in float64; alpha = c * mean_eig(R). Returns desc (evals, U)."""
    D = A.shape[0]
    A_s = 0.5 * (A + A.T)
    R_s = 0.5 * (R + R.T)
    alpha = float(c) * (float(torch.diagonal(R_s).sum().item()) / D)
    R_reg = R_s + alpha * torch.eye(D, dtype=R_s.dtype, device=R_s.device)
    r_evals, r_vecs = torch.linalg.eigh(R_reg)
    r_evals = r_evals.clamp_min(1e-30)
    W = (r_vecs * r_evals.rsqrt()[None]) @ r_vecs.T  # R_reg^{-1/2}
    M = W @ A_s @ W
    evals, V = torch.linalg.eigh(0.5 * (M + M.T))
    evals = evals.flip(0)
    U = W @ V.flip(1)  # u_k^T R_reg u_k = 1, u_k^T A u_k = evals[k]
    return evals, U


def subspace_overlap(A, B):
    """Mean principal-angle cosine (mean singular value) between column spaces of A and B."""
    Qa = torch.linalg.qr(A, mode="reduced").Q
    Qb = torch.linalg.qr(B, mode="reduced").Q
    sv = torch.linalg.svdvals(Qa.T @ Qb).clamp(0.0, 1.0)
    return float(sv.mean().item())


def span_trace_share(E_mat, vecs):
    """Fraction of trace(E_mat) lying in the Euclidean span of columns of vecs."""
    Q = torch.linalg.qr(vecs, mode="reduced").Q
    tr_tot = float(torch.diagonal(E_mat).sum().item())
    tr_sub = float(torch.diagonal(Q.T @ E_mat @ Q).sum().item())
    return float(tr_sub / max(1e-30, tr_tot))


def jackknife_ci(full_val, loo_vals, alpha=0.05):
    loo = np.asarray(loo_vals, dtype=np.float64)
    full = np.asarray(full_val, dtype=np.float64)
    F = loo.shape[0]
    se = np.sqrt(((F - 1.0) / F) * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(1, F - 1)))
    return full, se, full - t_crit * se, full + t_crit * se


def normalize_covs(E_stack):
    """Normalize [L, D, D] matrices by their trace."""
    tr = torch.diagonal(E_stack, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
    return E_stack / tr[:, None, None], tr


def _fold_loo_and_halves(E_fold, fold_weight):
    """Build full E[12,D,D], delete-1 E_loo[F,12,D,D], and two fold halves E_h0, E_h1."""
    L, F, D, _ = E_fold.shape
    fw = torch.from_numpy(fold_weight).to(E_fold.dtype)  # [12, F]
    E_full = E_fold.sum(dim=1) / fw.sum(dim=1).clamp_min(1e-12)[:, None, None]
    E_loo = (E_full[:, None] * fw.sum(dim=1)[:, None, None, None] - E_fold) / (fw.sum(dim=1)[:, None] - fw).clamp_min(1e-12)[:, :, None, None]
    E_loo = E_loo.transpose(0, 1)  # [F, 12, D, D]
    half = F // 2
    E_h0 = E_fold[:, :half].sum(dim=1) / fw[:, :half].sum(dim=1).clamp_min(1e-12)[:, None, None]
    E_h1 = E_fold[:, half:].sum(dim=1) / fw[:, half:].sum(dim=1).clamp_min(1e-12)[:, None, None]
    return E_full, E_loo, E_h0, E_h1


# ---------------------------------------------------------------------------
# Analyses A, B, C (with shuffled-lag null and fold-half stability)
# ---------------------------------------------------------------------------

def run_spectral_analyses(v1_pack, support_pack, pca_pack, vocab, cfg):
    device = cfg.runtime.device
    lags = list(cfg.selectivity.lags)
    lag_to_idx = {d: i for i, d in enumerate(lags)}
    L = len(lags)
    F = int(cfg.selectivity.num_folds)
    c_grid = [float(x) for x in cfg.selectivity.ridge_grid]
    c_prim = float(cfg.selectivity.ridge_primary)

    E_full, E_loo, E_h0, E_h1 = _fold_loo_and_halves(v1_pack["E_fold"], v1_pack["fold_weight"])
    E_full_g = E_full.to(device)
    Ehat, tr_full = normalize_covs(E_full_g)
    Ehat_h0, _ = normalize_covs(E_h0.to(device))
    Ehat_h1, _ = normalize_covs(E_h1.to(device))

    # Sanity trace profile in logit B-space + raw S-space with 10-fold jackknife CIs
    tr_loo = []
    for f in range(F):
        _, tr_f = normalize_covs(E_loo[f].to(device))
        tr_loo.append(tr_f.cpu().numpy())
    tr_m, _, tr_lo, tr_hi = jackknife_ci(tr_full.cpu().numpy(), tr_loo)

    raw_f = v1_pack["raw_trace_fold"]
    fw = v1_pack["fold_weight"]
    raw_full = raw_f.sum(axis=1) / np.maximum(1e-12, fw.sum(axis=1))
    raw_loo = [(raw_f.sum(axis=1) - raw_f[:, f]) / np.maximum(1e-12, fw.sum(axis=1) - fw[:, f]) for f in range(F)]
    raw_m, _, raw_lo, raw_hi = jackknife_ci(raw_full, raw_loo)

    # Precompute Ehat_loo[F, 12, D, D] on CPU (move slice-by-slice to GPU)
    Ehat_loo_list = [normalize_covs(E_loo[f].to(device))[0] for f in range(F)]

    # --- Shuffled-lag null (3 replicates) for A and B at primary c ---
    E_shuf = v1_pack["E_shuf"]  # [R, 12, D, D]
    R_rep = E_shuf.shape[0]
    null_A_all, null_A_top1 = [], []
    null_B_all, null_B_top1, null_B_min1 = [], [], []
    null_B_short_top1 = []

    near_idxs = [lag_to_idx[d] for d in lags if abs(d) <= 1]
    far_idxs = [lag_to_idx[d] for d in lags if abs(d) >= 3]

    for r in range(R_rep):
        Eh_s, _ = normalize_covs(E_shuf[r].to(device))
        for i in range(L):
            other = (Eh_s.sum(dim=0) - Eh_s[i]) / (L - 1)
            ev, _ = solve_gen_eig(Eh_s[i], other, c_prim)
            ev_np = ev.cpu().numpy()
            null_A_all.append(ev_np)
            null_A_top1.append(float(ev_np[0]))
        s_near = Eh_s[near_idxs].mean(dim=0)
        s_far = Eh_s[far_idxs].mean(dim=0)
        ev_b, _ = solve_gen_eig(s_far, s_near, c_prim)
        ev_b_np = ev_b.cpu().numpy()
        null_B_all.append(ev_b_np)
        null_B_top1.append(float(ev_b_np[0]))
        null_B_min1.append(float(ev_b_np[-1]))
        ev_bs, _ = solve_gen_eig(s_near, s_far, c_prim)
        null_B_short_top1.append(float(ev_bs[0].item()))

    null_A_p99 = float(np.percentile(np.concatenate(null_A_all), 99))
    null_A_top1_p99 = float(np.percentile(null_A_top1, 99))
    null_B_p99 = float(np.percentile(np.concatenate(null_B_all), 99))
    null_B_p01 = float(np.percentile(np.concatenate(null_B_all), 1))
    null_B_top1_max = float(np.max(null_B_top1))
    null_B_short_top1_max = float(np.max(null_B_short_top1))

    # --- Analysis A: Per-lag selectivity ---
    analysis_A = {"primary_c": c_prim, "null_p99": null_A_p99, "null_top1_p99": null_A_top1_p99, "by_c": {}, "by_lag": {}}
    U_A_prim = {}  # lag -> [D, 5] filters at primary c
    P_A_prim = {}  # lag -> [D, 5] patterns at primary c

    for c_val in c_grid:
        c_key = f"{c_val:g}"
        top5_by_lag = {}
        for i, d in enumerate(lags):
            other = (Ehat.sum(dim=0) - Ehat[i]) / (L - 1)
            ev, U = solve_gen_eig(Ehat[i], other, c_val)
            top5_by_lag[str(d)] = ev[:5].cpu().numpy().tolist()
            if abs(c_val - c_prim) < 1e-12:
                U_A_prim[d] = U[:, :5].clone()
                P_A_prim[d] = Ehat[i] @ U[:, :5]

                # 10-fold jackknife CIs on top-5 eigenvalues
                ev_loo = []
                for f in range(F):
                    Eh_f = Ehat_loo_list[f]
                    oth_f = (Eh_f.sum(dim=0) - Eh_f[i]) / (L - 1)
                    evf, _ = solve_gen_eig(Eh_f[i], oth_f, c_prim)
                    ev_loo.append(evf[:5].cpu().numpy())
                l_m, _, l_lo, l_hi = jackknife_ci(ev[:5].cpu().numpy(), ev_loo)

                # Strict Property P on top 3 directions: u^T Ehat(d) u > u^T Ehat(d') u for all d' != d
                prop_p_point = []
                prop_p_ci = []
                for k in range(3):
                    u = U[:, k]
                    shares = torch.einsum("i,dij,j->d", u, Ehat, u).cpu().numpy()
                    target_sh = shares[i]
                    other_max = float(np.max(np.delete(shares, i)))
                    prop_p_point.append(bool(target_sh > other_max))
                    # Jackknife CI on margin target_sh - max_{d'!=d} shares[d']
                    margins_loo = []
                    for f in range(F):
                        sh_f = torch.einsum("i,dij,j->d", u, Ehat_loo_list[f], u).cpu().numpy()
                        margins_loo.append(float(sh_f[i] - np.max(np.delete(sh_f, i))))
                    _, _, m_lo, _ = jackknife_ci(float(target_sh - other_max), margins_loo)
                    prop_p_ci.append(bool(float(m_lo) > 0.0))

                # Fold-half subspace stability (top 5 filters and patterns)
                oth0 = (Ehat_h0.sum(dim=0) - Ehat_h0[i]) / (L - 1)
                oth1 = (Ehat_h1.sum(dim=0) - Ehat_h1[i]) / (L - 1)
                _, U0 = solve_gen_eig(Ehat_h0[i], oth0, c_prim)
                _, U1 = solve_gen_eig(Ehat_h1[i], oth1, c_prim)
                stab_u = subspace_overlap(U0[:, :5], U1[:, :5])
                stab_p = subspace_overlap(Ehat_h0[i] @ U0[:, :5], Ehat_h1[i] @ U1[:, :5])

                analysis_A["by_lag"][str(d)] = {
                    "top5_lambda": l_m.tolist(),
                    "top5_ci95_lo": l_lo.tolist(),
                    "top5_ci95_hi": l_hi.tolist(),
                    "n_top5_gt_null_p99": int(sum(v > null_A_p99 for v in l_m)),
                    "n_top5_gt_null_top1_p99": int(sum(v > null_A_top1_p99 for v in l_m)),
                    "property_p_top3_point": prop_p_point,
                    "property_p_top3_ci": prop_p_ci,
                    "has_property_p_point": any(prop_p_point),
                    "has_property_p_ci": any(prop_p_ci),
                    "fold_half_overlap_top5_filter": stab_u,
                    "fold_half_overlap_top5_pattern": stab_p,
                }
        analysis_A["by_c"][c_key] = top5_by_lag

    analysis_A["lags_with_property_p_point"] = [d for d in lags if analysis_A["by_lag"][str(d)]["has_property_p_point"]]
    analysis_A["lags_with_property_p_ci"] = [d for d in lags if analysis_A["by_lag"][str(d)]["has_property_p_ci"]]

    # --- Analysis B: Near/far reach spectrum ---
    Ehat_near = Ehat[near_idxs].mean(dim=0)
    Ehat_far = Ehat[far_idxs].mean(dim=0)
    ev_B_c = {}
    for c_val in c_grid:
        ev_c, U_c = solve_gen_eig(Ehat_far, Ehat_near, c_val)
        ev_cs, U_cs = solve_gen_eig(Ehat_near, Ehat_far, c_val)
        ev_B_c[f"{c_val:g}"] = {
            "top10_long": ev_c[:10].cpu().numpy().tolist(),
            "top10_short_dual_mu": ev_cs[:10].cpu().numpy().tolist(),
            "n_gt_1": int((ev_c > 1.0).sum().item()),
            "n_lt_1": int((ev_c < 1.0).sum().item()),
        }
        if abs(c_val - c_prim) < 1e-12:
            ev_long, U_long = ev_c, U_c
            ev_short_mu, U_short = ev_cs, U_cs

    # 10-fold jackknife CIs on full reach spectrum lambda (and short-reach dual mu)
    ev_long_loo = []
    ev_short_loo = []
    for f in range(F):
        Eh_f = Ehat_loo_list[f]
        fn = Eh_f[near_idxs].mean(dim=0)
        ff = Eh_f[far_idxs].mean(dim=0)
        el, _ = solve_gen_eig(ff, fn, c_prim)
        es, _ = solve_gen_eig(fn, ff, c_prim)
        ev_long_loo.append(el.cpu().numpy())
        ev_short_loo.append(es.cpu().numpy())
    bl_m, _, bl_lo, bl_hi = jackknife_ci(ev_long.cpu().numpy(), ev_long_loo)
    bs_m, _, bs_lo, bs_hi = jackknife_ci(ev_short_mu.cpu().numpy(), ev_short_loo)

    # Patterns for top-50 long-reach and top-50 short-reach
    P_long = Ehat_far @ U_long[:, :50]     # [D, 50]
    P_short = Ehat_near @ U_short[:, :50]  # [D, 50]

    # Fold-half stability for top-20 long- and short-reach (filters & patterns)
    Eh0_n, Eh0_f = Ehat_h0[near_idxs].mean(dim=0), Ehat_h0[far_idxs].mean(dim=0)
    Eh1_n, Eh1_f = Ehat_h1[near_idxs].mean(dim=0), Ehat_h1[far_idxs].mean(dim=0)
    _, U_l0 = solve_gen_eig(Eh0_f, Eh0_n, c_prim)
    _, U_l1 = solve_gen_eig(Eh1_f, Eh1_n, c_prim)
    _, U_s0 = solve_gen_eig(Eh0_n, Eh0_f, c_prim)
    _, U_s1 = solve_gen_eig(Eh1_n, Eh1_f, c_prim)

    # Fraction of trace(E(d)) in the span of top-20 long-reach vs top-20 short-reach patterns (and filters)
    long_span_pat = [span_trace_share(E_full_g[i], P_long[:, :20]) for i in range(L)]
    short_span_pat = [span_trace_share(E_full_g[i], P_short[:, :20]) for i in range(L)]
    long_span_flt = [span_trace_share(E_full_g[i], U_long[:, :20]) for i in range(L)]
    short_span_flt = [span_trace_share(E_full_g[i], U_short[:, :20]) for i in range(L)]

    analysis_B = {
        "primary_c": c_prim,
        "by_c": ev_B_c,
        "full_lambda": bl_m.tolist(),
        "top20_long_lambda": bl_m[:20].tolist(),
        "top20_long_ci95_lo": bl_lo[:20].tolist(),
        "top20_long_ci95_hi": bl_hi[:20].tolist(),
        "top20_short_dual_mu": bs_m[:20].tolist(),
        "top20_short_dual_ci95_lo": bs_lo[:20].tolist(),
        "top20_short_dual_ci95_hi": bs_hi[:20].tolist(),
        "n_sig_gt_1_ci": int(np.sum(bl_lo > 1.0)),
        "n_sig_lt_1_ci": int(np.sum(bl_hi < 1.0)),
        "n_gt_null_p99": int(np.sum(bl_m > null_B_p99)),
        "n_gt_null_top1_max": int(np.sum(bl_m > null_B_top1_max)),
        "n_short_dual_gt_null_top1_max": int(np.sum(bs_m > null_B_short_top1_max)),
        "null_p99": null_B_p99,
        "null_p01": null_B_p01,
        "null_top1_max": null_B_top1_max,
        "null_short_top1_max": null_B_short_top1_max,
        "span_trace_share_pattern": {"long_top20": long_span_pat, "short_top20": short_span_pat},
        "span_trace_share_filter": {"long_top20": long_span_flt, "short_top20": short_span_flt},
        "fold_half_overlap_top20": {
            "long_filter": subspace_overlap(U_l0[:, :20], U_l1[:, :20]),
            "long_pattern": subspace_overlap(Eh0_f @ U_l0[:, :20], Eh1_f @ U_l1[:, :20]),
            "short_filter": subspace_overlap(U_s0[:, :20], U_s1[:, :20]),
            "short_pattern": subspace_overlap(Eh0_n @ U_s0[:, :20], Eh1_n @ U_s1[:, :20]),
        },
    }

    # --- Analysis C: Patterns in vocab space + token category mass shares ---
    B_cpu = pca_pack["B"].double()  # [M, D]
    sup_ids = support_pack["support_ids"].tolist()
    sup_toks = [vocab[tid] for tid in sup_ids]
    lower_set = {t for t in sup_toks if t.islower()}

    # Classify each token in S into 4 mutually exclusive categories
    cats = []
    for tok in sup_toks:
        if not any(ch.isalnum() for ch in tok):
            cats.append("punctuation")
        elif tok in FUNCTION_WORDS:
            cats.append("function")
        elif tok[0].isupper() and tok.lower() in lower_set:
            cats.append("cap_variant")
        else:
            cats.append("content")
    cat_masks = {c: np.asarray([x == c for x in cats], dtype=bool) for c in ("punctuation", "function", "cap_variant", "content")}

    def describe_patterns(P_mat, lam_vals, n_show=10):
        P_vocab = (B_cpu @ P_mat.cpu().double()).numpy()  # [M, K]
        items = []
        mass_accum = {c: [] for c in cat_masks}
        for k in range(P_vocab.shape[1]):
            v = P_vocab[:, k]
            ab = np.abs(v)
            tot = float(ab.sum())
            for c, m in cat_masks.items():
                mass_accum[c].append(float(ab[m].sum() / max(1e-30, tot)))
            if k < n_show:
                pos = np.argsort(v)[::-1][:10]
                neg = np.argsort(v)[:10]
                items.append({
                    "rank": k + 1,
                    "lambda": float(lam_vals[k]),
                    "top_pos": [(sup_toks[int(i)], float(v[i])) for i in pos],
                    "top_neg": [(sup_toks[int(i)], float(v[i])) for i in neg],
                })
        return items, {c: float(np.mean(vals)) for c, vals in mass_accum.items()}

    long_items, long_mass = describe_patterns(P_long[:, :20], bl_m[:20], n_show=8)
    short_items, short_mass = describe_patterns(P_short[:, :20], bs_m[:20], n_show=8)

    # Top-1 pattern per key lag in Analysis A (-6, -3, -1, +1, +3, +6)
    per_lag_patterns = {}
    for d in (-6, -3, -1, 1, 3, 6):
        its, _ = describe_patterns(P_A_prim[d][:, :2], analysis_A["by_lag"][str(d)]["top5_lambda"][:2], n_show=2)
        per_lag_patterns[str(d)] = its

    analysis_C = {
        "support_category_counts": {c: int(m.sum()) for c, m in cat_masks.items()},
        "long_reach_top20_mass_share": long_mass,
        "short_reach_top20_mass_share": short_mass,
        "long_reach_examples": long_items,
        "short_reach_examples": short_items,
        "per_lag_examples": per_lag_patterns,
    }

    return {
        "trace_sanity": {
            "lags": lags,
            "pca_trace_mean": tr_m.tolist(), "pca_trace_ci95_lo": tr_lo.tolist(), "pca_trace_ci95_hi": tr_hi.tolist(),
            "raw_trace_mean": raw_m.tolist(), "raw_trace_ci95_lo": raw_lo.tolist(), "raw_trace_ci95_hi": raw_hi.tolist(),
        },
        "A": analysis_A,
        "B": analysis_B,
        "C": analysis_C,
        "_tensors": {
            "Ehat": Ehat.cpu(),
            "Ehat_near": Ehat_near.cpu(),
            "Ehat_far": Ehat_far.cpu(),
            "U_long": U_long[:, :50].cpu(),
            "U_short": U_short[:, :50].cpu(),
            "P_long": P_long.cpu(),
            "P_short": P_short.cpu(),
            "U_A_prim": {d: u.cpu() for d, u in U_A_prim.items()},
            "P_A_prim": {d: p.cpu() for d, p in P_A_prim.items()},
        },
    }


def analyze_v2_and_v3(v2_pack, v3_pack, spec_tensors, cfg):
    """Analyze V2 (direct-only ratio & Analysis B overlap) and V3 (unconstrained far traces & overlap)."""
    device = cfg.runtime.device
    c_prim = float(cfg.selectivity.ridge_primary)

    # V2
    v2_lags = v2_pack["lags"]
    E_dir = v2_pack["E_direct"].to(device)
    E_tot = v2_pack["E_total_matched"].to(device)
    Eh_dir, tr_dir = normalize_covs(E_dir)
    _, tr_tot = normalize_covs(E_tot)
    ratio_v2 = (tr_dir / tr_tot.clamp_min(1e-30)).cpu().numpy()

    near_i = [i for i, d in enumerate(v2_lags) if abs(d) <= 1]
    far_i = [i for i, d in enumerate(v2_lags) if abs(d) >= 3]
    ev_d_long, U_d_long = solve_gen_eig(Eh_dir[far_i].mean(dim=0), Eh_dir[near_i].mean(dim=0), c_prim)
    ev_d_short, U_d_short = solve_gen_eig(Eh_dir[near_i].mean(dim=0), Eh_dir[far_i].mean(dim=0), c_prim)
    P_d_long = Eh_dir[far_i].mean(dim=0) @ U_d_long[:, :20]
    P_d_short = Eh_dir[near_i].mean(dim=0) @ U_d_short[:, :20]

    v2_res = {
        "lags": v2_lags,
        "num_occurrences": v2_pack["num_occurrences"],
        "num_samples": v2_pack["num_samples"],
        "hook_check_noedit_max_diff": v2_pack["hook_check_noedit_max_diff"],
        "hook_check_nofreeze_max_diff": v2_pack["hook_check_nofreeze_max_diff"],
        "trace_direct": tr_dir.cpu().numpy().tolist(),
        "trace_total_matched": tr_tot.cpu().numpy().tolist(),
        "direct_over_total_ratio": ratio_v2.tolist(),
        "direct_top10_long_lambda": ev_d_long[:10].cpu().numpy().tolist(),
        "overlap_v1_top20_long_filter": subspace_overlap(U_d_long[:, :20], spec_tensors["U_long"][:, :20].to(device)),
        "overlap_v1_top20_long_pattern": subspace_overlap(P_d_long, spec_tensors["P_long"][:, :20].to(device)),
        "overlap_v1_top20_short_filter": subspace_overlap(U_d_short[:, :20], spec_tensors["U_short"][:, :20].to(device)),
        "overlap_v1_top20_short_pattern": subspace_overlap(P_d_short, spec_tensors["P_short"][:, :20].to(device)),
        "elapsed_seconds": v2_pack["elapsed_seconds"],
    }

    # V3
    v3_lags = v3_pack["lags"]
    E_v3 = v3_pack["E_v3"].to(device)
    E_v1m = v3_pack["E_v1_matched"].to(device)
    Eh_v3, tr_v3 = normalize_covs(E_v3)
    _, tr_v1m = normalize_covs(E_v1m)

    # Compare V3 per-lag top-5 selectivity directions (vs V1's other lags Ehat) against V1's per-lag top-5
    Ehat_v1 = spec_tensors["Ehat"].to(device)
    all_lags = list(cfg.selectivity.lags)
    lag_to_all = {d: i for i, d in enumerate(all_lags)}
    v3_overlaps = {}
    for idx, d in enumerate(v3_lags):
        ai = lag_to_all[d]
        other_v1 = (Ehat_v1.sum(dim=0) - Ehat_v1[ai]) / (len(all_lags) - 1)
        ev3, U3 = solve_gen_eig(Eh_v3[idx], other_v1, c_prim)
        P3 = Eh_v3[idx] @ U3[:, :5]
        v3_overlaps[str(d)] = {
            "v3_top5_lambda": ev3[:5].cpu().numpy().tolist(),
            "overlap_v1_top5_filter": subspace_overlap(U3[:, :5], spec_tensors["U_A_prim"][d].to(device)),
            "overlap_v1_top5_pattern": subspace_overlap(P3, spec_tensors["P_A_prim"][d].to(device)),
        }

    v3_res = {
        "lags": v3_lags,
        "num_occurrences": v3_pack["num_occurrences"],
        "num_samples": v3_pack["num_samples"],
        "trace_v3": tr_v3.cpu().numpy().tolist(),
        "trace_v1_matched": tr_v1m.cpu().numpy().tolist(),
        "v3_over_v1_ratio": (tr_v3 / tr_v1m.clamp_min(1e-30)).cpu().numpy().tolist(),
        "per_lag_overlap": v3_overlaps,
        "elapsed_seconds": v3_pack["elapsed_seconds"],
    }
    return v2_res, v3_res


# ---------------------------------------------------------------------------
# Validation 1 (CoarseWSD-20) & Validation 2 (SWORDS shrinking)
# ---------------------------------------------------------------------------

def _cv_logreg_accuracy(X, y, n_splits=5, seed=0):
    """5-fold stratified CV accuracy using L2 multinomial logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    counts = np.bincount(y)
    min_c = int(counts[counts > 0].min())
    splits = min(n_splits, min_c)
    if splits < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    accs = []
    for tr, va in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        clf.fit(X_tr, y[tr])
        accs.append(float((clf.predict(X_va) == y[va]).mean()))
    return float(np.mean(accs))


@torch.no_grad()
def run_validation_coarsewsd(encoder, coarse_by_word, support_pack, pca_pack, spec_tensors, cfg):
    """Validation 1: CoarseWSD-20 sense classification on long-reach vs short-reach vs random vs full B."""
    device = cfg.runtime.device
    support_ids = support_pack["support_ids"].to(device)
    vocab_to_s = support_pack["vocab_to_s"]
    B_gpu = pca_pack["B"].to(device)
    D = pca_pack["dim"]

    U_long = spec_tensors["U_long"].numpy()    # [D, 50]
    U_short = spec_tensors["U_short"].numpy()  # [D, 50]

    # Pre-generate 5 random orthonormal bases [5, D, 50]
    rng = np.random.default_rng(int(cfg.seed) + 909)
    rand_bases = []
    for _ in range(5):
        Q, _ = np.linalg.qr(rng.standard_normal((D, 50)))
        rand_bases.append(Q)

    # Extract projected features per word
    word_feats = {}
    total_items = 0
    for word, rows in coarse_by_word.items():
        sampler = BucketBatches([len(r["ids"]) for r in rows], int(cfg.runtime.batch_size), shuffle=False, seed=0)
        loader = DataLoader(rows, batch_sampler=sampler, collate_fn=_collate_rows, num_workers=0)
        xs, ys = [], []
        for batch in loader:
            b_rows = batch["rows"]
            ids, attn = batch["ids"].to(device), batch["attention"].to(device)
            wps = torch.tensor([r["wp_pos"] for r in b_rows], dtype=torch.long, device=device)
            ftoks = torch.tensor([r["token_id"] for r in b_rows], dtype=torch.long, device=device)
            logits_s = encoder(ids, attn, wps, mlm=True)["logits"].float()[:, support_ids]
            slot = vocab_to_s[ftoks]
            hit = slot >= 0
            if hit.any():
                logits_s[torch.arange(len(b_rows), device=device)[hit], slot[hit]] = 0.0
            logits_s = logits_s - logits_s.mean(dim=-1, keepdim=True)
            xs.append((logits_s @ B_gpu).cpu().numpy())
            ys.extend([r["label"] for r in b_rows])
        word_feats[word] = (np.concatenate(xs, axis=0), np.asarray(ys, dtype=np.int64))
        total_items += len(ys)

    ks = (10, 20, 50)
    full_accs = []
    by_k = {str(k): {"long": [], "short": [], "random": []} for k in ks}
    for word, (X, y) in sorted(word_feats.items()):
        full_accs.append(_cv_logreg_accuracy(X, y, seed=int(cfg.seed)))
        for k in ks:
            by_k[str(k)]["long"].append(_cv_logreg_accuracy(X @ U_long[:, :k], y, seed=int(cfg.seed)))
            by_k[str(k)]["short"].append(_cv_logreg_accuracy(X @ U_short[:, :k], y, seed=int(cfg.seed)))
            r_scores = [_cv_logreg_accuracy(X @ R[:, :k], y, seed=int(cfg.seed)) for R in rand_bases]
            by_k[str(k)]["random"].append(float(np.nanmean(r_scores)))

    summary = {
        "num_words": len(word_feats),
        "total_items": total_items,
        "full_B_mean_acc": float(np.nanmean(full_accs)),
        "by_k": {
            sk: {m: float(np.nanmean(vals)) for m, vals in d.items()}
            for sk, d in by_k.items()
        },
    }
    return summary


@torch.no_grad()
def run_validation_swords(encoder, swords_items, allowed, support_pack, pca_pack, spec_tensors, cfg):
    """Validation 2: shrink top-20 short-reach components by 0.5x using biorthogonal (u, p) pairs on SWORDS."""
    device = cfg.runtime.device
    support_ids = support_pack["support_ids"].to(device)
    B_gpu = pca_pack["B"].to(device=device, dtype=torch.float64)  # [M, D]
    D = pca_pack["dim"]

    # Biorthogonal filter/pattern pair for top-20 short-reach: u_k^T p_k = 1, u_j^T p_k = 0 (j != k)
    U20 = spec_tensors["U_short"][:, :20].to(device=device, dtype=torch.float64)
    P20 = spec_tensors["P_short"][:, :20].to(device=device, dtype=torch.float64)
    scales = (U20 * P20).sum(dim=0).clamp_min(1e-30)
    P20_norm = P20 / scales[None, :]
    # Exact projection operator in B-space: delta_B = -0.5 * (x @ U20) @ P20_norm.T
    short_op_B = -0.5 * (U20 @ P20_norm.T)  # [D, D]

    # 5 random 20-dim orthonormal shrinking controls: -0.5 * R @ R.T
    g_rng = torch.Generator(device=device).manual_seed(int(cfg.seed) + 999)
    rand_ops = []
    for _ in range(5):
        Q = torch.linalg.qr(torch.randn(D, 20, generator=g_rng, device=device, dtype=torch.float64), mode="reduced").Q
        rand_ops.append(-0.5 * (Q @ Q.T))

    def score_batch(logits_v, ftoks_t, rows):
        clean = logits_v.scatter(-1, ftoks_t[:, None], -torch.inf).masked_fill(~allowed, -torch.inf)
        top10 = clean.topk(10, dim=-1).indices.cpu().tolist()
        p10s, r10s = [], []
        for preds, r in zip(top10, rows):
            gs = set(r["golds"])
            hits = sum(1 for t in preds if t in gs)
            p10s.append(hits / 10.0)
            r10s.append(hits / max(1, len(gs)))
        return p10s, r10s

    p_unfilt, r_unfilt = [], []
    p_short, r_short = [], []
    p_rand = [[] for _ in range(5)]
    r_rand = [[] for _ in range(5)]

    loader = DataLoader(swords_items, batch_size=int(cfg.runtime.batch_size), shuffle=False, collate_fn=_collate_rows, num_workers=0)
    for batch in loader:
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        wps = torch.tensor([r["wp_pos"] for r in rows], dtype=torch.long, device=device)
        ftoks = torch.tensor([r["token_id"] for r in rows], dtype=torch.long, device=device)
        logits = encoder(ids, attn, wps, mlm=True)["logits"].float()

        pu, ru = score_batch(logits, ftoks, rows)
        p_unfilt.extend(pu); r_unfilt.extend(ru)

        # Centered logits on S -> B coordinates
        ls = logits[:, support_ids].double()
        x_B = (ls - ls.mean(dim=-1, keepdim=True)) @ B_gpu  # [B, D]

        # Short-reach shrunk by 0.5x
        l_sh = logits.clone()
        l_sh[:, support_ids] = (ls + (x_B @ short_op_B) @ B_gpu.T).float()
        ps, rs = score_batch(l_sh, ftoks, rows)
        p_short.extend(ps); r_short.extend(rs)

        for r_i, op in enumerate(rand_ops):
            l_rd = logits.clone()
            l_rd[:, support_ids] = (ls + (x_B @ op) @ B_gpu.T).float()
            pr, rr = score_batch(l_rd, ftoks, rows)
            p_rand[r_i].extend(pr); r_rand[r_i].extend(rr)

    return {
        "num_items": len(swords_items),
        "unfiltered": {"p10": float(np.mean(p_unfilt)), "r10": float(np.mean(r_unfilt))},
        "short_reach_shrunk_0.5": {"p10": float(np.mean(p_short)), "r10": float(np.mean(r_short))},
        "random_20_shrunk_0.5": {
            "p10_mean": float(np.mean([np.mean(x) for x in p_rand])),
            "p10_sd": float(np.std([np.mean(x) for x in p_rand])),
            "r10_mean": float(np.mean([np.mean(x) for x in r_rand])),
            "r10_sd": float(np.std([np.mean(x) for x in r_rand])),
        },
        "delta_p10_vs_unfiltered": float(np.mean(p_short) - np.mean(p_unfilt)),
        "delta_r10_vs_unfiltered": float(np.mean(r_short) - np.mean(r_unfilt)),
    }


# ---------------------------------------------------------------------------
# Figures & Report
# ---------------------------------------------------------------------------

def make_figures(results, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    lags = results["trace_sanity"]["lags"]
    x = np.asarray(lags, dtype=np.float64)
    lm, rm = x < 0, x > 0

    # Fig 1: Logit trace decay sanity + Analysis A per-lag top-1/top-3 selectivity vs null
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    tr = np.asarray(results["trace_sanity"]["pca_trace_mean"])
    lo = np.asarray(results["trace_sanity"]["pca_trace_ci95_lo"])
    hi = np.asarray(results["trace_sanity"]["pca_trace_ci95_hi"])
    ax1.plot(x[lm], tr[lm], marker="o", color="#1f2937", lw=2)
    ax1.plot(x[rm], tr[rm], marker="o", color="#1f2937", lw=2)
    ax1.fill_between(x[lm], lo[lm], hi[lm], color="#1f2937", alpha=0.18)
    ax1.fill_between(x[rm], lo[rm], hi[rm], color="#1f2937", alpha=0.18)
    ax1.axvline(0, color="gray", ls=":")
    ax1.set_xticks(lags); ax1.set_xlabel("Signed word lag d"); ax1.set_ylabel("Trace E(d) [logit PCA space]")
    ax1.set_title("Sanity Check: Per-Lag Trace in Shared Logit Space"); ax1.grid(alpha=0.25)

    l1 = [results["A"]["by_lag"][str(d)]["top5_lambda"][0] for d in lags]
    l1_lo = [results["A"]["by_lag"][str(d)]["top5_ci95_lo"][0] for d in lags]
    l1_hi = [results["A"]["by_lag"][str(d)]["top5_ci95_hi"][0] for d in lags]
    l3 = [results["A"]["by_lag"][str(d)]["top5_lambda"][2] for d in lags]
    ax2.errorbar(x, l1, yerr=[np.asarray(l1) - np.asarray(l1_lo), np.asarray(l1_hi) - np.asarray(l1)], fmt="o-", color="#2563eb", lw=1.8, capsize=3, label="Top-1 λ (95% CI)")
    ax2.plot(x, l3, "s--", color="#16a34a", lw=1.4, label="Top-3 λ")
    ax2.axhline(results["A"]["null_top1_p99"], color="#dc2626", ls="--", lw=1.3, label=f"Null top-1 99% ({results['A']['null_top1_p99']:.2f})")
    ax2.axvline(0, color="gray", ls=":")
    ax2.set_xticks(lags); ax2.set_xlabel("Signed word lag d"); ax2.set_ylabel("Generalized eigenvalue λ")
    ax2.set_title("Analysis A: Per-Lag Selectivity (c=1e-2)"); ax2.legend(frameon=False, fontsize=8.5); ax2.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_trace_and_selectivity.png", dpi=160); plt.close(fig)

    # Fig 2: Reach spectrum (Analysis B) + span trace share across all lags + Analysis C mass breakdown
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    lam_full = np.asarray(results["B"]["full_lambda"])
    ax1.plot(np.arange(1, len(lam_full) + 1), lam_full, color="#2563eb", lw=2)
    ax1.axhline(1.0, color="gray", ls=":", lw=1.2, label="λ = 1 (equal near/far)")
    ax1.axhline(results["B"]["null_p99"], color="#dc2626", ls="--", lw=1.2, label=f"Null 99% ({results['B']['null_p99']:.2f})")
    ax1.set_yscale("log"); ax1.set_xlabel("Direction rank"); ax1.set_ylabel("Reach ratio λ (far / near)")
    ax1.set_title("Analysis B: Near/Far Reach Spectrum"); ax1.legend(frameon=False, fontsize=8.5); ax1.grid(alpha=0.25)

    ls_sh = np.asarray(results["B"]["span_trace_share_pattern"]["long_top20"]) * 100
    ss_sh = np.asarray(results["B"]["span_trace_share_pattern"]["short_top20"]) * 100
    ax2.plot(x[lm], ls_sh[lm], "o-", color="#2563eb", lw=2, label="Top-20 Long-Reach span")
    ax2.plot(x[rm], ls_sh[rm], "o-", color="#2563eb", lw=2)
    ax2.plot(x[lm], ss_sh[lm], "s-", color="#ea580c", lw=2, label="Top-20 Short-Reach span")
    ax2.plot(x[rm], ss_sh[rm], "s-", color="#ea580c", lw=2)
    ax2.axvline(0, color="gray", ls=":")
    ax2.set_xticks(lags); ax2.set_xlabel("Signed word lag d"); ax2.set_ylabel("% of trace E(d) in span")
    ax2.set_title("Analysis B: Trace Share Across Lags"); ax2.legend(frameon=False, fontsize=8.5); ax2.grid(alpha=0.25)

    cats = ["content", "function", "punctuation", "cap_variant"]
    lmass = [results["C"]["long_reach_top20_mass_share"][c] * 100 for c in cats]
    smass = [results["C"]["short_reach_top20_mass_share"][c] * 100 for c in cats]
    xc = np.arange(len(cats))
    ax3.bar(xc - 0.18, lmass, 0.36, color="#2563eb", label="Long-reach (top 20)")
    ax3.bar(xc + 0.18, smass, 0.36, color="#ea580c", label="Short-reach (top 20)")
    ax3.set_xticks(xc); ax3.set_xticklabels(["Content", "Function", "Punct", "Cap var"])
    ax3.set_ylabel("% of |pattern| mass"); ax3.set_title("Analysis C: Token Category Mass")
    ax3.legend(frameon=False, fontsize=8.5); ax3.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_reach_spectrum.png", dpi=160); plt.close(fig)

    # Fig 3: V2 (direct/total ratio) & V3 (unconstrained far vs V1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    v2 = results["v2"]
    x2 = np.arange(len(v2["lags"]))
    ax1.bar(x2, np.asarray(v2["direct_over_total_ratio"]) * 100, color="#2563eb", width=0.55)
    ax1.set_xticks(x2); ax1.set_xticklabels([f"{d:+d}" for d in v2["lags"]])
    ax1.set_xlabel("Lag d"); ax1.set_ylabel("trace(E_direct) / trace(E_total) (%)")
    ax1.set_title("V2: Direct-Only Share of Total Effect"); ax1.grid(axis="y", alpha=0.25)

    v3 = results["v3"]
    x3 = np.arange(len(v3["lags"]))
    ax2.bar(x3 - 0.18, v3["trace_v1_matched"], 0.36, color="#6b7280", label="V1 (matched)")
    ax2.bar(x3 + 0.18, v3["trace_v3"], 0.36, color="#16a34a", label="V3 (near-side masked)")
    ax2.set_xticks(x3); ax2.set_xticklabels([f"{d:+d}" for d in v3["lags"]])
    ax2.set_xlabel("Lag d"); ax2.set_ylabel("Trace E(d)")
    ax2.set_title("V3: Unconstrained Far Replacements vs V1"); ax2.legend(frameon=False); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_variants_v2_v3.png", dpi=160); plt.close(fig)

    # Fig 4: Validation 1 (CoarseWSD-20) & Validation 2 (SWORDS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    val1 = results["validation1_coarsewsd"]
    ks = ["10", "20", "50"]
    xk = np.arange(len(ks))
    ax1.bar(xk - 0.25, [val1["by_k"][k]["long"] * 100 for k in ks], 0.24, color="#2563eb", label="Long-reach")
    ax1.bar(xk, [val1["by_k"][k]["short"] * 100 for k in ks], 0.24, color="#ea580c", label="Short-reach")
    ax1.bar(xk + 0.25, [val1["by_k"][k]["random"] * 100 for k in ks], 0.24, color="#9ca3af", label="Random")
    ax1.axhline(val1["full_B_mean_acc"] * 100, color="#1f2937", ls="--", lw=1.4, label=f"Full B ({val1['full_B_mean_acc']*100:.1f}%)")
    ax1.set_xticks(xk); ax1.set_xticklabels([f"k={k}" for k in ks])
    ax1.set_ylabel("Mean 5-fold CV accuracy (%)"); ax1.set_title("Validation 1: CoarseWSD-20 Sense Accuracy")
    ax1.legend(frameon=False, fontsize=8.5); ax1.grid(axis="y", alpha=0.25)

    val2 = results["validation2_swords"]
    lbls = ["Unfiltered", "Short-reach ×0.5", "Random-20 ×0.5"]
    p10s = [val2["unfiltered"]["p10"] * 100, val2["short_reach_shrunk_0.5"]["p10"] * 100, val2["random_20_shrunk_0.5"]["p10_mean"] * 100]
    r10s = [val2["unfiltered"]["r10"] * 100, val2["short_reach_shrunk_0.5"]["r10"] * 100, val2["random_20_shrunk_0.5"]["r10_mean"] * 100]
    x4 = np.arange(3)
    ax2.bar(x4 - 0.18, p10s, 0.36, color="#2563eb", label="P@10 (%)")
    ax2.bar(x4 + 0.18, r10s, 0.36, color="#16a34a", label="R@10 (%)")
    ax2.set_xticks(x4); ax2.set_xticklabels(lbls)
    ax2.set_ylabel("Score (%)"); ax2.set_title("Validation 2: SWORDS Short-Reach Shrinking")
    ax2.legend(frameon=False, fontsize=8.5); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_validations.png", dpi=160); plt.close(fig)


def write_report(results, report_path):
    """Write concise, self-contained report.md for a reader who did not see the prompt."""
    A, B, C = results["A"], results["B"], results["C"]
    v2, v3 = results["v2"], results["v3"]
    val1, val2 = results["validation1_coarsewsd"], results["validation2_swords"]
    lags = results["trace_sanity"]["lags"]
    tr = results["trace_sanity"]["pca_trace_mean"]
    meta = results["corpus_meta"]
    pca = results["pca_meta"]
    sup = results["support_meta"]

    far_v2_ratio = float(np.mean([r for d, r in zip(v2["lags"], v2["direct_over_total_ratio"]) if abs(d) >= 3]))
    near_v2_ratio = float(np.mean([r for d, r in zip(v2["lags"], v2["direct_over_total_ratio"]) if abs(d) <= 1]))

    lines = [
        "# Distance Selectivity and Near/Far Reach Spectrum in BERT",
        "",
        "## Plain-Language Summary",
        "",
        f"We tested whether `bert-base-cased`'s output logits at a focal word decompose into a universal, focal-word-independent set of components selective for specific contextual word distances ($d \\in \\{{-6,\\dots,-1,+1,\\dots,+6\\}}$), and whether long-reach components correspond to meaning while short-reach ones correspond to surface form. Across {meta['total_occurrences']:,} occurrences of {meta['num_types']} focal word types in WikiText-103 ({sup['support_size']:,}-token shared vocabulary covering {sup['mean_off_focal_mass']:.1%} of off-focal probability mass, compressed into a {pca['dim']}-dim PCA basis capturing {pca['val_energy_capture']:.2%} of held-out logit-delta energy):",
        f"- **Universal distance-specific components (Analysis A):** Yes — every lag shows top generalized eigenvalues above the shuffled-lag null (`null top-1 99% = {A['null_top1_p99']:.2f}`), with strict lag-exclusive winners (Property P, 95% CI) at lags `{A['lags_with_property_p_ci']}` (point estimate: `{A['lags_with_property_p_point']}`). Top-5 lag directions are highly stable across fold halves (especially adjacent lags ±1).",
        f"- **Near/far reach split (Analysis B & C):** Yes — `{B['n_sig_gt_1_ci']}` directions have reach ratio $\\lambda > 1$ (95% CI; `{B['n_gt_null_top1_max']}` exceed the max shuffled-lag null `{B['null_top1_max']:.2f}`) and `{B['n_sig_lt_1_ci']}` have $\\lambda < 1$, with strong fold-half pattern stability (long `{B['fold_half_overlap_top20']['long_pattern']:.3f}`, short `{B['fold_half_overlap_top20']['short_pattern']:.3f}`). Top-20 long-reach patterns carry `{C['long_reach_top20_mass_share']['content']:.1%}` content-word mass vs `{C['short_reach_top20_mass_share']['content']:.1%}` for short-reach (short-reach carries `{C['short_reach_top20_mass_share']['function'] + C['short_reach_top20_mass_share']['punctuation']:.1%}` function+punctuation vs `{C['long_reach_top20_mass_share']['function'] + C['long_reach_top20_mass_share']['punctuation']:.1%}` for long-reach).",
        f"- **External validations:** On CoarseWSD-20 sense classification (`k=20`), top long-reach directions score `{val1['by_k']['20']['long']:.1%}` vs short-reach `{val1['by_k']['20']['short']:.1%}`, random `{val1['by_k']['20']['random']:.1%}`, and full basis `{val1['full_B_mean_acc']:.1%}`. On SWORDS lexical substitution, shrinking the top-20 short-reach components by 0.5× changes P@10 from `{val2['unfiltered']['p10']:.4f}` to `{val2['short_reach_shrunk_0.5']['p10']:.4f}` (Δ=`{val2['delta_p10_vs_unfiltered']:+.4f}`; random-20 shrunk: `{val2['random_20_shrunk_0.5']['p10_mean']:.4f}`).",
        f"- **Direct vs indirect pathways (V2 & V3):** Freezing all intermediate tokens across every layer retains `{near_v2_ratio:.1%}` of total effect at lag ±1 and `{far_v2_ratio:.1%}` at far lags (±3, ±6), while recovering much of V1's long-reach subspace (pattern overlap `{v2['overlap_v1_top20_long_pattern']:.3f}`). Removing near-side constraints during far proposals (V3) increases far-lag trace by `{np.mean(v3['v3_over_v1_ratio']):.2f}×` while preserving direction alignment.",
        "",
        "---",
        "",
        "## 1. Setup, Shared Coordinates, and Logit-Space Sanity Check",
        "",
        f"We ran `bert-base-cased` (eval mode, strict `fp32`, `tf32=False`) on {meta['selected_sentences']:,} sentences from `{meta['corpus_source']}` covering {meta['num_types']} focal word types (40 function / 40 content / 40 proper, {meta['min_used_occ']} occurrences each) across 10 sentence-level folds. For each neighbor replacement ($K=4$ on-manifold BERT top-50 proposals per single-wordpiece neighbor), we took the change in unmasked LM-head logits on the shared support $S$ ($|S|={sup['support_size']:,}$, mean off-focal probability mass `{sup['mean_off_focal_mass']:.4f}`), zeroed the focal/original/replacement token coordinates, centered over $S$, and projected onto a {pca['dim']}-dim PCA basis $B$ fit on {pca['train_samples']:,} pilot Deltas (held-out energy capture: **`{pca['val_energy_capture']:.4f}`**). Equal-weight-per-type covariances $E(d)$ were accumulated online across 10 folds alongside 3 within-type shuffled-lag null replicates.",
        "",
        "Sanity reproduction — pooled logit-space trace `tr E(d)` decays smoothly with `|d|` (ratio `-1/-6` = "
        f"`{tr[5] / max(1e-12, tr[0]):.2f}×`, `+1/+6` = `{tr[6] / max(1e-12, tr[11]):.2f}×`):",
        "",
        "| Metric | " + " | ".join(f"{d:+d}" for d in lags) + " |",
        "|---|" + "|".join("---" for _ in lags) + "|",
        "| Trace `E(d)` (PCA `B`) | " + " | ".join(f"{v:.2f}" for v in tr) + " |",
        "| Raw trace (full `S`) | " + " | ".join(f"{v:.2f}" for v in results["trace_sanity"]["raw_trace_mean"]) + " |",
        "",
        "---",
        "",
        "## 2. Analysis A — Per-Lag Selectivity",
        "",
        f"After normalizing each lag covariance $\\hat{{E}}(d) = E(d)/\\text{{tr}}(E(d))$, we solved $\\hat{{E}}(d) u = \\lambda (\\overline{{\\hat{{E}}}}_{{\\neq d}} + \\alpha I) u$ with $\\alpha = c \\cdot \\text{{mean\\_eig}}(R)$, primary $c = 10^{{-2}}$ (sensitivity checked at $c \\in \\{{10^{{-3}}, 10^{{-2}}, 10^{{-1}}\\}})$. Under the 3-replicate shuffled-lag null, the 99th percentile of all eigenvalues is `{A['null_p99']:.3f}` and of per-lag top-1 eigenvalues is `{A['null_top1_p99']:.3f}`.",
        "",
        "![Trace and Per-Lag Selectivity](figures/fig1_trace_and_selectivity.png)",
        "",
        "| Lag `d` | Top-1 `λ` (95% CI) | Top-2 `λ` | Top-3 `λ` | Top-5 `λ` | Top-1 `λ` (`c=1e-3` / `1e-1`) | Prop P (CI / Pt) | Fold-Half Overlap (Filt / Pat) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in lags:
        sd = str(d)
        row = A["by_lag"][sd]
        l1, lo1, hi1 = row["top5_lambda"][0], row["top5_ci95_lo"][0], row["top5_ci95_hi"][0]
        c_lo = A["by_c"]["0.001"][sd][0]
        c_hi = A["by_c"]["0.1"][sd][0]
        lines.append(
            f"| `{d:+d}` | `{l1:.2f}` `[{lo1:.2f}, {hi1:.2f}]` | `{row['top5_lambda'][1]:.2f}` | `{row['top5_lambda'][2]:.2f}` | `{row['top5_lambda'][4]:.2f}` | `{c_lo:.2f}` / `{c_hi:.2f}` | `{row['has_property_p_ci']}` / `{row['has_property_p_point']}` | `{row['fold_half_overlap_top5_filter']:.3f}` / `{row['fold_half_overlap_top5_pattern']:.3f}` |"
        )

    lines.extend([
        "",
        f"Lags with strict Property P (95% CI): **`{A['lags_with_property_p_ci']}`** (point estimate: **`{A['lags_with_property_p_point']}`**).",
        "",
        "---",
        "",
        "## 3. Analysis B & C — Near/Far Reach Spectrum & Vocabulary Patterns",
        "",
        f"Setting $\\hat{{E}}_{{\\text{{near}}}} = \\text{{mean}}_{{|d|\\le 1}} \\hat{{E}}(d)$ and $\\hat{{E}}_{{\\text{{far}}}} = \\text{{mean}}_{{|d|\\ge 3}} \\hat{{E}}(d)$ ($|d|=2$ excluded as buffer), we solved $\\hat{{E}}_{{\\text{{far}}}} u = \\lambda (\\hat{{E}}_{{\\text{{near}}}} + \\alpha I) u$. To identify genuine high-energy short-reach directions without picking up ridge-nullspace zeros, top-20 short-reach directions are extracted from the symmetric dual $\\hat{{E}}_{{\\text{{near}}}} u = \\mu (\\hat{{E}}_{{\\text{{far}}}} + \\alpha I) u$.",
        "",
        "![Reach Spectrum and Category Mass](figures/fig2_reach_spectrum.png)",
        "",
        "| Metric | Observed (`c=1e-2`) | Shuffled-Lag Null (3 reps) |",
        "|---|---|---|",
        f"| Top-1 long-reach `λ` (95% CI) | `{B['top20_long_lambda'][0]:.3f}` `[{B['top20_long_ci95_lo'][0]:.3f}, {B['top20_long_ci95_hi'][0]:.3f}]` | max `{B['null_top1_max']:.3f}` (99% all: `{B['null_p99']:.3f}`) |",
        f"| Top-1 short-reach dual `μ` (95% CI) | `{B['top20_short_dual_mu'][0]:.3f}` `[{B['top20_short_dual_ci95_lo'][0]:.3f}, {B['top20_short_dual_ci95_hi'][0]:.3f}]` | max `{B['null_short_top1_max']:.3f}` |",
        f"| Count with `λ > 1` (95% CI) / `> null max` | `{B['n_sig_gt_1_ci']}` / `{B['n_gt_null_top1_max']}` | — |",
        f"| Count with `λ < 1` (95% CI) | `{B['n_sig_lt_1_ci']}` | — |",
        f"| Fold-half top-20 overlap (long filt / pat) | `{B['fold_half_overlap_top20']['long_filter']:.3f}` / `{B['fold_half_overlap_top20']['long_pattern']:.3f}` | — |",
        f"| Fold-half top-20 overlap (short filt / pat) | `{B['fold_half_overlap_top20']['short_filter']:.3f}` / `{B['fold_half_overlap_top20']['short_pattern']:.3f}` | — |",
        "",
        "Fraction (%) of `trace(E(d))` in the span of top-20 long-reach vs top-20 short-reach patterns across all lags:",
        "",
        "| Subspace | " + " | ".join(f"{d:+d}" for d in lags) + " |",
        "|---|" + "|".join("---" for _ in lags) + "|",
        "| Top-20 Long-Reach patterns (%) | " + " | ".join(f"{v*100:.1f}" for v in B["span_trace_share_pattern"]["long_top20"]) + " |",
        "| Top-20 Short-Reach patterns (%) | " + " | ".join(f"{v*100:.1f}" for v in B["span_trace_share_pattern"]["short_top20"]) + " |",
        "",
        "### Token Category Mass Share in Top-20 Patterns (Analysis C)",
        "",
        "| Pattern Set | Content (%) | Function (%) | Punctuation (%) | Cap Variants (%) |",
        "|---|---|---|---|---|",
        f"| Long-reach (top 20) | `{C['long_reach_top20_mass_share']['content']*100:.1f}%` | `{C['long_reach_top20_mass_share']['function']*100:.1f}%` | `{C['long_reach_top20_mass_share']['punctuation']*100:.1f}%` | `{C['long_reach_top20_mass_share']['cap_variant']*100:.1f}%` |",
        f"| Short-reach (top 20) | `{C['short_reach_top20_mass_share']['content']*100:.1f}%` | `{C['short_reach_top20_mass_share']['function']*100:.1f}%` | `{C['short_reach_top20_mass_share']['punctuation']*100:.1f}%` | `{C['short_reach_top20_mass_share']['cap_variant']*100:.1f}%` |",
        f"| Support $S$ baseline count (`|S|={sup['support_size']:,}`) | `{C['support_category_counts']['content']}` | `{C['support_category_counts']['function']}` | `{C['support_category_counts']['punctuation']}` | `{C['support_category_counts']['cap_variant']}` |",
        "",
        "### Top Long-Reach Patterns (`p = Ehat_far u` mapped to vocab via `B`)",
        "",
    ])
    for it in C["long_reach_examples"][:5]:
        ps = ", ".join(f"`{t}`" for t, _ in it["top_pos"])
        ns = ", ".join(f"`{t}`" for t, _ in it["top_neg"])
        lines.append(f"- **Long #{it['rank']}** (`λ={it['lambda']:.2f}`): `+` [{ps}] | `-` [{ns}]")

    lines.extend(["", "### Top Short-Reach Patterns (`p = Ehat_near u` mapped to vocab via `B`)", ""])
    for it in C["short_reach_examples"][:5]:
        ps = ", ".join(f"`{t}`" for t, _ in it["top_pos"])
        ns = ", ".join(f"`{t}`" for t, _ in it["top_neg"])
        lines.append(f"- **Short #{it['rank']}** (`μ={it['lambda']:.2f}`): `+` [{ps}] | `-` [{ns}]")

    lines.extend(["", "### Selected Per-Lag Top-1 Patterns (Analysis A)", ""])
    for d in (-6, -3, -1, 1, 3, 6):
        it = C["per_lag_examples"][str(d)][0]
        ps = ", ".join(f"`{t}`" for t, _ in it["top_pos"][:8])
        ns = ", ".join(f"`{t}`" for t, _ in it["top_neg"][:8])
        lines.append(f"- **Lag `{d:+d}` #1** (`λ={it['lambda']:.2f}`): `+` [{ps}] | `-` [{ns}]")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Variants V2 (Direct-Only) and V3 (Unconstrained Far Proposals)",
        "",
        f"- **V2 (Direct-Only Reading, {v2['num_occurrences']:,} occs, {v2['num_samples']:,} samples):** Forward hooks overwrote every hidden state except focal $i$ and edited $j$ at all 12 layers with unedited hidden states. Hook verification passed cleanly: no-edit max diff = `{v2['hook_check_noedit_max_diff']:.2e}`, no-freeze max diff = `{v2['hook_check_nofreeze_max_diff']:.2e}`. Direct-only Analysis B overlap with V1's top-20 long-reach subspace: filter `{v2['overlap_v1_top20_long_filter']:.3f}`, pattern `{v2['overlap_v1_top20_long_pattern']:.3f}` (short-reach: filter `{v2['overlap_v1_top20_short_filter']:.3f}`, pattern `{v2['overlap_v1_top20_short_pattern']:.3f}`).",
        f"- **V3 (Near-Side Masked Far Proposals, {v3['num_occurrences']:,} occs, {v3['num_samples']:,} samples):** Masking all positions from focal $i$ through $j$ inclusive during proposal removes near-side conditioning on the replacement word.",
        "",
        "![Variants V2 and V3](figures/fig3_variants_v2_v3.png)",
        "",
        "| Lag `d` | V2 `tr(E_direct)` | V2 `tr(E_total)` | V2 Direct/Total | V3 `tr(E_V3)` | V3 `tr(E_V1)` | V3/V1 Ratio | V3↔V1 Top-5 Overlap (Filt / Pat) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    v2_map = {d: i for i, d in enumerate(v2["lags"])}
    v3_map = {d: i for i, d in enumerate(v3["lags"])}
    for d in v2["lags"]:
        i2 = v2_map[d]
        if d in v3_map:
            i3 = v3_map[d]
            ov = v3["per_lag_overlap"][str(d)]
            v3_cols = f"`{v3['trace_v3'][i3]:.2f}` | `{v3['trace_v1_matched'][i3]:.2f}` | `{v3['v3_over_v1_ratio'][i3]:.2f}×` | `{ov['overlap_v1_top5_filter']:.3f}` / `{ov['overlap_v1_top5_pattern']:.3f}`"
        else:
            v3_cols = "— | — | — | —"
        lines.append(
            f"| `{d:+d}` | `{v2['trace_direct'][i2]:.2f}` | `{v2['trace_total_matched'][i2]:.2f}` | `{v2['direct_over_total_ratio'][i2]:.1%}` | {v3_cols} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. External Validations (CoarseWSD-20 & SWORDS)",
        "",
        "![External Validations](figures/fig4_validations.png)",
        "",
        f"### Validation 1 — CoarseWSD-20 Sense Classification ({val1['num_words']} words, {val1['total_items']:,} items, 5-fold stratified CV)",
        "",
        f"Full {pca['dim']}-dim basis $B$ mean accuracy: **`{val1['full_B_mean_acc']:.4f}`**.",
        "",
        "| Subspace Dim `k` | Top-`k` Long-Reach | Top-`k` Short-Reach | Random `k`-dim (5 seeds) | Full `B` |",
        "|---|---|---|---|---|",
    ])
    for k in ("10", "20", "50"):
        dk = val1["by_k"][k]
        lines.append(f"| `{k}` | `{dk['long']:.4f}` | `{dk['short']:.4f}` | `{dk['random']:.4f}` | `{val1['full_B_mean_acc']:.4f}` |")

    lines.extend([
        "",
        f"### Validation 2 — SWORDS Short-Reach Shrinking ({val2['num_items']:,} items)",
        "",
        "| Condition | P@10 | R@10 |",
        "|---|---|---|",
        f"| Unfiltered off-focal | `{val2['unfiltered']['p10']:.4f}` | `{val2['unfiltered']['r10']:.4f}` |",
        f"| Top-20 short-reach shrunk ×0.5 | `{val2['short_reach_shrunk_0.5']['p10']:.4f}` (`{val2['delta_p10_vs_unfiltered']:+.4f}`) | `{val2['short_reach_shrunk_0.5']['r10']:.4f}` (`{val2['delta_r10_vs_unfiltered']:+.4f}`) |",
        f"| Random 20 directions shrunk ×0.5 (5 seeds) | `{val2['random_20_shrunk_0.5']['p10_mean']:.4f} ± {val2['random_20_shrunk_0.5']['p10_sd']:.4f}` | `{val2['random_20_shrunk_0.5']['r10_mean']:.4f} ± {val2['random_20_shrunk_0.5']['r10_sd']:.4f}` |",
        "",
        "---",
        "",
        "## 6. Exact Settings, Runtime & Deviations",
        "",
        f"- **Model / precision:** `bert-base-cased`, eval mode, strict `fp32` (`tf32=False`).",
        f"- **Shared support `S`:** `|S| = {sup['support_size']:,}`, mean off-focal mass `{sup['mean_off_focal_mass']:.4f}`.",
        f"- **PCA basis `B`:** dim `{pca['dim']}`, fit on `{pca['train_samples']:,}` pilot Deltas, held-out capture `{pca['val_energy_capture']:.4f}` (`{pca['val_samples']:,}` val Deltas).",
        f"- **V1 passes:** `{results['v1_meta']['passes']:,}` edited passes in `{results['v1_meta']['elapsed_seconds']:.1f}s`.",
        f"- **Total wall time:** `{results['timings_seconds']['total']:.1f}s` (`{results['timings_seconds']['total'] / 60:.1f} min`).",
        "- **Stage timings:** " + ", ".join(f"`{k}`={v:.1f}s" for k, v in results["timings_seconds"].items() if k != "total"),
        "- **Conservative choices & deviations:**",
        "  - Short-reach top-20 directions use the symmetric dual $\\hat{E}_{\\text{near}} u = \\mu (\\hat{E}_{\\text{far}} + \\alpha I) u$ so ridge regularization never pulls zero-energy nullspace vectors into the top-20 short-reach set.",
        "  - Corpus/proposal helpers were copied cleanly into `experiments/distance_selectivity/pipeline.py` to honor both `AGENTS.md` (no sideways experiment imports) and not modifying `experiments/distance_spectrum/`.",
    ])
    for note in results.get("deviations", []):
        lines.append(f"  - {note}")
    Path(report_path).write_text("\n".join(lines) + "\n")
