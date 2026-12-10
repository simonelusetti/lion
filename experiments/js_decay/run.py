"""Experiment js_decay: Part 1 SemCor JS decay & fits, Part 2 fp16-vs-fp32 floor, Part 3 SWORDS decay."""
from collections import defaultdict
import math
from pathlib import Path
import time

from forge import run, start_run
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from scipy.optimize import least_squares
from sklearn.metrics import roc_auc_score
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import bootstrap_ci, get_candidates
from library.io import absolute
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    bert_full_vocab_logits,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
    run_batched_support,
    support_probs_and_logp_vec,
)
from library.runtime import configure


# ---------------------------------------------------------------------------
# Part 1: SemCor Decay Curves (D_pair, D_target) + Power-law / Exp / Floor Fits
# ---------------------------------------------------------------------------

def _compute_d_pair_and_target(js_stack, q):
    """Given js_stack [n_sk, C, C] and q [C] (orig at index 0), return (D_pair [n_sk], D_target [n_sk])."""
    C = len(q)
    # Pair-averaged: sum_{x != x'} q(x) q(x') JS_k(x, x') / sum_{x != x'} q(x) q(x')
    W = np.outer(q, q)
    np.fill_diagonal(W, 0.0)
    w_sum = float(W.sum())
    if w_sum > 1e-30:
        d_pair = (js_stack.astype(np.float64) * W[None, :, :]).sum(axis=(1, 2)) / w_sum
    else:
        d_pair = np.full(js_stack.shape[0], np.nan, dtype=np.float64)

    # Target-centred: sum_{x != w} q(x) JS_k(w, x) / sum_{x != w} q(x)  (w = index 0)
    q_oth = q[1:]
    qo_sum = float(q_oth.sum())
    if qo_sum > 1e-30:
        d_targ = (js_stack[:, 0, 1:].astype(np.float64) * q_oth[None, :]).sum(axis=1) / qo_sum
    else:
        d_targ = np.full(js_stack.shape[0], np.nan, dtype=np.float64)
    return d_pair, d_targ


def _fit_target_decay_models(ks, ds):
    """Fit power law, exponential, and power-law+floor (F >= 0) in log-D space on (ks, ds).
    Returns dict with parameters, log-space R^2, and BIC for all 3 models."""
    ok = np.isfinite(ds) & (ds > 0.0)
    k = ks[ok].astype(np.float64)
    d = ds[ok].astype(np.float64)
    n = len(k)
    if n < 4:
        return None
    y = np.log(d)
    ym = float(y.mean())
    ss_tot = float(((y - ym) ** 2).sum())
    if ss_tot <= 1e-18:
        return None

    # 1. Power law: log D = a - b * log|k|
    lx = np.log(k)
    lxm = float(lx.mean())
    b_pow = float(-((lx - lxm) * (y - ym)).sum() / max(1e-18, ((lx - lxm) ** 2).sum()))
    a_pow = float(ym + b_pow * lxm)
    yhat_pow = a_pow - b_pow * lx
    rss_pow = float(max(1e-30, ((y - yhat_pow) ** 2).sum()))
    r2_pow = float(1.0 - rss_pow / ss_tot)
    bic_pow = float(n * math.log(rss_pow / n) + 2.0 * math.log(n))

    # 2. Exponential: log D = a - |k| / L
    km = float(k.mean())
    slope_exp = float(((k - km) * (y - ym)).sum() / max(1e-18, ((k - km) ** 2).sum()))
    a_exp = float(ym - slope_exp * km)
    L_exp = float(-1.0 / slope_exp) if slope_exp < -1e-12 else float("inf")
    yhat_exp = a_exp + slope_exp * k
    rss_exp = float(max(1e-30, ((y - yhat_exp) ** 2).sum()))
    r2_exp = float(1.0 - rss_exp / ss_tot)
    bic_exp = float(n * math.log(rss_exp / n) + 2.0 * math.log(n))

    # 3. Power law + floor: D = A |k|^(-b) + F, F >= 0, fitted in log-D space (exact nested superset of pure power law!)
    # Parameterize (A >= 0, b >= 0, F >= 0); evaluate multiple F initializations including exact F=0 optimum!
    A0 = max(1e-12, math.exp(a_pow))
    b0 = max(0.0, b_pow)
    d_min = float(d.min())

    def _res_fn(params):
        A_p, b_p, F_p = params
        pred = np.maximum(1e-30, A_p * (k ** (-b_p)) + F_p)
        return np.log(pred) - y

    best_rss = rss_pow
    best_params = (A0, b0, 0.0)
    for f_init in (0.0, 0.25 * d_min, 0.8 * d_min, 1.5 * d_min):
        try:
            sol = least_squares(
                _res_fn, x0=[A0, max(b0, 0.5), f_init],
                bounds=([0.0, 0.0, 0.0], [np.inf, 20.0, np.inf]),
                method="trf", max_nfev=400,
            )
            rss_c = float(max(1e-30, (sol.fun ** 2).sum()))
            if rss_c < best_rss:
                best_rss = rss_c
                best_params = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]))
        except Exception:
            pass

    r2_fl = float(1.0 - best_rss / ss_tot)
    bic_fl = float(n * math.log(best_rss / n) + 3.0 * math.log(n))

    return {
        "n_points": int(n),
        "pow_b": b_pow, "pow_a": a_pow, "pow_r2": r2_pow, "pow_bic": bic_pow,
        "exp_L": L_exp, "exp_slope": slope_exp, "exp_r2": r2_exp, "exp_bic": bic_exp,
        "floor_A": best_params[0], "floor_b": best_params[1], "floor_F": best_params[2],
        "floor_r2": r2_fl, "floor_bic": bic_fl,
        "floor_beats_pow_bic": bool(bic_fl < bic_pow),
        "best_bic_model": min(("power_law", bic_pow), ("exponential", bic_exp), ("power_plus_floor", bic_fl), key=lambda x: x[1])[0],
    }


def run_part1_semcor(semcor_packs, target_wi_map, cfg):
    t0 = time.monotonic()
    dc = cfg.decay
    K_max = int(dc.max_abs_k)
    margin = int(dc.edge_margin)
    n_boot = int(dc.n_bootstrap)

    # Per-target curves [N, K_max] for slices: overall (side-avg), left, right, edge_robust
    slice_names = ("overall", "content", "function", "left", "right", "edge_robust")
    curves_target = {sn: [] for sn in slice_names}
    curves_pair = {sn: [] for sn in slice_names}
    curves_target_norm = {sn: [] for sn in slice_names}
    curves_pair_norm = {sn: [] for sn in slice_names}
    fits_all = []
    fits_by_pos = {"content": [], "function": []}

    for pack in semcor_packs:
        if not pack["readouts"]:
            continue
        tid = pack["target_id"]
        pos_g = pack["pos_group"]
        W = int(pack["sent_len"])
        twi = int(target_wi_map[tid])

        # Accumulate readout-level curves per |k| = 1..K_max for each spatial filter
        def _build_target_curve(mode):
            ro_t_list, ro_p_list = [], []
            for ro in pack["readouts"]:
                offs = ro["offsets_k"]
                dp, dt = _compute_d_pair_and_target(ro["js_stack"], ro["q"])
                arr_t = np.full(K_max, np.nan, dtype=np.float64)
                arr_p = np.full(K_max, np.nan, dtype=np.float64)
                for ak in range(1, K_max + 1):
                    if mode == "both":
                        m = np.abs(offs) == ak
                    elif mode == "left":
                        m = offs == -ak
                    elif mode == "right":
                        m = offs == ak
                    elif mode == "edge_robust":
                        pos_k = twi + offs
                        m = (np.abs(offs) == ak) & (pos_k >= margin) & (pos_k <= W - 1 - margin)
                    else:
                        raise ValueError(mode)
                    if m.any():
                        arr_t[ak - 1] = float(np.nanmean(dt[m]))
                        arr_p[ak - 1] = float(np.nanmean(dp[m]))
                ro_t_list.append(arr_t)
                ro_p_list.append(arr_p)
            # Average over the four readouts per target
            mt = np.nanmean(np.stack(ro_t_list, axis=0), axis=0)
            mp = np.nanmean(np.stack(ro_p_list, axis=0), axis=0)
            return mt, mp

        mt_all, mp_all = _build_target_curve("both")
        mt_l, mp_l = _build_target_curve("left")
        mt_r, mp_r = _build_target_curve("right")
        mt_e, mp_e = _build_target_curve("edge_robust")

        def _append(sn, mt, mp):
            curves_target[sn].append(mt)
            curves_pair[sn].append(mp)
            nt = mt / mt[0] if (np.isfinite(mt[0]) and mt[0] > 1e-30) else np.full(K_max, np.nan)
            np_ = mp / mp[0] if (np.isfinite(mp[0]) and mp[0] > 1e-30) else np.full(K_max, np.nan)
            curves_target_norm[sn].append(nt)
            curves_pair_norm[sn].append(np_)

        _append("overall", mt_all, mp_all)
        _append(pos_g, mt_all, mp_all)
        _append("left", mt_l, mp_l)
        _append("right", mt_r, mp_r)
        _append("edge_robust", mt_e, mp_e)

        # Fit models on side-averaged D_target for |k| = 1..20
        fit = _fit_target_decay_models(np.arange(1, K_max + 1), mt_all)
        if fit is not None:
            fit["target_id"] = tid
            fit["pos_group"] = pos_g
            fits_all.append(fit)
            fits_by_pos[pos_g].append(fit)

    def _agg_curves(mat_list, seed_off):
        mat = np.stack(mat_list, axis=0)  # [N, K_max]
        out = {}
        for ak in range(1, K_max + 1):
            col = mat[:, ak - 1]
            out[str(ak)] = {
                "mean": bootstrap_ci(col, n_boot, stat="mean", seed=seed_off + ak),
                "median": bootstrap_ci(col, n_boot, stat="median", seed=seed_off + 100 + ak),
            }
        return out

    curves_summary = {}
    for si, sn in enumerate(slice_names):
        curves_summary[sn] = {
            "n_targets": len(curves_target[sn]),
            "D_target": _agg_curves(curves_target[sn], 1000 + si * 200),
            "D_pair": _agg_curves(curves_pair[sn], 3000 + si * 200),
            "D_target_norm": _agg_curves(curves_target_norm[sn], 5000 + si * 200),
            "D_pair_norm": _agg_curves(curves_pair_norm[sn], 7000 + si * 200),
        }

    def _agg_fits(flist):
        def _q(vals):
            a = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
            if len(a) == 0:
                return {"n": 0, "median": float("nan"), "p25": float("nan"), "p75": float("nan"), "mean": float("nan")}
            return {
                "n": int(len(a)), "median": float(np.median(a)),
                "p25": float(np.percentile(a, 25)), "p75": float(np.percentile(a, 75)),
                "p90": float(np.percentile(a, 90)), "mean": float(a.mean()),
            }
        return {
            "n_fitted": len(flist),
            "power_law": {"b": _q([f["pow_b"] for f in flist]), "r2": _q([f["pow_r2"] for f in flist])},
            "exponential": {"L": _q([f["exp_L"] for f in flist]), "r2": _q([f["exp_r2"] for f in flist])},
            "power_plus_floor": {
                "b": _q([f["floor_b"] for f in flist]),
                "F": _q([f["floor_F"] for f in flist]),
                "r2": _q([f["floor_r2"] for f in flist]),
                "frac_F_gt_0": float(np.mean([f["floor_F"] > 1e-12 for f in flist])),
            },
            "frac_floor_beats_pow_bic": bootstrap_ci([1.0 if f["floor_beats_pow_bic"] else 0.0 for f in flist], n_boot, seed=801),
            "best_bic_model_fracs": {
                m: float(np.mean([f["best_bic_model"] == m for f in flist]))
                for m in ("power_law", "exponential", "power_plus_floor")
            },
        }

    return {
        "curves": curves_summary,
        "fits": {"overall": _agg_fits(fits_all), "content": _agg_fits(fits_by_pos["content"]), "function": _agg_fits(fits_by_pos["function"])},
        "per_target_fits": fits_all,
        "elapsed_seconds": float(time.monotonic() - t0),
    }


# ---------------------------------------------------------------------------
# Part 2: Numerical Noise Floor (20 targets at j = +1, fp16 vs strict fp32)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_j_marg_in_precision(rec, bert_mlm, head_s, cands_i, slots_k, j_wp, j_fillers_by_k, mask_id, bsz, use_fp16):
    """Evaluate p(Y_k | X_0 = x', j marginalised) for all (x', k) in either fp16 or strict fp32 -> [n_sk, Ci, M] float64."""
    device = cands_i.device
    base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
    L = len(base)
    fwp = rec["target_wp"]
    wps = rec["word_pieces"]
    Ci = len(cands_i)
    M = head_s["E_S_f32"].shape[0]
    E_use = head_s["E_S_f16"] if use_fp16 else head_s["E_S_f32"]
    b_use = head_s["b_S_f16"] if use_fp16 else head_s["b_S_f32"]

    rows_list, pt_list, meta_k = [], [], []
    cur = 0
    for ki, k in enumerate(slots_k):
        k_wp = wps[k][0]
        fj_t, wj_t = j_fillers_by_k[ki]
        Fj = len(fj_t)
        blk = base[None].expand(Ci * Fj, L).clone()
        blk[:, k_wp] = mask_id
        blk[:, fwp] = cands_i.repeat_interleave(Fj)
        blk[:, j_wp] = fj_t.repeat(Ci)
        rows_list.append(blk)
        pt_list.extend([k_wp] * (Ci * Fj))
        meta_k.append((ki, cur, Ci, Fj, wj_t))
        cur += Ci * Fj

    all_rows = torch.cat(rows_list, dim=0)
    pos_b = torch.arange(cur, dtype=torch.long, device=device)
    pos_t = torch.tensor(pt_list, dtype=torch.long, device=device)
    p_all = torch.empty(cur, M, dtype=torch.float64, device=device)

    for st in range(0, cur, bsz):
        en = min(cur, st + bsz)
        attn = torch.ones(en - st, L, dtype=torch.bool, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            hidden = bert_mlm.bert(input_ids=all_rows[st:en], attention_mask=attn, return_dict=False)[0]
            h_sel = hidden[pos_b[st:en] - st, pos_t[st:en]]
            t_sel = bert_mlm.cls.predictions.transform(h_sel)
            ls = torch.nn.functional.linear(t_sel, E_use, b_use)
        p_all[st:en] = ls.double().softmax(-1)

    out = torch.empty(len(slots_k), Ci, M, dtype=torch.float64, device=device)
    for ki, r0, ci_n, fj_n, wj_t in meta_k:
        pk_blk = p_all[r0:r0 + ci_n * fj_n].view(ci_n, fj_n, M)
        out[ki] = (wj_t[None, :, None] * pk_blk).sum(dim=1)
    return out


@torch.no_grad()
def run_part2_numerical_floor(targets_400, support_ids, tokenizer, cand_mask, cfg):
    """For 20 targets at j = +1, compare fp16 vs strict fp32 predictions of the SAME candidate -> per-slot JS noise floor."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    dc = cfg.decay
    K = int(dc.k_candidates)
    min_q = float(dc.min_q)
    k_j = int(dc.k_j_fillers)
    bsz = int(cfg.runtime.batch_size)
    mask_id = tokenizer.mask_token_id
    K_max = int(dc.max_abs_k)

    # Pick first 20 targets that have an eligible slot at j = +1
    picked = []
    for rec in targets_400:
        twi = rec["target_wi"]
        W = rec["sent_len"]
        elig = rec["elig"]
        if twi + 1 < W and elig[twi + 1]:
            picked.append(rec)
            if len(picked) >= int(dc.n_noise_targets):
                break

    # Load fp16 model first -> build exact candidate sets, j-fillers, and fp16 predictions
    bert_16 = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_16 = extract_mlm_support_head(bert_16, support_ids)

    cached_16 = []
    for rec in picked:
        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        L = len(base)
        twi, fwp = rec["target_wi"], rec["target_wp"]
        wps = rec["word_pieces"]
        elig = np.array(rec["elig"], dtype=bool)
        j = twi + 1
        j_wp = wps[j][0]
        orig_j = int(base[j_wp].item())

        cands_i, _, _, _ = get_candidates(bert_16, base, fwp, rec["orig_tid"], cand_mask, mask_id, K, min_q=min_q, mask_extra_wps=(j_wp,))
        slots_k = [k for k in range(rec["sent_len"]) if elig[k] and k != twi and k != j]
        n_sk = len(slots_k)
        prop_jk = base[None].expand(n_sk, L).clone()
        k_wps_t = torch.tensor([wps[k][0] for k in slots_k], dtype=torch.long, device=device)
        prop_jk[:, j_wp] = mask_id
        prop_jk[torch.arange(n_sk, device=device), k_wps_t] = mask_id
        lj_k = bert_full_vocab_logits(
            bert_16, prop_jk, torch.ones(n_sk, L, dtype=torch.bool, device=device),
            torch.arange(n_sk, device=device), torch.full((n_sk,), j_wp, dtype=torch.long, device=device),
        )
        qj_k = lj_k.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)

        j_fillers = []
        for ki in range(n_sk):
            fj = qj_k[ki].topk(k_j).indices.tolist()
            if orig_j not in fj:
                fj.append(orig_j)
            fj_t = torch.tensor(fj, dtype=torch.long, device=device)
            wj_t = qj_k[ki, fj_t] / qj_k[ki, fj_t].sum().clamp_min(1e-30)
            j_fillers.append((fj_t.cpu(), wj_t.cpu()))

        p16 = _eval_j_marg_in_precision(
            rec, bert_16, head_16, cands_i, slots_k, j_wp,
            [(a.to(device), b.to(device)) for a, b in j_fillers], mask_id, bsz, use_fp16=True,
        ).cpu()
        cached_16.append((rec, cands_i.cpu(), slots_k, j_wp, j_fillers, p16))

    del bert_16, head_16
    torch.cuda.empty_cache()

    # Load strict fp32 model (TF32 disabled!) and evaluate exact same inputs
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bert_32 = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    head_32 = extract_mlm_support_head(bert_32, support_ids)

    js_by_ak = defaultdict(list)
    all_noise_js = []
    for rec, cands_cpu, slots_k, j_wp, j_fillers, p16_cpu in cached_16:
        p32 = _eval_j_marg_in_precision(
            rec, bert_32, head_32, cands_cpu.to(device), slots_k, j_wp,
            [(a.to(device), b.to(device)) for a, b in j_fillers], mask_id, min(bsz, 256), use_fp16=False,
        )
        p16 = p16_cpu.to(device=device, dtype=torch.float64)
        # Same-candidate JS(p16, p32) [n_sk, Ci]
        a = p16.clamp_min(1e-30); b = p32.clamp_min(1e-30)
        m = 0.5 * (a + b)
        lm = m.clamp_min(1e-30).log()
        js_same = 0.5 * ((a * (a.log() - lm)).sum(-1) + (b * (b.log() - lm)).sum(-1)).clamp_min(0.0).cpu().numpy()
        twi = rec["target_wi"]
        for ki, k in enumerate(slots_k):
            ak = abs(k - twi)
            vals = js_same[ki].tolist()
            all_noise_js.extend(vals)
            if 1 <= ak <= K_max:
                js_by_ak[ak].extend(vals)

    del bert_32, head_32
    torch.cuda.empty_cache()

    arr_all = np.asarray(all_noise_js, dtype=np.float64)
    by_ak = {}
    for ak in range(1, K_max + 1):
        v = np.asarray(js_by_ak[ak], dtype=np.float64)
        if len(v):
            by_ak[str(ak)] = {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90))}
    return {
        "n_targets": len(picked), "n_evals": int(len(arr_all)),
        "overall": {
            "median": float(np.median(arr_all)), "mean": float(arr_all.mean()),
            "p25": float(np.percentile(arr_all, 25)), "p75": float(np.percentile(arr_all, 75)), "p90": float(np.percentile(arr_all, 90)),
        },
        "by_abs_k": by_ak,
        "elapsed_seconds": float(time.monotonic() - t0),
    }


# ---------------------------------------------------------------------------
# Part 3: SWORDS Decay by Substitute Type (978 items)
# ---------------------------------------------------------------------------

def run_part3_swords(swords_packs, cfg):
    t0 = time.monotonic()
    dc = cfg.decay
    K_max = int(dc.max_abs_k)
    thr = float(dc.accept_threshold)
    n_boot = int(dc.n_bootstrap)
    cats = ("acceptable", "unacceptable", "synonym", "antonym", "other")

    norm_curves = {c: [] for c in cats}   # per-item mean normalized curve [K_max]
    raw_curves = {c: [] for c in cats}    # per-item mean raw curve [K_max]
    d1_mag = {c: [] for c in cats}        # per-item mean raw D_ws(1)
    slope_by_cat = {c: [] for c in cats}
    ratio_by_cat = {c: [] for c in cats}
    ratio_med_by_cat = {c: [] for c in cats}
    n_tiny_d1 = 0

    # Within-item AUCs using (i) b_ws and (ii) -R_ws
    auc_buckets = {
        "acc_vs_unacc": {"b": [], "neg_R": []},
        "acc_vs_zero_strict": {"b": [], "neg_R": []},
        "syn_vs_other": {"b": [], "neg_R": []},
        "ant_vs_other": {"b": [], "neg_R": []},
    }

    for p in swords_packs:
        js = p["js_w_to_s"].astype(np.float64)  # [R, C-1]
        abs_d = p["abs_d"]                      # [R]
        n_c = js.shape[1]
        if n_c == 0:
            continue

        # Side-average D_ws(|k|) for |k| = 1..K_max -> [K_max, C-1]
        D_mat = np.full((K_max, n_c), np.nan, dtype=np.float64)
        for ak in range(1, K_max + 1):
            m = abs_d == ak
            if m.any():
                D_mat[ak - 1] = js[m].mean(axis=0)

        # Vectorized OLS power-law slope b_ws over available |k| in 1..min(20, c_max)
        avail_k = np.where(np.isfinite(D_mat[:, 0]))[0]
        if len(avail_k) >= 3:
            ks_v = (avail_k + 1).astype(np.float64)
            lx = np.log(ks_v)
            lxc = lx - lx.mean()
            denom_x = float((lxc ** 2).sum())
            Y = np.log(np.maximum(1e-30, D_mat[avail_k]))  # [n_k, C-1]
            Yc = Y - Y.mean(axis=0, keepdims=True)
            b_ws = -(lxc[:, None] * Yc).sum(axis=0) / max(1e-18, denom_x)  # [C-1]
        else:
            b_ws = np.full(n_c, np.nan, dtype=np.float64)

        # Far/near ratio R_ws = mean(|k| >= 4) / mean(|k| <= 3)
        m_far = abs_d >= 4
        m_near = abs_d <= 3
        if m_far.any() and m_near.any():
            d_far = js[m_far].mean(axis=0)
            d_near = js[m_near].mean(axis=0)
            R_ws = d_far / np.maximum(1e-30, d_near)
        else:
            R_ws = np.full(n_c, np.nan, dtype=np.float64)

        # Item normalisation factor: mean over ALL candidates at |k| = 1
        d1_all = D_mat[0]
        norm_ref = float(np.nanmean(d1_all)) if np.isfinite(d1_all).any() else float("nan")
        if np.isfinite(norm_ref) and norm_ref < 1e-4:
            n_tiny_d1 += 1
        D_norm = D_mat / norm_ref if (np.isfinite(norm_ref) and norm_ref > 1e-30) else np.full_like(D_mat, np.nan)

        sc = p["sub_scores"]
        is_sub = sc >= 0.0
        m_acc = is_sub & (sc > thr)
        m_una = is_sub & (sc <= thr)
        m_zero = is_sub & (sc == 0.0)
        rels = np.array(p["rels"])
        m_syn = rels == "synonym"
        m_ant = rels == "antonym"
        m_oth = rels == "other"

        for cname, mask in (("acceptable", m_acc), ("unacceptable", m_una), ("synonym", m_syn), ("antonym", m_ant), ("other", m_oth)):
            if mask.any():
                sub_norm = D_norm[:, mask]
                sub_raw = D_mat[:, mask]
                with np.errstate(all="ignore"):
                    norm_curves[cname].append(np.nanmean(sub_norm, axis=1))
                    raw_curves[cname].append(np.nanmean(sub_raw, axis=1))
                if np.isfinite(d1_all[mask]).any():
                    d1_mag[cname].append(float(np.nanmean(d1_all[mask])))
                if np.isfinite(b_ws[mask]).any():
                    slope_by_cat[cname].append(float(np.nanmean(b_ws[mask])))
                if np.isfinite(R_ws[mask]).any():
                    ratio_by_cat[cname].append(float(np.nanmean(R_ws[mask])))
                    ratio_med_by_cat[cname].append(float(np.nanmedian(R_ws[mask])))

        def _add_auc(bkey, pos_m, neg_m):
            ok = (pos_m | neg_m) & np.isfinite(b_ws) & np.isfinite(R_ws)
            pm, nm = pos_m & ok, neg_m & ok
            if pm.any() and nm.any():
                y = np.concatenate([np.ones(int(pm.sum())), np.zeros(int(nm.sum()))])
                sb = np.concatenate([b_ws[pm], b_ws[nm]])
                sr = np.concatenate([-R_ws[pm], -R_ws[nm]])
                auc_buckets[bkey]["b"].append(float(roc_auc_score(y, sb)))
                auc_buckets[bkey]["neg_R"].append(float(roc_auc_score(y, sr)))

        _add_auc("acc_vs_unacc", m_acc, m_una)
        _add_auc("acc_vs_zero_strict", m_acc, m_zero)
        _add_auc("syn_vs_other", m_syn, m_oth)
        _add_auc("ant_vs_other", m_ant, m_oth)

    curves_out = {}
    for ci, c in enumerate(cats):
        mat = np.stack(norm_curves[c], axis=0)  # [N_c, K_max]
        rmat = np.stack(raw_curves[c], axis=0)  # [N_c, K_max]
        curves_out[c] = {
            "n_items": int(len(mat)),
            "D1_raw_mean": bootstrap_ci(d1_mag[c], n_boot, stat="mean", seed=10 + ci),
            "D1_raw_median": bootstrap_ci(d1_mag[c], n_boot, stat="median", seed=20 + ci),
            "slope_b": bootstrap_ci(slope_by_cat[c], n_boot, stat="mean", seed=30 + ci),
            "far_near_R": bootstrap_ci(ratio_by_cat[c], n_boot, stat="mean", seed=40 + ci),
            "far_near_R_median": bootstrap_ci(ratio_med_by_cat[c], n_boot, stat="median", seed=45 + ci),
            "norm_curve_by_k": {str(ak): bootstrap_ci(mat[:, ak - 1], n_boot, stat="mean", seed=100 + ci * 30 + ak) for ak in range(1, K_max + 1)},
            "norm_curve_median_by_k": {str(ak): bootstrap_ci(mat[:, ak - 1], n_boot, stat="median", seed=250 + ci * 30 + ak) for ak in range(1, K_max + 1)},
            "raw_curve_mean_by_k": {str(ak): bootstrap_ci(rmat[:, ak - 1], n_boot, stat="mean", seed=400 + ci * 30 + ak) for ak in range(1, K_max + 1)},
        }

    aucs_out = {}
    for bi, (bk, bd) in enumerate(auc_buckets.items()):
        aucs_out[bk] = {
            "auc_b_ws": bootstrap_ci(bd["b"], n_boot, stat="mean", seed=500 + bi * 2),
            "auc_neg_R_ws": bootstrap_ci(bd["neg_R"], n_boot, stat="mean", seed=501 + bi * 2),
        }

    return {"by_category": curves_out, "within_item_aucs": aucs_out, "n_tiny_d1_items": int(n_tiny_d1), "elapsed_seconds": float(time.monotonic() - t0)}


# ---------------------------------------------------------------------------
# Figures & Numerical Report
# ---------------------------------------------------------------------------

def make_figures_and_report(p1, p2, p3, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ks = list(range(1, int(meta["max_abs_k"]) + 1))
    noise_med = p2["overall"]["median"]

    # Fig 1: D_target and D_pair against |k| (log-y), with slices + numerical floor line
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    ov = p1["curves"]["overall"]
    for key, col, lbl in (("D_target", "#1f77b4", "D_target (mean)"), ("D_pair", "#ff7f0e", "D_pair (mean)")):
        ys = [ov[key][str(k)]["mean"]["point"] for k in ks]
        ym = [ov[key][str(k)]["median"]["point"] for k in ks]
        axes[0].plot(ks, ys, "o-", color=col, ms=3.5, label=lbl)
        axes[0].plot(ks, ym, "s--", color=col, alpha=0.65, ms=3, label=lbl.replace("mean", "med"))
    axes[0].axhline(noise_med, color="#222", ls=":", lw=1.3, label=f"fp16/fp32 floor ({noise_med:.1e})")
    axes[0].set_yscale("log"); axes[0].set_title("Part 1: D_target & D_pair vs |k|")
    axes[0].set_xlabel("|k|"); axes[0].set_ylabel("JS (nats)"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7)

    for sn, col, lbl in (("content", "#1f77b4", "Content"), ("function", "#d62728", "Function"), ("edge_robust", "#2ca02c", "Edge-robust")):
        ys = [p1["curves"][sn]["D_target"][str(k)]["median"]["point"] for k in ks]
        lo = [p1["curves"][sn]["D_target"][str(k)]["median"]["ci_low"] for k in ks]
        hi = [p1["curves"][sn]["D_target"][str(k)]["median"]["ci_high"] for k in ks]
        axes[1].plot(ks, ys, "o-", color=col, ms=3.5, label=lbl)
        axes[1].fill_between(ks, lo, hi, color=col, alpha=0.14)
    axes[1].axhline(noise_med, color="#222", ls=":", lw=1.2)
    axes[1].set_yscale("log"); axes[1].set_title("D_target Median: Content / Function / Edge-Robust")
    axes[1].set_xlabel("|k|"); axes[1].set_ylabel("Median JS (nats)"); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)

    for sn, col, lbl in (("left", "#1f77b4", "Left (k < 0)"), ("right", "#ff7f0e", "Right (k > 0)")):
        ys = [p1["curves"][sn]["D_target"][str(k)]["median"]["point"] for k in ks]
        lo = [p1["curves"][sn]["D_target"][str(k)]["median"]["ci_low"] for k in ks]
        hi = [p1["curves"][sn]["D_target"][str(k)]["median"]["ci_high"] for k in ks]
        axes[2].plot(ks, ys, "o-", color=col, ms=3.5, label=lbl)
        axes[2].fill_between(ks, lo, hi, color=col, alpha=0.14)
    axes[2].axhline(noise_med, color="#222", ls=":", lw=1.2)
    axes[2].set_yscale("log"); axes[2].set_title("D_target Median: Left vs Right")
    axes[2].set_xlabel("|k|"); axes[2].set_ylabel("Median JS (nats)"); axes[2].grid(alpha=0.25); axes[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_semcor_js_decay.png", dpi=150); plt.close(fig)

    # Fig 2: Normalised decay curves (D(|k|) / D(1))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for sn, col, lbl in (("overall", "#222", "Overall"), ("content", "#1f77b4", "Content"), ("function", "#d62728", "Function"), ("edge_robust", "#2ca02c", "Edge-robust")):
        ys = [p1["curves"][sn]["D_target_norm"][str(k)]["median"]["point"] for k in ks]
        axes[0].plot(ks, ys, "o-", color=col, ms=3.5, label=lbl)
    axes[0].set_yscale("log"); axes[0].set_title("Normalised D_target(|k|) / D_target(1) (Median)")
    axes[0].set_xlabel("|k|"); axes[0].set_ylabel("Ratio to |k|=1"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

    for sn, col, lbl in (("overall", "#222", "Overall"), ("left", "#1f77b4", "Left"), ("right", "#ff7f0e", "Right")):
        ys = [p1["curves"][sn]["D_pair_norm"][str(k)]["median"]["point"] for k in ks]
        axes[1].plot(ks, ys, "o-", color=col, ms=3.5, label=lbl)
    axes[1].set_yscale("log"); axes[1].set_title("Normalised D_pair(|k|) / D_pair(1) (Median)")
    axes[1].set_xlabel("|k|"); axes[1].set_ylabel("Ratio to |k|=1"); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_normalised_decay.png", dpi=150); plt.close(fig)

    # Fig 3: SWORDS curves by substitute type (top: item-normalised median; bottom: raw mean D_ws)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    panels = (
        (("acceptable", "#2ca02c", "Acceptable (>0.5)"), ("unacceptable", "#d62728", "Unacceptable (<=0.5)")),
        (("synonym", "#1f77b4", "WordNet synonym"), ("antonym", "#d62728", "WordNet antonym"), ("other", "#7f7f7f", "Other")),
    )
    titles_col = ("Acceptable vs Unacceptable", "Synonym vs Antonym vs Other")
    for col_i, grp in enumerate(panels):
        for cname, col, lbl in grp:
            nc = p3["by_category"][cname]["norm_curve_median_by_k"]
            ys = [nc[str(k)]["point"] for k in ks]
            lo = [nc[str(k)]["ci_low"] for k in ks]
            hi = [nc[str(k)]["ci_high"] for k in ks]
            axes[0, col_i].plot(ks, ys, "o-", color=col, ms=3.5, label=lbl)
            axes[0, col_i].fill_between(ks, lo, hi, color=col, alpha=0.14)
        axes[0, col_i].set_yscale("log")
        axes[0, col_i].set_title(f"SWORDS Item-Normalised Median: {titles_col[col_i]}")
        axes[0, col_i].set_xlabel("|k|"); axes[0, col_i].set_ylabel("Median D_ws(|k|) / item mean D(1)")
        axes[0, col_i].grid(alpha=0.25); axes[0, col_i].legend(fontsize=8)

        for cname, col, lbl in grp:
            rc = p3["by_category"][cname]["raw_curve_mean_by_k"]
            ys = [rc[str(k)]["point"] for k in ks]
            lo = [rc[str(k)]["ci_low"] for k in ks]
            hi = [rc[str(k)]["ci_high"] for k in ks]
            axes[1, col_i].plot(ks, ys, "o-", color=col, ms=3.5, label=lbl)
            axes[1, col_i].fill_between(ks, lo, hi, color=col, alpha=0.14)
        axes[1, col_i].set_yscale("log")
        axes[1, col_i].set_title(f"SWORDS Raw Mean JS: {titles_col[col_i]}")
        axes[1, col_i].set_xlabel("|k|"); axes[1, col_i].set_ylabel("Mean D_ws(|k|) (nats)")
        axes[1, col_i].grid(alpha=0.25); axes[1, col_i].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_swords_decay_by_type.png", dpi=150); plt.close(fig)

    # Numerical ratios to fp16/fp32 floor
    f_ov = p1["fits"]["overall"]
    F_med = f_ov["power_plus_floor"]["F"]["median"]
    F_p75 = f_ov["power_plus_floor"]["F"]["p75"]
    F_p90 = f_ov["power_plus_floor"]["F"]["p90"]
    d_k15_med = ov["D_target"]["15"]["median"]["point"]
    d_k20_med = ov["D_target"]["20"]["median"]["point"]
    d_k20_mean = ov["D_target"]["20"]["mean"]["point"]

    a_au = p3["within_item_aucs"]["acc_vs_unacc"]
    a_az = p3["within_item_aucs"]["acc_vs_zero_strict"]
    a_so = p3["within_item_aucs"]["syn_vs_other"]
    a_ao = p3["within_item_aucs"]["ant_vs_other"]

    lines = [
        "# Experiment: `js_decay`",
        "",
        "## Setup",
        f"- **Data:** re-analysis of stored per-slot JS from `range_spectrum` (`400` SemCor targets, `978` SWORDS items; `bert-base-cased`, support `|S|=6000` from `{meta['source_run']}`, single-WP slots excluding punctuation & last-before-`[SEP]`, no thresholds/classes). Total runtime: {meta['total_seconds'] / 60:.1f} min.",
        "",
        "## Verdict (Numerical Only)",
        f"- **Decay model fits (`N = {f_ov['n_fitted']}` targets, log-`D_target` space, `|k| = 1..min(20, c_max)`):** "
        f"power law median `R² = {f_ov['power_law']['r2']['median']:.4f}`, median slope `b = {f_ov['power_law']['b']['median']:.3f}` (IQR `{f_ov['power_law']['b']['p25']:.3f}–{f_ov['power_law']['b']['p75']:.3f}`); "
        f"exponential median `R² = {f_ov['exponential']['r2']['median']:.4f}`, median length scale `L = {f_ov['exponential']['L']['median']:.2f}` (IQR `{f_ov['exponential']['L']['p25']:.2f}–{f_ov['exponential']['L']['p75']:.2f}`); "
        f"power law + floor median `R² = {f_ov['power_plus_floor']['r2']['median']:.4f}`, `F` median `{F_med:.3e}` (p75 `{F_p75:.3e}`, p90 `{F_p90:.3e}`). "
        f"Floor model beats pure power law by BIC on **{f_ov['frac_floor_beats_pow_bic']['point']*100:.1f}%** of targets [{f_ov['frac_floor_beats_pow_bic']['ci_low']*100:.1f}%, {f_ov['frac_floor_beats_pow_bic']['ci_high']*100:.1f}%]; BIC winners: { {k: round(v, 3) for k, v in f_ov['best_bic_model_fracs'].items()} }.",
        f"- **Numerical noise floor (`fp16` vs strict `fp32`, 20 targets at `j=+1`, `{p2['n_evals']}` evals):** median `JS_noise = {noise_med:.3e}` (mean `{p2['overall']['mean']:.3e}`, p90 `{p2['overall']['p90']:.3e}`). "
        f"In units of median `JS_noise`: fitted floor `F` median = `{F_med / max(1e-30, noise_med):.1f}×` (p75 = `{F_p75 / max(1e-30, noise_med):.1f}×`, p90 = `{F_p90 / max(1e-30, noise_med):.1f}×`); "
        f"observed `D_target(|k|=15)` median = `{d_k15_med:.3e}` (**`{d_k15_med / max(1e-30, noise_med):.1f}×`** floor), `D_target(|k|=20)` median = `{d_k20_med:.3e}` (**`{d_k20_med / max(1e-30, noise_med):.1f}×`** floor; mean `{d_k20_mean:.3e}` = `{d_k20_mean / max(1e-30, noise_med):.1f}×` floor).",
        f"- **SWORDS substitute decay AUCs (within-item, 2,000 item-bootstrap 95% CIs):** "
        f"acceptable vs unacceptable: `AUC(b_ws) = {a_au['auc_b_ws']['point']:.4f}` [{a_au['auc_b_ws']['ci_low']:.4f}, {a_au['auc_b_ws']['ci_high']:.4f}], "
        f"`AUC(-R_ws) = {a_au['auc_neg_R_ws']['point']:.4f}` [{a_au['auc_neg_R_ws']['ci_low']:.4f}, {a_au['auc_neg_R_ws']['ci_high']:.4f}] "
        f"(strict `>0.5 vs 0`: `b_ws = {a_az['auc_b_ws']['point']:.4f}`, `-R_ws = {a_az['auc_neg_R_ws']['point']:.4f}`); "
        f"synonym vs other: `b_ws = {a_so['auc_b_ws']['point']:.4f}`, `-R_ws = {a_so['auc_neg_R_ws']['point']:.4f}`; "
        f"antonym vs other: `b_ws = {a_ao['auc_b_ws']['point']:.4f}`, `-R_ws = {a_ao['auc_neg_R_ws']['point']:.4f}`.",
        "",
        "## Part 1 — SemCor Decay Curves & Parametric Fits",
        "![SemCor JS decay](figures/fig1_semcor_js_decay.png)",
        "",
        "![Normalised decay](figures/fig2_normalised_decay.png)",
        "",
        "### 1a. `D_target` and `D_pair` vs `|k|` (Overall & Edge-Robust, 2,000-Resample Target Bootstrap 95% CI)",
        "",
        "| `|k|` | `D_target` median [95% CI] | `D_target` mean | `D_pair` median | Norm `D_target(|k|)/D(1)` med | Edge-robust `D_target` med | `D_target` med / `JS_noise` |",
        "|---|---|---|---|---|---|---|",
    ]
    er = p1["curves"]["edge_robust"]
    for k in ks:
        sk = str(k)
        dtm = ov["D_target"][sk]["median"]; dtmn = ov["D_target"][sk]["mean"]
        dpm = ov["D_pair"][sk]["median"]; dtn = ov["D_target_norm"][sk]["median"]
        erm = er["D_target"][sk]["median"]
        lines.append(
            f"| {k} | {dtm['point']:.3e} [{dtm['ci_low']:.3e}, {dtm['ci_high']:.3e}] | {dtmn['point']:.3e} | {dpm['point']:.3e} "
            f"| {dtn['point']:.4f} | {erm['point']:.3e} | {dtm['point'] / max(1e-30, noise_med):.1f}× |"
        )

    lines += [
        "",
        "### 1b. Per-Target Parametric Fits (Content vs Function vs Overall)",
        "",
        "| Slice | `N` | Power-law `b` med (IQR) / `R²` | Exp `L` med (IQR) / `R²` | Power+Floor `F` med (p75) / `R²` | Floor beats power (BIC) |",
        "|---|---|---|---|---|---|",
    ]
    for sn in ("overall", "content", "function"):
        f = p1["fits"][sn]
        fb = f["frac_floor_beats_pow_bic"]
        lines.append(
            f"| `{sn}` | {f['n_fitted']} | {f['power_law']['b']['median']:.3f} ({f['power_law']['b']['p25']:.2f}–{f['power_law']['b']['p75']:.2f}) / {f['power_law']['r2']['median']:.3f} "
            f"| {f['exponential']['L']['median']:.2f} ({f['exponential']['L']['p25']:.2f}–{f['exponential']['L']['p75']:.2f}) / {f['exponential']['r2']['median']:.3f} "
            f"| {f['power_plus_floor']['F']['median']:.2e} ({f['power_plus_floor']['F']['p75']:.2e}) / {f['power_plus_floor']['r2']['median']:.3f} "
            f"| {fb['point']*100:.1f}% [{fb['ci_low']*100:.1f}%, {fb['ci_high']*100:.1f}%] |"
        )

    lines += [
        "",
        "## Part 2 — Numerical Noise Floor (`fp16` vs `fp32` at `j = +1`, `N = 20` Targets)",
        f"- Overall (`{p2['n_evals']}` candidate-slot pairs): median=`{p2['overall']['median']:.3e}`, IQR=`{p2['overall']['p25']:.3e}–{p2['overall']['p75']:.3e}`, mean=`{p2['overall']['mean']:.3e}`, p90=`{p2['overall']['p90']:.3e}`.",
        "- By distance `|k|` (median `JS_noise`): " + ", ".join(
            f"`|k|={k}`: `{p2['by_abs_k'][str(k)]['median']:.2e}`" for k in (1, 2, 4, 6, 10, 15, 20) if str(k) in p2["by_abs_k"]
        ) + ".",
        "",
        "## Part 3 — SWORDS Decay by Substitute Type (`N = 978` Items)",
        "![SWORDS decay by type](figures/fig3_swords_decay_by_type.png)",
        "",
        "### 3a. Magnitude `D_ws(1)`, Slope `b_ws`, Far/Near Ratio `R_ws`, and Curve Values",
        f"*(Note: `{p3.get('n_tiny_d1_items', 0)}` items have item-mean `D(1) < 1e-4`, causing extreme ratio outliers in arithmetic means; median item-normalised curves and raw means are shown below, with raw arithmetic means retained in `results.json`.)*",
        "",
        "| Category | `N_items` | Raw `D_ws(1)` mean [95% CI] | Slope `b_ws` mean [95% CI] | Far/Near `R_ws` med [95% CI] | Norm med `|k|=1 / 2 / 4 / 8 / 15` | Raw mean `|k|=1 / 2 / 4 / 8 / 15` |",
        "|---|---|---|---|---|---|---|",
    ]
    for cat in ("acceptable", "unacceptable", "synonym", "antonym", "other"):
        d = p3["by_category"][cat]
        d1 = d["D1_raw_mean"]; sb = d["slope_b"]; rrm = d["far_near_R_median"]
        ncm = d["norm_curve_median_by_k"]; rcm = d["raw_curve_mean_by_k"]
        lines.append(
            f"| `{cat}` | {d['n_items']} | {d1['point']:.4f} [{d1['ci_low']:.4f}, {d1['ci_high']:.4f}] "
            f"| {sb['point']:.3f} [{sb['ci_low']:.3f}, {sb['ci_high']:.3f}] "
            f"| {rrm['point']:.4f} [{rrm['ci_low']:.4f}, {rrm['ci_high']:.4f}] "
            f"| {ncm['1']['point']:.3f} / {ncm['2']['point']:.3f} / {ncm['4']['point']:.4f} / {ncm['8']['point']:.4f} / {ncm['15']['point']:.4f} "
            f"| {rcm['1']['point']:.4f} / {rcm['2']['point']:.4f} / {rcm['4']['point']:.4f} / {rcm['8']['point']:.4f} / {rcm['15']['point']:.4f} |"
        )

    lines += [
        "",
        "### 3b. Within-Item AUCs Using Decay Shape (`b_ws` and `-R_ws`)",
        "",
        "| Comparison | `N_items` | Within-item `AUC(b_ws)` [95% CI] | Within-item `AUC(-R_ws)` [95% CI] |",
        "|---|---|---|---|",
    ]
    for bk, blbl in (
        ("acc_vs_unacc", "Acceptable (`>0.5`) vs Unacceptable (`<=0.5`)"),
        ("acc_vs_zero_strict", "Acceptable (`>0.5`) vs Strict `0`"),
        ("syn_vs_other", "WordNet Synonym vs Other"),
        ("ant_vs_other", "WordNet Antonym vs Other"),
    ):
        a = p3["within_item_aucs"][bk]
        ab, ar = a["auc_b_ws"], a["auc_neg_R_ws"]
        lines.append(
            f"| {blbl} | {ab['n']} | **{ab['point']:.4f}** [{ab['ci_low']:.4f}, {ab['ci_high']:.4f}] "
            f"| **{ar['point']:.4f}** [{ar['ci_low']:.4f}, {ar['ci_high']:.4f}] |"
        )

    lines += [
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/js_decay_fits_and_noise.pt`",
        "- Summary JSON: `experiments/js_decay/results.json`",
        "- Figures: `experiments/js_decay/figures/fig1_semcor_js_decay.png`, `fig2_normalised_decay.png`, `fig3_swords_decay_by_type.png`",
    ]
    (report_dir / "report.md").write_text("\n".join(lines) + "\n")


def main(cfg):
    t0 = time.monotonic()
    configure(cfg, strict_fp32=False)
    OmegaConf.resolve(cfg)

    source_run = absolute(cfg.paths.source_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    # Load saved caches
    s1_packs = torch.load(cfg.paths.semcor_js_path, map_location="cpu", weights_only=False)["packs"]
    s2_packs = torch.load(cfg.paths.swords_js_path, map_location="cpu", weights_only=False)["packs"]
    e1_targets = torch.load(cfg.paths.exp1_targets_path, map_location="cpu", weights_only=False)["targets"]
    target_wi_map = {t["target_id"]: t["target_wi"] for t in e1_targets}
    print(f"[INIT] Loaded {len(s1_packs)} SemCor packs and {len(s2_packs)} SWORDS packs.", flush=True)

    # Part 1: SemCor decay curves & parametric fits
    p1 = run_part1_semcor(s1_packs, target_wi_map, cfg)
    print(
        f"[PART1 DONE] pow b={p1['fits']['overall']['power_law']['b']['median']:.3f} (R2={p1['fits']['overall']['power_law']['r2']['median']:.3f}), "
        f"exp L={p1['fits']['overall']['exponential']['L']['median']:.2f} (R2={p1['fits']['overall']['exponential']['r2']['median']:.3f}), "
        f"floor beats BIC={p1['fits']['overall']['frac_floor_beats_pow_bic']['point']*100:.1f}% ({p1['elapsed_seconds']:.1f}s)",
        flush=True,
    )

    # Part 2: fp16 vs strict fp32 numerical floor on 20 targets at j=+1
    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)

    p2 = run_part2_numerical_floor(e1_targets, support_ids, tokenizer, cand_mask, cfg)
    print(f"[PART2 DONE] fp16/fp32 floor median={p2['overall']['median']:.3e} (p90={p2['overall']['p90']:.3e}, {p2['elapsed_seconds']:.1f}s)", flush=True)

    # Part 3: SWORDS decay by substitute type
    p3 = run_part3_swords(s2_packs, cfg)
    print(
        f"[PART3 DONE] SWORDS acc vs unacc AUC(b)={p3['within_item_aucs']['acc_vs_unacc']['auc_b_ws']['point']:.4f}, "
        f"AUC(-R)={p3['within_item_aucs']['acc_vs_unacc']['auc_neg_R_ws']['point']:.4f} ({p3['elapsed_seconds']:.1f}s)",
        flush=True,
    )

    total_sec = float(time.monotonic() - t0)
    meta = {
        "source_run": str(source_run), "forge_dir": str(tracking.path),
        "max_abs_k": int(cfg.decay.max_abs_k), "total_seconds": total_sec,
    }
    atomic_torch_save({"per_target_fits": p1["per_target_fits"], "part2_noise": p2}, tracking.path / "js_decay_fits_and_noise.pt")
    res_json = {
        "meta": meta,
        "part1_semcor": {"curves": p1["curves"], "fits": p1["fits"], "elapsed_seconds": p1["elapsed_seconds"]},
        "part2_noise_floor": p2,
        "part3_swords": p3,
    }
    atomic_json_save(res_json, report_dir / "results.json")
    make_figures_and_report(p1, p2, p3, meta, report_dir)
    print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {total_sec / 60:.1f}m.", flush=True)

    tracking.finish({
        "total_sec": total_sec,
        "pow_b_med": p1["fits"]["overall"]["power_law"]["b"]["median"],
        "pow_r2_med": p1["fits"]["overall"]["power_law"]["r2"]["median"],
        "exp_r2_med": p1["fits"]["overall"]["exponential"]["r2"]["median"],
        "noise_floor_med": p2["overall"]["median"],
        "swords_auc_b": p3["within_item_aucs"]["acc_vs_unacc"]["auc_b_ws"]["point"],
        "swords_auc_negR": p3["within_item_aucs"]["acc_vs_unacc"]["auc_neg_R_ws"]["point"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.js_decay",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
