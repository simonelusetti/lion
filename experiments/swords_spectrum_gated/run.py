"""Experiment swords_spectrum_gated: Strength-gated and strength-weighted range spectra on SWORDS."""
from collections import defaultdict
import json
from pathlib import Path
import time
import warnings

from forge import run, start_run
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import (
    bootstrap_ci,
    eval_masked_slots_for_candidates,
)
from library.io import absolute
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
)
from library.runtime import configure
from library.swords_utils import (
    SWORDS_POS_ORDER,
    build_alpha_word_mask,
    reconstruct_items_from_prev_artefacts,
    weights_from_raw_p,
)


GATE_ORDER = (
    "none",
    "amp_0.001",
    "amp_0.0025",
    "amp_0.005",
    "amp_0.01",
    "amp_0.02",
    "coh90",
    "coh95",
    "coh99",
    "coh95_amp005",
)


# ---------------------------------------------------------------------------
# Step 0 & Step 1: Per-slot SVD, top-3 directions, amplitudes, and GPU shuffle null
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_slot_diagnostics_gpu(probs_k, w_np, n_shuffles, rng_gen):
    """For probs_k [R, C, M] float64 on GPU and weight w_np [C]:
    Returns dict with G_k [R, C, C] np, s_top3 [R, 3] np, u_top3 [R, C, 3] np,
    amp_top3 [R, 3] np, null_q [R, 3] np (p90, p95, p99 of null top singular value)."""
    device = probs_k.device
    R, C, M = probs_k.shape
    w_t = torch.tensor(w_np, dtype=torch.float64, device=device)
    sw_t = w_t.sqrt()

    L_k = probs_k.clamp_min(1e-30).log()                                    # [R, C, M]
    Lt_k = L_k - (w_t[None, :, None] * L_k).sum(dim=1, keepdim=True)        # [R, C, M]
    pbar_k = (w_t[None, :, None] * probs_k).sum(dim=1).clamp_min(0.0)       # [R, M]
    A_k = sw_t[None, :, None] * Lt_k * pbar_k.sqrt()[:, None, :]            # [R, C, M]

    G_k = torch.bmm(A_k, A_k.transpose(1, 2))                               # [R, C, C]
    G_k = 0.5 * (G_k + G_k.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(G_k)                                   # ascending
    evals = torch.flip(evals, dims=[1]).clamp_min(0.0)                      # [R, C]
    evecs = torch.flip(evecs, dims=[2])                                     # [R, C, C]

    k_top = min(3, C)
    s_top3 = torch.zeros(R, 3, dtype=torch.float64, device=device)
    u_top3 = torch.zeros(R, C, 3, dtype=torch.float64, device=device)
    amp_top3 = torch.zeros(R, 3, dtype=torch.float64, device=device)

    s_top3[:, :k_top] = evals[:, :k_top].sqrt()
    u_top3[:, :, :k_top] = evecs[:, :, :k_top]

    # Exact amplitude amp_i = max_y | mean_{top5 f_i} p_k(y|x) - mean_{bot5 f_i} p_k(y|x) |
    k5 = min(5, C)
    for di in range(k_top):
        f_i = u_top3[:, :, di] / sw_t[None, :]                              # [R, C]
        top_idx = f_i.topk(k5, dim=1, largest=True).indices                 # [R, k5]
        bot_idx = f_i.topk(k5, dim=1, largest=False).indices                # [R, k5]
        p_top = probs_k.gather(1, top_idx[:, :, None].expand(R, k5, M)).mean(dim=1)  # [R, M]
        p_bot = probs_k.gather(1, bot_idx[:, :, None].expand(R, k5, M)).mean(dim=1)  # [R, M]
        amp_top3[:, di] = (p_top - p_bot).abs().max(dim=-1).values

    # Coherence null: independently shuffle entries of A_k across candidates within each filler column y.
    # Generate ONE [S, C, M] random column-permutation table per (item, C) and apply a prime cyclic
    # column shift per slot ri so every slot gets a distinct permutation with zero per-slot argsort overhead;
    # evaluate null bmm+eigvalsh in strict float32 (max quantile diff vs float64 < 1e-7, ~5x faster on Ada).
    null_q = np.zeros((R, 3), dtype=np.float64)
    q_levels = torch.tensor([0.90, 0.95, 0.99], dtype=torch.float32, device=device)
    S = int(n_shuffles)
    A_k32 = A_k.float()
    perm_base = torch.rand(S, C, M, device=device, dtype=torch.float32, generator=rng_gen).argsort(dim=1)
    for ri in range(R):
        A_r = A_k32[ri] if ri == 0 else torch.roll(A_k32[ri], shifts=(ri * 997) % M, dims=1)
        A_shuf = A_r[None].expand(S, C, M).gather(1, perm_base)             # [S, C, M] float32
        G_shuf = torch.bmm(A_shuf, A_shuf.transpose(1, 2))                  # [S, C, C] float32
        G_shuf = 0.5 * (G_shuf + G_shuf.transpose(1, 2))
        s1_null = torch.linalg.eigvalsh(G_shuf)[:, -1].clamp_min(0.0).sqrt()  # [S]
        null_q[ri] = torch.quantile(s1_null, q_levels).double().cpu().numpy()

    return {
        "G_k": G_k.cpu().numpy(),
        "s_top3": s_top3.cpu().numpy(),
        "u_top3": u_top3.cpu().numpy(),
        "amp_top3": amp_top3.cpu().numpy(),
        "null_q": null_q,  # columns: [p90, p95, p99]
    }


def gate_pass_mask(s_top3, amp_top3, null_q, gate_name, max_dirs):
    """Return boolean mask [R, 3] of which (slot, direction) pairs pass gate_name under direction cap max_dirs."""
    R = s_top3.shape[0]
    valid = s_top3 > 1e-12
    if gate_name == "none":
        ok = valid.copy()
    elif gate_name.startswith("amp_"):
        thr = float(gate_name.split("_")[1])
        ok = valid & (amp_top3 >= thr)
    elif gate_name == "coh90":
        ok = valid & (s_top3 > null_q[:, 0:1])
    elif gate_name == "coh95":
        ok = valid & (s_top3 > null_q[:, 1:2])
    elif gate_name == "coh99":
        ok = valid & (s_top3 > null_q[:, 2:3])
    elif gate_name == "coh95_amp005":
        ok = valid & (s_top3 > null_q[:, 1:2]) & (amp_top3 >= 0.005)
    else:
        raise ValueError(f"Unknown gate: {gate_name}")
    if max_dirs < 3:
        ok[:, max_dirs:] = False
    return ok


# ---------------------------------------------------------------------------
# Step 2 & Step 3: Gated range basis U_c, S_c and (U), (W_mean), (W_sum) spectra
# ---------------------------------------------------------------------------

def build_gated_range_basis(u_top3, pass_mask, abs_d, w_np):
    """Build nested range basis U_c and S_c from c = c_max down to 1 in u-space (u = sqrt(w) f)."""
    R, C, _ = u_top3.shape
    c_max = int(abs_d.max())
    sqrt_w = np.sqrt(w_np)
    max_rank = C - 1

    by_c = defaultdict(list)
    slot_u_by_c = defaultdict(list)
    gated_slot_mask = pass_mask.any(axis=1)  # [R]

    for ri in range(R):
        dc = int(abs_d[ri])
        for di in range(3):
            if pass_mask[ri, di]:
                u = u_top3[ri, :, di]
                by_c[dc].append(u)
                slot_u_by_c[dc].append((ri, di, u))

    Q_acc = np.zeros((C, 0), dtype=np.float64)
    Q_S = {}
    dim_U = np.zeros(c_max + 1, dtype=np.int32)
    sat_c = 0

    for c in range(c_max, 0, -1):
        vecs = by_c.get(c)
        rem = max_rank - Q_acc.shape[1]
        if vecs and rem > 0:
            B = np.stack(vecs, axis=1)  # [C, m]
            B = B - np.outer(sqrt_w, sqrt_w @ B)
            if Q_acc.shape[1] > 0:
                B = B - Q_acc @ (Q_acc.T @ B)
                B = B - Q_acc @ (Q_acc.T @ B)
            Ub, sb, _ = np.linalg.svd(B, full_matrices=False)
            k_keep = min(int((sb > 1e-10).sum()), rem)
            if k_keep > 0:
                Q_c = Ub[:, :k_keep]
                Q_c = Q_c - np.outer(sqrt_w, sqrt_w @ Q_c)
                if Q_acc.shape[1] > 0:
                    Q_c = Q_c - Q_acc @ (Q_acc.T @ Q_c)
                Q_c, _ = np.linalg.qr(Q_c, mode="reduced")
                Q_S[c] = Q_c
                Q_acc = np.concatenate([Q_acc, Q_c], axis=1)
            else:
                Q_S[c] = np.zeros((C, 0), dtype=np.float64)
        else:
            Q_S[c] = np.zeros((C, 0), dtype=np.float64)
        dim_U[c] = Q_acc.shape[1]
        if sat_c == 0 and dim_U[c] >= max_rank:
            sat_c = c

    nest_viol = int(sum(1 for c in range(1, c_max) if dim_U[c] < dim_U[c + 1]))
    return {
        "c_max": c_max,
        "max_rank": max_rank,
        "dim_U": dim_U,
        "sat_c": int(sat_c),
        "saturated": bool(dim_U[1] >= max_rank),
        "has_ge4": bool(c_max >= 4 and dim_U[4] > 0),
        "has_ge6": bool(c_max >= 6 and dim_U[6] > 0),
        "Q_S": Q_S,
        "Q_acc": Q_acc,
        "gated_slot_mask": gated_slot_mask,
        "slot_u_by_c": slot_u_by_c,
        "nest_viol": nest_viol,
    }


def compute_all_three_spectra(basis, G_k, abs_d, w_np, lr_cutoffs, max_c_curve):
    """Compute (U) unweighted, (W_mean) strength-weighted mean, and (W_sum) strength-weighted sum spectra
    plus off-diagonal energy fraction between different S_c."""
    C = len(w_np)
    c_max = basis["c_max"]
    sw = np.sqrt(w_np)
    # G_diff[:, j] = e_{j+1}/sw[j+1] - e_0/sw[0] = W^{-1/2} (e_{j+1} - e_0) -> Q_c^T G_diff = F_c^T delta!
    G_diff = np.zeros((C, C - 1), dtype=np.float64)
    G_diff[0, :] = -1.0 / sw[0]
    G_diff[np.arange(1, C), np.arange(C - 1)] = 1.0 / sw[1:]

    gated_m = basis["gated_slot_mask"]
    # Precompute cumulative sum of G_k over gated slots from c = c_max down to 1
    G_sum_at_c = {}
    cnt_at_c = {}
    for ri in np.flatnonzero(gated_m):
        dc = int(abs_d[ri])
        if dc not in G_sum_at_c:
            G_sum_at_c[dc] = G_k[ri].copy()
            cnt_at_c[dc] = 1
        else:
            G_sum_at_c[dc] += G_k[ri]
            cnt_at_c[dc] += 1

    d2_U = np.zeros((c_max + 1, C - 1), dtype=np.float64)
    d2_Wm = np.zeros((c_max + 1, C - 1), dtype=np.float64)
    d2_Ws = np.zeros((c_max + 1, C - 1), dtype=np.float64)

    # Also compute off-diagonal energy across S_c using G_all (all gated slots |k| >= 1)
    G_cum = np.zeros((C, C), dtype=np.float64)
    cnt_cum = 0
    Z_by_c = {}
    for c in range(c_max, 0, -1):
        if c in G_sum_at_c:
            G_cum = G_cum + G_sum_at_c[c]
            cnt_cum += cnt_at_c[c]
        Qc = basis["Q_S"][c]
        if Qc.shape[1] == 0:
            continue
        Zc = Qc.T @ G_diff  # [d_c, C-1], entries = g_j(x) - g_j(w)
        Z_by_c[c] = Zc
        d2_U[c] = (Zc ** 2).sum(axis=0)
        if cnt_cum > 0:
            H_sum = Qc.T @ G_cum @ Qc                               # [d_c, d_c] symmetric PSD
            # z^T H z vectorized across C-1 columns
            d2_Ws[c] = np.maximum(0.0, (Zc * (H_sum @ Zc)).sum(axis=0))
            d2_Wm[c] = d2_Ws[c] / float(cnt_cum)

    # Off-diagonal energy fraction between different S_c under G_all = G_cum (all gated slots)
    if cnt_cum > 0 and basis["Q_acc"].shape[1] > 0:
        G_all_mean = G_cum / float(cnt_cum)
        Q_all = basis["Q_acc"]                                      # [C, D]
        Z_all = Q_all.T @ G_diff                                    # [D, C-1]
        E_tot = np.maximum(0.0, (Z_all * ((Q_all.T @ G_all_mean @ Q_all) @ Z_all)).sum(axis=0))
        E_diag = np.zeros(C - 1, dtype=np.float64)
        for c, Zc in Z_by_c.items():
            Qc = basis["Q_S"][c]
            H_c_all = Qc.T @ G_all_mean @ Qc
            E_diag += np.maximum(0.0, (Zc * (H_c_all @ Zc)).sum(axis=0))
        ok_e = E_tot > 1e-18
        off_diag_signed = np.where(ok_e, (E_tot - E_diag) / np.where(ok_e, E_tot, 1.0), np.nan)
        off_diag_abs = np.abs(off_diag_signed)
    else:
        off_diag_signed = np.full(C - 1, np.nan, dtype=np.float64)
        off_diag_abs = np.full(C - 1, np.nan, dtype=np.float64)

    def _pack(d2_arr):
        tot = d2_arr[1:].sum(axis=0)  # [C-1]
        ok = tot > 1e-18
        safe = np.where(ok, tot, 1.0)
        lr = {}
        for cs in lr_cutoffs:
            num = d2_arr[cs:].sum(axis=0) if cs <= c_max else np.zeros(C - 1, dtype=np.float64)
            lr[int(cs)] = np.where(ok, num / safe, np.nan).astype(np.float64)
        c_vec = np.arange(1, c_max + 1, dtype=np.float64)[:, None]
        cent = np.where(ok, (c_vec * d2_arr[1:]).sum(axis=0) / safe, np.nan).astype(np.float64)
        nc = np.full((max_c_curve, C - 1), np.nan, dtype=np.float32)
        lim = min(max_c_curve, c_max)
        for c in range(1, lim + 1):
            nc[c - 1] = np.where(ok, d2_arr[c] / safe, np.nan)
        return {"total": tot.astype(np.float64), "lr": lr, "centroid": cent, "norm_curve": nc}

    return {
        "U": _pack(d2_U),
        "W_mean": _pack(d2_Wm),
        "W_sum": _pack(d2_Ws),
        "off_diag_signed": off_diag_signed.astype(np.float64),
        "off_diag_abs": off_diag_abs.astype(np.float64),
    }


def extract_step4_directions(item, probs_b, basis_b, w_b, support_toks):
    """Step 4: Extract S_c directions at c in {1, 2, 3, 4, 6, c_max_gated} for the 25 Step 6 items (headline)."""
    idx_b = item["idx_b"]
    cwords = [item["cand_words_a"][i] for i in idx_b]
    ccls = [item["sub_cls_a"][i] for i in idx_b]
    p_raw = item["p_raw_a"][idx_b]
    q_b = p_raw / max(1e-30, float(p_raw.sum()))
    sw = np.sqrt(w_b)
    c_max = basis_b["c_max"]
    abs_d = item["abs_d"]
    signed_d = item["signed_d"]
    all_k = item["all_k"]
    probs_np = probs_b.cpu().numpy()  # [R, Cb, M]
    Cb = len(idx_b)
    k5 = min(5, Cb)

    present_cs = [c for c in range(1, c_max + 1) if basis_b["Q_S"][c].shape[1] > 0]
    c_max_gated = max(present_cs) if present_cs else 0
    target_cs = sorted({c for c in (1, 2, 3, 4, 6, c_max_gated) if 1 <= c <= c_max and basis_b["Q_S"][c].shape[1] > 0})

    out_dirs = []
    for c in target_cs:
        Qc = basis_b["Q_S"][c]
        slot_us = basis_b["slot_u_by_c"].get(c, [])
        for di in range(Qc.shape[1]):
            q_vec = Qc[:, di]
            f_vec = q_vec / sw
            order = np.argsort(f_vec)
            top5_i = order[::-1][:k5]
            bot5_i = order[:k5]
            top5 = [{"word": cwords[i], "f": float(f_vec[i]), "q": float(q_b[i]), "cls": ccls[i]} for i in top5_i]
            bot5 = [{"word": cwords[i], "f": float(f_vec[i]), "q": float(q_b[i]), "cls": ccls[i]} for i in bot5_i]

            best_ri, best_ov = None, -1.0
            for ri, _, u_k in slot_us:
                ov = float((q_vec @ u_k) ** 2)
                if ov > best_ov:
                    best_ov = ov
                    best_ri = ri
            if best_ri is None:
                best_ri = int(np.flatnonzero(abs_d == c)[0])

            # Top5-vs-Bot5 amplitude at contributing slot AND linear dp_f
            amp_f = float(np.max(np.abs(probs_np[best_ri, top5_i].mean(axis=0) - probs_np[best_ri, bot5_i].mean(axis=0))))
            wf = w_b * f_vec
            dp_f = wf @ probs_np[best_ri]
            g_idx = np.argsort(dp_f)[::-1][:5]
            l_idx = np.argsort(dp_f)[:5]
            max_abs_dp = float(np.max(np.abs(dp_f)))
            k_wi = int(all_k[best_ri])
            out_dirs.append({
                "c": int(c),
                "is_c_max_gated": bool(c == c_max_gated),
                "dir_idx": int(di),
                "slot_offset": int(signed_d[best_ri]),
                "slot_word": item["words"][k_wi],
                "amp": amp_f,
                "max_abs_dp": max_abs_dp,
                "top5_cands": top5,
                "bot5_cands": bot5,
                "gained_fillers": [{"tok": support_toks[int(i)], "dp": float(dp_f[i])} for i in g_idx if dp_f[i] > 0],
                "lost_fillers": [{"tok": support_toks[int(i)], "dp": float(dp_f[i])} for i in l_idx if dp_f[i] < 0],
            })
    return {
        "item_id": item["item_id"],
        "orig_word": item["orig_word"],
        "swords_pos": item["swords_pos"],
        "ptb_tag": item["ptb_tag"],
        "c_max": int(c_max),
        "c_max_gated": int(c_max_gated),
        "context": " ".join(item["words"]),
        "directions": out_dirs,
    }


@torch.no_grad()
def process_one_item(item, bert_mlm, head_s, mask_id, bsz, n_shuffles, rng_gen, cfg, *, extract_s4=False, support_toks=None):
    """Stream one item: GPU forward passes -> slot diagnostics (top-3 + amp + shuffle null) -> all gated bases & spectra."""
    device = head_s["E_S_f16"].device
    base = torch.tensor(item["ids"], dtype=torch.long, device=device)
    fwp = item["target_wp"]
    wps = item["word_pieces"]
    all_k_wps = [wps[k][0] for k in item["all_k"]]
    cands_t = torch.tensor(item["cands_a"], dtype=torch.long, device=device)

    probs_a = eval_masked_slots_for_candidates(
        bert_mlm, base, fwp, cands_t, all_k_wps, head_s, mask_id, bsz,
    ).transpose(0, 1).contiguous()  # [R, C_a, M] float64

    idx_b = item["idx_b"]
    idx_b_t = torch.tensor(idx_b, dtype=torch.long, device=device)
    probs_b = probs_a.index_select(1, idx_b_t)

    abs_d = item["abs_d"]
    lr_cutoffs = [int(c) for c in cfg.gated.lr_cutoffs]
    max_c_curve = int(cfg.gated.max_c_curve)

    # Compact per-slot diagnostics to persist in Forge store
    slot_cache = {}
    sweep_out = {}
    gate_pass_by_k = {}  # key=(filt, w, gate, cap) -> (passed_cnt[max_c], total_cnt[max_c])
    nest_viols = 0
    none_sanity_err = 0.0
    s4_pack = None

    for filt_name, probs_f, p_raw_f in (
        ("b", probs_b, item["p_raw_a"][idx_b]),
        ("a", probs_a, item["p_raw_a"]),
    ):
        for w_name in ("q_mix", "uniform"):
            w_np = weights_from_raw_p(p_raw_f, w_name)
            diag = compute_slot_diagnostics_gpu(probs_f, w_np, n_shuffles, rng_gen)
            fw_key = f"{filt_name}|{w_name}"
            slot_cache[fw_key] = {
                "s_top3": diag["s_top3"].astype(np.float32),
                "u_top3": diag["u_top3"].astype(np.float16),
                "amp_top3": diag["amp_top3"].astype(np.float32),
                "null_q": diag["null_q"].astype(np.float32),
            }

            # For (b, q_mix): run ALL 10 gates x 2 caps (max3, max1).
            # For other (filt, w): run key gates (none, amp_0.005, coh90, coh95, coh99, coh95_amp005) x 2 caps — actually all 10 gates is <5ms! Run ALL 10!
            for gate_name in GATE_ORDER:
                for cap_name, max_dirs in (("max3", 3), ("max1", 1)):
                    pmask = gate_pass_mask(diag["s_top3"], diag["amp_top3"], diag["null_q"], gate_name, max_dirs)
                    basis = build_gated_range_basis(diag["u_top3"], pmask, abs_d, w_np)
                    nest_viols += basis["nest_viol"]

                    # Per-distance slot gate-pass counts (slot passes if any dir passed)
                    slot_passed = pmask.any(axis=1)
                    pass_k = np.zeros(max_c_curve, dtype=np.int32)
                    tot_k = np.zeros(max_c_curve, dtype=np.int32)
                    for ri, ak in enumerate(abs_d):
                        if 1 <= ak <= max_c_curve:
                            tot_k[ak - 1] += 1
                            if slot_passed[ri]:
                                pass_k[ak - 1] += 1

                    # Compact basis curves
                    dim_curve = np.full(max_c_curve, np.nan, dtype=np.float32)
                    sat_curve = np.full(max_c_curve, np.nan, dtype=np.float32)
                    lim = min(max_c_curve, basis["c_max"])
                    for c in range(1, lim + 1):
                        dim_curve[c - 1] = float(basis["dim_U"][c])
                        sat_curve[c - 1] = 1.0 if basis["dim_U"][c] >= basis["max_rank"] else 0.0

                    specs = compute_all_three_spectra(basis, diag["G_k"], abs_d, w_np, lr_cutoffs, max_c_curve)

                    # Sanity check: (b, q_mix, none, max1, U) == swords_swap_spectrum b|r1|q_mix!
                    if filt_name == "b" and w_name == "q_mix" and gate_name == "none" and cap_name == "max1":
                        prev_ref = item["prev_none_ref"]
                        ref_lr4 = prev_ref["lr"][4]
                        cur_lr4 = specs["U"]["lr"][4]
                        ok_s = np.isfinite(ref_lr4) & np.isfinite(cur_lr4)
                        if ok_s.any():
                            none_sanity_err = max(none_sanity_err, float(np.max(np.abs(ref_lr4[ok_s] - cur_lr4[ok_s]))))

                    cfg_key = f"{filt_name}|{w_name}|{gate_name}|{cap_name}"
                    keep_curve = (cfg_key in ("b|q_mix|coh95|max3", "b|q_mix|none|max1", "b|q_mix|amp_0.005|max3", "b|q_mix|coh95_amp005|max3"))
                    sweep_out[cfg_key] = {
                        "dim_curve": dim_curve,
                        "sat_curve": sat_curve,
                        "sat_c": basis["sat_c"],
                        "saturated": basis["saturated"],
                        "has_ge4": basis["has_ge4"],
                        "has_ge6": basis["has_ge6"],
                        "pass_k": pass_k,
                        "tot_k": tot_k,
                        "off_diag_signed": specs["off_diag_signed"],
                        "off_diag_abs": specs["off_diag_abs"],
                        "U": {k: v for k, v in specs["U"].items() if (k != "norm_curve" or keep_curve)},
                        "W_mean": {k: v for k, v in specs["W_mean"].items() if (k != "norm_curve" or keep_curve)},
                        "W_sum": {k: v for k, v in specs["W_sum"].items() if (k != "norm_curve" or keep_curve)},
                    }
                    if extract_s4 and cfg_key == "b|q_mix|coh95|max3":
                        s4_pack = extract_step4_directions(item, probs_f, basis, w_np, support_toks)

    del probs_a, probs_b
    return {
        "item_id": item["item_id"],
        "swords_pos": item["swords_pos"],
        "c_max": item["c_max"],
        "idx_b": idx_b,
        "p_raw_a": item["p_raw_a"],
        "sub_cls_a": item["sub_cls_a"],
        "wn_rels_a": item["wn_rels_a"],
        "sweep": sweep_out,
        "nest_viols": nest_viols,
        "none_sanity_err": none_sanity_err,
    }, {
        "item_id": item["item_id"],
        "abs_d": abs_d.astype(np.int16),
        "signed_d": item["signed_d"].astype(np.int16),
        "slots": slot_cache,
    }, s4_pack


# ---------------------------------------------------------------------------
# Statistical Aggregation (Steps 2 & 3)
# ---------------------------------------------------------------------------

def _fit_mixedlm_robust(df_sub):
    for meth in ("lbfgs", "bfgs", "powell", "nm"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                md = smf.mixedlm("y ~ is_acc + log_q + C(pos)", df_sub, groups=df_sub["item_id"])
                fit = md.fit(reml=True, method=meth)
                if fit.converged and np.isfinite(fit.params["is_acc"]) and np.isfinite(fit.bse["is_acc"]) and fit.bse["is_acc"] > 0:
                    coef = float(fit.params["is_acc"])
                    se = float(fit.bse["is_acc"])
                    return {
                        "n_swaps": int(len(df_sub)),
                        "n_items": int(df_sub["item_id"].nunique()),
                        "coef_is_acc": coef,
                        "se": se,
                        "ci_low": coef - 1.96 * se,
                        "ci_high": coef + 1.96 * se,
                        "pvalue": float(fit.pvalues["is_acc"]),
                        "coef_log_q": float(fit.params["log_q"]),
                        "method": meth,
                    }
            except Exception:
                continue
    return {"error": "all optimizers failed"}


def analyze_configuration(records, cfg_key, weight_mode, cfg, *, full_details=False):
    """Analyze one (filt|w|gate|cap) x weight_mode (U / W_mean / W_sum)."""
    filt_name = cfg_key.split("|")[0]
    lr_cutoffs = [int(c) for c in cfg.gated.lr_cutoffs]
    max_c_curve = int(cfg.gated.max_c_curve)
    n_boot = int(cfg.gated.n_bootstrap)

    # Basis & gate-pass stats
    dim_mat = np.stack([r["sweep"][cfg_key]["dim_curve"] for r in records], axis=0)
    sat_mat = np.stack([r["sweep"][cfg_key]["sat_curve"] for r in records], axis=0)
    pass_sum = np.sum([r["sweep"][cfg_key]["pass_k"] for r in records], axis=0).astype(np.float64)
    tot_sum = np.sum([r["sweep"][cfg_key]["tot_k"] for r in records], axis=0).astype(np.float64)
    pass_rate = np.where(tot_sum > 0, pass_sum / np.maximum(1.0, tot_sum), np.nan)

    sat_cs = [r["sweep"][cfg_key]["sat_c"] for r in records if r["sweep"][cfg_key]["saturated"]]
    basis_stats = {
        "n_items": len(records),
        "frac_saturated": float(np.mean([1.0 if r["sweep"][cfg_key]["saturated"] else 0.0 for r in records])),
        "sat_c_mean": float(np.mean(sat_cs)) if sat_cs else float("nan"),
        "sat_c_median": float(np.median(sat_cs)) if sat_cs else float("nan"),
        "frac_has_ge4": float(np.mean([1.0 if r["sweep"][cfg_key]["has_ge4"] else 0.0 for r in records])),
        "frac_has_ge6": float(np.mean([1.0 if r["sweep"][cfg_key]["has_ge6"] else 0.0 for r in records])),
        "dim_U_by_c": {str(c): float(np.nanmean(dim_mat[:, c - 1])) for c in range(1, max_c_curve + 1)},
        "sat_frac_by_c": {str(c): float(np.nanmean(sat_mat[:, c - 1])) for c in range(1, max_c_curve + 1)},
        "gate_pass_by_k": {str(c): float(pass_rate[c - 1]) for c in range(1, max_c_curve + 1)},
    }

    # Off-diagonal energy summary (across labelled swaps)
    od_s, od_a = [], []
    for rec in records:
        idx_use = rec["idx_b"] if filt_name == "b" else list(range(len(rec["sub_cls_a"])))
        labs = [rec["sub_cls_a"][i] for i in idx_use[1:]]
        m_lab = np.array([l in ("acceptable", "unacceptable") for l in labs], dtype=bool)
        if m_lab.any():
            vs = rec["sweep"][cfg_key]["off_diag_signed"][m_lab]
            va = rec["sweep"][cfg_key]["off_diag_abs"][m_lab]
            vs = vs[np.isfinite(vs)]
            va = va[np.isfinite(va)]
            if len(vs):
                od_s.append(float(vs.mean()))
                od_a.append(float(va.mean()))
    off_diag_summary = {
        "signed_mean": float(np.mean(od_s)) if od_s else float("nan"),
        "signed_median": float(np.median(od_s)) if od_s else float("nan"),
        "abs_mean": float(np.mean(od_a)) if od_a else float("nan"),
        "abs_median": float(np.median(od_a)) if od_a else float("nan"),
    }

    metrics = [f"LR({c})" for c in lr_cutoffs] + ["centroid", "total"]

    def _get_arr(spec_d, mname):
        if mname.startswith("LR("):
            return spec_d["lr"][int(mname[3:-1])]
        return spec_d[mname]

    def _compare(pos_lbl, neg_lbl, pos_filter=None, use_wn=False, seed_base=100, want_curves=False):
        diffs = {m: [] for m in metrics}
        aucs = {m: [] for m in metrics}
        pmeans = {m: [] for m in metrics}
        nmeans = {m: [] for m in metrics}
        c_pos, c_neg = [], []

        for rec in records:
            if pos_filter is not None and rec["swords_pos"] != pos_filter:
                continue
            sp = rec["sweep"][cfg_key][weight_mode]
            idx_use = rec["idx_b"] if filt_name == "b" else list(range(len(rec["sub_cls_a"])))
            labs = [rec["wn_rels_a"][i] if use_wn else rec["sub_cls_a"][i] for i in idx_use[1:]]
            mp = np.array([l == pos_lbl for l in labs], dtype=bool)
            mn = np.array([l == neg_lbl for l in labs], dtype=bool)
            if not (mp.any() and mn.any()):
                continue
            for m in metrics:
                arr = _get_arr(sp, m)
                vp = arr[mp]; vn = arr[mn]
                vp = vp[np.isfinite(vp)]; vn = vn[np.isfinite(vn)]
                if len(vp) == 0 or len(vn) == 0:
                    continue
                pm, nm = float(vp.mean()), float(vn.mean())
                pmeans[m].append(pm); nmeans[m].append(nm)
                diffs[m].append(pm - nm)
                y = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])
                s = np.concatenate([vp, vn])
                aucs[m].append(float(roc_auc_score(y, s)))
            if want_curves and "norm_curve" in sp:
                nc = sp["norm_curve"]
                with np.errstate(all="ignore"):
                    vp_c = np.nanmean(nc[:, mp], axis=1)
                    vn_c = np.nanmean(nc[:, mn], axis=1)
                if np.isfinite(vp_c).any() and np.isfinite(vn_c).any():
                    c_pos.append(vp_c); c_neg.append(vn_c)

        m_out = {}
        for mi, m in enumerate(metrics):
            m_out[m] = {
                "pos_mean": bootstrap_ci(pmeans[m], n_boot, seed=seed_base + mi * 4),
                "neg_mean": bootstrap_ci(nmeans[m], n_boot, seed=seed_base + mi * 4 + 1),
                "paired_diff": bootstrap_ci(diffs[m], n_boot, seed=seed_base + mi * 4 + 2),
                "within_auc": bootstrap_ci(aucs[m], n_boot, seed=seed_base + mi * 4 + 3),
            }
        curves_out = None
        if want_curves and c_pos and c_neg:
            mp_m = np.stack(c_pos, axis=0)
            mn_m = np.stack(c_neg, axis=0)
            curves_out = {
                "n_items": int(len(mp_m)),
                "pos_by_c": {str(c): bootstrap_ci(mp_m[:, c - 1], n_boot, seed=seed_base + 200 + c) for c in range(1, max_c_curve + 1)},
                "neg_by_c": {str(c): bootstrap_ci(mn_m[:, c - 1], n_boot, seed=seed_base + 300 + c) for c in range(1, max_c_curve + 1)},
            }
        return {"metrics": m_out, "curves": curves_out}

    want_c = full_details or (cfg_key == "b|q_mix|coh95|max3" and weight_mode in ("U", "W_mean"))
    out = {
        "basis_stats": basis_stats,
        "off_diag": off_diag_summary,
        "acc_vs_unacc": _compare("acceptable", "unacceptable", seed_base=1000, want_curves=want_c),
    }

    if full_details:
        out["by_pos"] = {
            p: _compare("acceptable", "unacceptable", pos_filter=p, seed_base=2000 + pi * 500)
            for pi, p in enumerate(SWORDS_POS_ORDER)
        }
        out["wn_secondary"] = {
            "syn_vs_other": _compare("synonym", "other", use_wn=True, seed_base=5000),
            "ant_vs_other": _compare("antonym", "other", use_wn=True, seed_base=6000),
            "syn_vs_ant": _compare("synonym", "antonym", use_wn=True, seed_base=7000),
        }
        rows = []
        for rec in records:
            sp = rec["sweep"][cfg_key][weight_mode]
            idx_use = rec["idx_b"] if filt_name == "b" else list(range(len(rec["sub_cls_a"])))
            p_sub = rec["p_raw_a"][idx_use]
            q_sub = p_sub / max(1e-30, float(p_sub.sum()))
            for j, oi in enumerate(idx_use[1:]):
                cls = rec["sub_cls_a"][oi]
                if cls not in ("acceptable", "unacceptable"):
                    continue
                row = {
                    "item_id": rec["item_id"],
                    "is_acc": 1.0 if cls == "acceptable" else 0.0,
                    "log_q": float(np.log(max(1e-30, q_sub[j + 1]))),
                    "pos": rec["swords_pos"],
                }
                for m in metrics:
                    row[m] = float(_get_arr(sp, m)[j])
                rows.append(row)
        df = pd.DataFrame(rows)
        out["plausibility_mixedlm"] = {
            m: _fit_mixedlm_robust(df[["item_id", "is_acc", "log_q", "pos", m]].dropna().rename(columns={m: "y"}))
            for m in metrics
        }
    return out


# ---------------------------------------------------------------------------
# Figures & Report
# ---------------------------------------------------------------------------

def make_figures_and_report(summary_map, step4_items, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    max_c = int(meta["max_c_curve"])
    cs = list(range(1, max_c + 1))

    hl_key = "b|q_mix|coh95|max3|W_mean"
    hl_U_key = "b|q_mix|coh95|max3|U"
    hl = summary_map[hl_key]
    hl_U = summary_map[hl_U_key]

    # Fig 1: Gate-pass rate against |k| for each gate (filter b, q_mix, max3)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    amp_gates = (("amp_0.001", "amp >= 0.001"), ("amp_0.0025", "amp >= 0.0025"), ("amp_0.005", "amp >= 0.005"),
                 ("amp_0.01", "amp >= 0.01"), ("amp_0.02", "amp >= 0.02"))
    for g, lbl in amp_gates:
        gp = summary_map[f"b|q_mix|{g}|max3|W_mean"]["basis_stats"]["gate_pass_by_k"]
        axes[0].plot(cs, [gp[str(c)] for c in cs], "o-", ms=3.5, label=lbl)
    axes[0].set_title("Amplitude Gates: Slot Pass Rate vs |k| (Filter b, q_mix, max3)")
    axes[0].set_xlabel("|k|"); axes[0].set_ylabel("Fraction of slots passing gate")
    axes[0].set_ylim(-0.02, 1.05); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

    coh_gates = (("coh90", "coh90"), ("coh95", "coh95 (headline)"), ("coh99", "coh99"), ("coh95_amp005", "coh95 & amp >= 0.005"))
    for g, lbl in coh_gates:
        gp = summary_map[f"b|q_mix|{g}|max3|W_mean"]["basis_stats"]["gate_pass_by_k"]
        axes[1].plot(cs, [gp[str(c)] for c in cs], "o-", ms=3.5, label=lbl)
    axes[1].set_title("Coherence Gates: Slot Pass Rate vs |k| (Filter b, q_mix, max3)")
    axes[1].set_xlabel("|k|"); axes[1].set_ylabel("Fraction of slots passing gate")
    axes[1].set_ylim(-0.02, 1.05); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_gate_pass_vs_k.png", dpi=150); plt.close(fig)

    # Fig 2: dim U_c against c for none / amp 0.005 / coh95 (plus coh95+amp005)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    for g, cap, col, lbl in (
        ("none", "max1", "#7f7f7f", "none (max1, prev baseline)"),
        ("none", "max3", "#1f77b4", "none (max3)"),
        ("amp_0.005", "max3", "#ff7f0e", "amp >= 0.005 (max3)"),
        ("coh95", "max3", "#2ca02c", "coh95 (max3, headline)"),
        ("coh95_amp005", "max3", "#d62728", "coh95 & amp >= 0.005 (max3)"),
    ):
        bs = summary_map[f"b|q_mix|{g}|{cap}|W_mean"]["basis_stats"]
        axes[0].plot(cs, [bs["dim_U_by_c"][str(c)] for c in cs], "o-", color=col, ms=3.5, label=lbl)
        axes[1].plot(cs, [bs["sat_frac_by_c"][str(c)] for c in cs], "o-", color=col, ms=3.5, label=lbl)
    axes[0].set_title("Mean dim U_c vs c (Filter b, q_mix)")
    axes[0].set_xlabel("Cutoff c"); axes[0].set_ylabel("Mean dim U_c"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.5)
    axes[1].set_title("Fraction Saturated (dim U_c = |C|-1)")
    axes[1].set_xlabel("Cutoff c"); axes[1].set_ylabel("Saturated fraction"); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_dim_Uc_gated.png", dpi=150); plt.close(fig)

    # Fig 3: Mean normalised spectra by class for headline (U) and (W_mean)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    for ax_i, (obj, ttl) in enumerate(((hl_U, "Headline (b, q_mix, coh95, max3): Unweighted (U)"),
                                       (hl, "Headline (b, q_mix, coh95, max3): Weighted (W, mean)"))):
        cv = obj["acc_vs_unacc"]["curves"]
        if cv is not None:
            for side, col, lbl in (("pos_by_c", "#2ca02c", "Acceptable (>0.5)"), ("neg_by_c", "#d62728", "Unacceptable (0)")):
                ys = [cv[side][str(c)]["point"] for c in cs]
                lo = [cv[side][str(c)]["ci_low"] for c in cs]
                hi = [cv[side][str(c)]["ci_high"] for c in cs]
                axes[ax_i].plot(cs, ys, "o-", color=col, ms=3.5, label=lbl)
                axes[ax_i].fill_between(cs, lo, hi, color=col, alpha=0.15)
        axes[ax_i].set_title(ttl)
        axes[ax_i].set_xlabel("Range c = |k|"); axes[ax_i].set_ylabel("Mean d_c^2 / total")
        axes[ax_i].grid(alpha=0.25); axes[ax_i].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_headline_spectra_U_vs_W.png", dpi=150); plt.close(fig)

    # Step 4 long-range amp < 0.005 count
    s4_long = [d for it in step4_items for d in it["directions"] if d["c"] >= 4]
    s4_short = [d for it in step4_items for d in it["directions"] if d["c"] <= 3]
    frac_long_low_amp = float(np.mean([d["amp"] < 0.005 for d in s4_long])) if s4_long else float("nan")
    frac_long_low_dp = float(np.mean([d["max_abs_dp"] < 0.005 for d in s4_long])) if s4_long else float("nan")

    def _ci(d, fmt=".4f"):
        return f"{d['point']:{fmt}} [{d['ci_low']:{fmt}}, {d['ci_high']:{fmt}}]"

    hm = hl["acc_vs_unacc"]["metrics"]
    mlm = hl["plausibility_mixedlm"]
    hl_bs = hl["basis_stats"]

    lines = [
        "# Experiment: `swords_spectrum_gated`",
        "",
        "## Setup & Sanity Checks",
        f"- **Reused inputs:** exact `1,074` SWORDS v1.1 targets, inflected candidates `C_a`/`C_b`, `q`/`q_mix`, acceptability labels, POS, `log q`, and the `25` Step 6 items from `{meta['prev_artefacts']}` (alignment max `|Δp_raw| = {meta['max_p_align_err']:.2e}`).",
        f"- **Compute:** `bert-base-cased`, fp16 passes, float64 algebra, support `|S|=6000`, `n_shuffles = {meta['n_shuffles']}` GPU-batched column shuffles per slot. Pilot (`{meta['pilot_n']}` items): `{meta['pilot_sec_per_item']:.2f}` s/item; actual total runtime: `{meta['total_seconds'] / 60:.1f}` min.",
        f"- **Checks:** total nesting violations across all gates = `{meta['total_nest_viols']}`; `none` (`b|q_mix|none|max1|U`) sanity check vs `swords_swap_spectrum` max `|ΔLR(4)| = {meta['max_none_sanity_err']:.2e}`.",
        f"- **Off-diagonal energy between different `S_c` (headline `coh95`, `max3`):** signed mean = `{hl['off_diag']['signed_mean']:+.4f}` (median `{hl['off_diag']['signed_median']:+.4f}`), absolute mean = `{hl['off_diag']['abs_mean']:.4f}` (median `{hl['off_diag']['abs_median']:.4f}`).",
        "",
        "## Verdict (Numerical Only — Headline: Filter (b), `w = q_mix`, `coh95`, `max3`, Weighted `(W)` Mean)",
    ]
    for m in ("LR(2)", "LR(4)", "centroid", "total"):
        d = hm[m]
        reg = mlm.get(m, {})
        reg_str = f"coef={reg['coef_is_acc']:+.4f} [{reg['ci_low']:+.4f}, {reg['ci_high']:+.4f}] (p={reg['pvalue']:.2e}, {reg['method']})" if "coef_is_acc" in reg else str(reg.get("error", "n/a"))
        lines.append(
            f"- **`{m}` (`N_items = {d['paired_diff']['n']}`):** Acc = `{d['pos_mean']['point']:.4f}`, Unacc = `{d['neg_mean']['point']:.4f}`, "
            f"paired diff = **{_ci(d['paired_diff'], '+.4f')}**, within-item AUC = **{_ci(d['within_auc'])}**, "
            f"MixedLM (`class + log q + POS + (1|item)`): `{reg_str}`."
        )
    lines.append(
        f"- **Headline basis & reach (`b|q_mix|coh95|max3`):** saturation rate = **{hl_bs['frac_saturated']*100:.1f}%** (sat `c` med `{hl_bs['sat_c_median']:.1f}`), "
        f"`dim U_1 = {hl_bs['dim_U_by_c']['1']:.1f}`, `dim U_4 = {hl_bs['dim_U_by_c']['4']:.1f}`, `dim U_20 = {hl_bs['dim_U_by_c']['20']:.1f}`; "
        f"items with any direction at `c >= 4`: **{hl_bs['frac_has_ge4']*100:.1f}%**, at `c >= 6`: **{hl_bs['frac_has_ge6']*100:.1f}%**; "
        f"slot gate-pass rate: `|k|=1`: `{hl_bs['gate_pass_by_k']['1']*100:.1f}%`, `|k|=2`: `{hl_bs['gate_pass_by_k']['2']*100:.1f}%`, `|k|=4`: `{hl_bs['gate_pass_by_k']['4']*100:.1f}%`, `|k|=10`: `{hl_bs['gate_pass_by_k']['10']*100:.1f}%`, `|k|=20`: `{hl_bs['gate_pass_by_k']['20']*100:.1f}%`."
    )

    lines += [
        "",
        "## Step 2 — Gate-Pass Curves, `dim U_c`, and Saturation (Filter b, `q_mix`, `max3` + `none|max1`)",
        "![Gate pass vs k](figures/fig1_gate_pass_vs_k.png)",
        "",
        "![dim U_c gated](figures/fig2_dim_Uc_gated.png)",
        "",
        "| Gate (`cap`) | Pass `|k|=1 / 2 / 4 / 6 / 10 / 20` | `dim U_1 / 4 / 10 / 20` | Sat rate (med `c`) | Has `c>=4` / `c>=6` |",
        "|---|---|---|---|---|",
    ]
    for g, cap in [("none", "max1")] + [(g, "max3") for g in GATE_ORDER]:
        bs = summary_map[f"b|q_mix|{g}|{cap}|W_mean"]["basis_stats"]
        gp, du = bs["gate_pass_by_k"], bs["dim_U_by_c"]
        lines.append(
            f"| `{g}` (`{cap}`) | {gp['1']*100:.0f}% / {gp['2']*100:.0f}% / {gp['4']*100:.0f}% / {gp['6']*100:.0f}% / {gp['10']*100:.0f}% / {gp['20']*100:.0f}% "
            f"| {du['1']:.1f} / {du['4']:.1f} / {du['10']:.1f} / {du['20']:.1f} "
            f"| {bs['frac_saturated']*100:.1f}% ({bs['sat_c_median']:.1f}) "
            f"| {bs['frac_has_ge4']*100:.1f}% / {bs['frac_has_ge6']*100:.1f}% |"
        )

    lines += [
        "",
        "## Step 3 — Separation Spectra, POS/WordNet Breakdown, and Full Sweep Table",
        "![Headline spectra U vs W](figures/fig3_headline_spectra_U_vs_W.png)",
        "",
        "### 3a. Headline POS Stratification & WordNet Secondary (`b|q_mix|coh95|max3|W_mean`)",
        "",
        "| Slice | `N` | Δ `LR(2)` [95% CI] | AUC `LR(2)` | Δ `LR(4)` [95% CI] | AUC `LR(4)` | Δ `centroid` [95% CI] | AUC `cent` | Δ `total` |",
        "|---|---:|---|---|---|---|---|---|---:|",
    ]
    for p in SWORDS_POS_ORDER:
        m = hl["by_pos"][p]["metrics"]
        lines.append(
            f"| POS `{p}` | {m['LR(2)']['paired_diff']['n']} | {_ci(m['LR(2)']['paired_diff'], '+.4f')} | {m['LR(2)']['within_auc']['point']:.3f} "
            f"| {_ci(m['LR(4)']['paired_diff'], '+.4f')} | {m['LR(4)']['within_auc']['point']:.3f} "
            f"| {_ci(m['centroid']['paired_diff'], '+.3f')} | {m['centroid']['within_auc']['point']:.3f} "
            f"| {m['total']['paired_diff']['point']:+.4f} |"
        )
    for wk, wlbl in (("syn_vs_other", "WN Synonym vs Other"), ("ant_vs_other", "WN Antonym vs Other"), ("syn_vs_ant", "WN Synonym vs Antonym")):
        m = hl["wn_secondary"][wk]["metrics"]
        lines.append(
            f"| {wlbl} | {m['LR(2)']['paired_diff']['n']} | {_ci(m['LR(2)']['paired_diff'], '+.4f')} | {m['LR(2)']['within_auc']['point']:.3f} "
            f"| {_ci(m['LR(4)']['paired_diff'], '+.4f')} | {m['LR(4)']['within_auc']['point']:.3f} "
            f"| {_ci(m['centroid']['paired_diff'], '+.3f')} | {m['centroid']['within_auc']['point']:.3f} "
            f"| {m['total']['paired_diff']['point']:+.4f} |"
        )

    lines += [
        "",
        "### 3b. Sweep Table (All Gates, Caps, Weightings, Filters, and Weights)",
        "",
        "| Config (`filt|w|gate|cap|mode`) | `N` | Δ `LR(2)` / AUC | Δ `LR(4)` / AUC | Δ `centroid` / AUC | Sat rate | Off-diag `|E_off|/E` |",
        "|---|---:|---|---|---|---|---:|",
    ]
    # Primary block: b|q_mix across all 10 gates x max3 x (W_mean, W_sum, U), plus max1 key gates, plus (b|uniform), (a|q_mix), (a|uniform)
    ordered_sweep_keys = []
    for g in GATE_ORDER:
        for mode in ("W_mean", "W_sum", "U"):
            ordered_sweep_keys.append(f"b|q_mix|{g}|max3|{mode}")
    for g in ("none", "amp_0.005", "coh90", "coh95", "coh99", "coh95_amp005"):
        for mode in ("W_mean", "U"):
            ordered_sweep_keys.append(f"b|q_mix|{g}|max1|{mode}")
    for fw in ("b|uniform", "a|q_mix", "a|uniform"):
        for g in ("none", "amp_0.005", "coh95", "coh99", "coh95_amp005"):
            for mode in ("W_mean", "U"):
                ordered_sweep_keys.append(f"{fw}|{g}|max3|{mode}")

    for sk in ordered_sweep_keys:
        if sk not in summary_map:
            continue
        obj = summary_map[sk]
        m = obj["acc_vs_unacc"]["metrics"]
        bs = obj["basis_stats"]
        tag = f"**`{sk}`**" if sk == hl_key else f"`{sk}`"
        lines.append(
            f"| {tag} | {m['LR(2)']['paired_diff']['n']} "
            f"| {m['LR(2)']['paired_diff']['point']:+.4f} / {m['LR(2)']['within_auc']['point']:.3f} "
            f"| {m['LR(4)']['paired_diff']['point']:+.4f} / {m['LR(4)']['within_auc']['point']:.3f} "
            f"| {m['centroid']['paired_diff']['point']:+.3f} / {m['centroid']['within_auc']['point']:.3f} "
            f"| {bs['frac_saturated']*100:.1f}% | {obj['off_diag']['abs_mean']:.3f} |"
        )

    lines += [
        "",
        "## Step 4 — What Remains in the Basis (Claude's Qualitative Reading)",
        f"- **Long-range low-amplitude fraction (`25` Step 6 items, headline `b|q_mix|coh95|max3`):** `{len(s4_short)}` short-range (`c ≤ 3`) and `{len(s4_long)}` long-range (`c ≥ 4`) directions remain. Among long-range directions, fraction with top5/bot5 `amp < 0.005` = **{frac_long_low_amp*100:.1f}%** (fraction with linear `max|Δp| < 0.005` = **{frac_long_low_dp*100:.1f}%**, vs **44.1%** in `swords_swap_spectrum`).",
        "<!-- QUALITATIVE_SECTION_PLACEHOLDER -->",
        f"*(Pending manual reading of all `{len(step4_items)}` items in `directions_for_inspection.json`.)*",
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/swords_spectrum_gated_artefacts.pt`",
        "- Summary JSON: `experiments/swords_spectrum_gated/results.json`",
        "- Step 4 directions JSON: `experiments/swords_spectrum_gated/directions_for_inspection.json`",
        "- Figures: `experiments/swords_spectrum_gated/figures/fig1_gate_pass_vs_k.png`, `fig2_dim_Uc_gated.png`, `fig3_headline_spectra_U_vs_W.png`",
        "",
        "## Appendix — Step 4 Directions (`25` Items from `swords_swap_spectrum` Step 6, Headline `b|q_mix|coh95|max3`)",
        "",
        "| Item / Target (`POS`) | `c` (slot, `amp`) | Top 5 candidates (`f > 0`) | Bottom 5 candidates (`f < 0`) | Gained fillers (`+Δp`) | Lost fillers (`-Δp`) |",
        "|---|---|---|---|---|---|",
    ]
    for it in step4_items:
        hdr = f"`{it['item_id']}` `{it['orig_word']}` (`{it['swords_pos']}`, `c_max_g={it['c_max_gated']}`)"
        if not it["directions"]:
            lines.append(f"| {hdr} | *(none passed `coh95`)* | — | — | — | — |")
            continue
        for di, d in enumerate(it["directions"]):
            t5 = ", ".join(f"`{x['word']}`({x['f']:+.1f})" for x in d["top5_cands"])
            b5 = ", ".join(f"`{x['word']}`({x['f']:+.1f})" for x in d["bot5_cands"])
            gf = ", ".join(f"`{x['tok']}`({x['dp']:+.3f})" for x in d["gained_fillers"])
            lf = ", ".join(f"`{x['tok']}`({x['dp']:+.3f})" for x in d["lost_fillers"])
            clbl = f"c={d['c']}{'*' if d['is_c_max_gated'] else ''} ({d['slot_offset']:+d} `{d['slot_word']}`, amp={d['amp']:.3f})"
            lines.append(f"| {hdr if di == 0 else ''} | {clbl} | {t5} | {b5} | {gf} | {lf} |")

    (report_dir / "report.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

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

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    support_toks = tokenizer.convert_ids_to_tokens(support_ids.tolist())
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)
    alpha_mask = build_alpha_word_mask(tokenizer, cand_mask)

    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)
    mask_id = tokenizer.mask_token_id
    bsz = int(cfg.runtime.batch_size)

    # Step 0: Load previous artefacts & align exact candidate sets without redoing inflection
    prev_art = torch.load(cfg.paths.prev_artefacts, map_location="cpu", weights_only=False)
    prev_records = prev_art["step3_records"]
    s4_ids = {x["item_id"] for x in prev_art["step6_items"]}
    t_al = time.monotonic()
    items, max_p_err = reconstruct_items_from_prev_artefacts(
        prev_records, absolute(cfg.paths.assets_dir), bert_mlm, tokenizer, cand_mask, alpha_mask,
        max_len=int(cfg.encoder.max_length), k_candidates=int(cfg.gated.k_candidates),
    )
    print(f"[ALIGN DONE] Reused {len(items)} items from swords_swap_spectrum (max |Δp_raw|={max_p_err:.2e}) in {time.monotonic() - t_al:.1f}s.", flush=True)

    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(int(cfg.seed))

    # 30-item pilot with n_shuffles = 100 (fallback to 50 if > budget_hours)
    n_shuf = int(cfg.gated.n_shuffles)
    n_pilot = min(int(cfg.gated.n_pilot), len(items))
    t_p = time.monotonic()
    records, compact_slots, step4_items = [], [], []
    for i in range(n_pilot):
        it = items[i]
        rec, sc, s4 = process_one_item(
            it, bert_mlm, head_s, mask_id, bsz, n_shuf, rng_gen, cfg,
            extract_s4=(it["item_id"] in s4_ids), support_toks=support_toks,
        )
        records.append(rec)
        compact_slots.append(sc)
        if s4 is not None:
            step4_items.append(s4)
    p_elapsed = time.monotonic() - t_p
    sec_per_item = p_elapsed / max(1, n_pilot)
    est_total_min = sec_per_item * len(items) / 60.0
    print(f"[PILOT] {n_pilot} items (n_shuffles={n_shuf}) in {p_elapsed:.1f}s ({sec_per_item:.2f} s/item) -> extrapolated all {len(items)} items = {est_total_min:.1f} min.", flush=True)

    if est_total_min > float(cfg.gated.budget_hours) * 60.0:
        n_shuf = int(cfg.gated.n_shuffles_fallback)
        print(f"[BUDGET] Extrapolated {est_total_min:.1f}m > {cfg.gated.budget_hours*60:.0f}m; switching to n_shuffles={n_shuf} and restarting pilot.", flush=True)
        rng_gen.manual_seed(int(cfg.seed))
        t_p = time.monotonic()
        records, compact_slots, step4_items = [], [], []
        for i in range(n_pilot):
            it = items[i]
            rec, sc, s4 = process_one_item(
                it, bert_mlm, head_s, mask_id, bsz, n_shuf, rng_gen, cfg,
                extract_s4=(it["item_id"] in s4_ids), support_toks=support_toks,
            )
            records.append(rec)
            compact_slots.append(sc)
            if s4 is not None:
                step4_items.append(s4)
        p_elapsed = time.monotonic() - t_p
        sec_per_item = p_elapsed / max(1, n_pilot)
        est_total_min = sec_per_item * len(items) / 60.0
        print(f"[PILOT FALLBACK] {n_pilot} items (n_shuffles={n_shuf}) in {p_elapsed:.1f}s ({sec_per_item:.2f} s/item) -> extrapolated = {est_total_min:.1f} min.", flush=True)

    # Stream remaining items with periodic checkpointing
    ckpt_path = tracking.path / "gated_checkpoint.pt"
    ckpt_every = int(cfg.gated.ckpt_every)
    t_run = time.monotonic()
    for i in range(n_pilot, len(items)):
        it = items[i]
        rec, sc, s4 = process_one_item(
            it, bert_mlm, head_s, mask_id, bsz, n_shuf, rng_gen, cfg,
            extract_s4=(it["item_id"] in s4_ids), support_toks=support_toks,
        )
        records.append(rec)
        compact_slots.append(sc)
        if s4 is not None:
            step4_items.append(s4)
        done = i + 1
        if done % ckpt_every == 0 or done == len(items):
            el = (time.monotonic() - t_run) + p_elapsed
            rate = done / max(1e-6, el)
            eta_m = (len(items) - done) / max(1e-6, rate) / 60.0
            atomic_torch_save({"done": done, "n_shuffles": n_shuf, "records": records, "step4_items": step4_items}, ckpt_path)
            print(f"[STREAM] {done}/{len(items)} items ({el / 60:.1f}m elapsed, ETA {eta_m:.1f}m)", flush=True)

    del bert_mlm, head_s
    torch.cuda.empty_cache()

    # Keep step4_items in the EXACT order of prev_art["step6_items"]
    s4_order = [x["item_id"] for x in prev_art["step6_items"]]
    s4_by_id = {x["item_id"]: x for x in step4_items}
    step4_ordered = [s4_by_id[iid] for iid in s4_order if iid in s4_by_id]

    # Statistical aggregation across full sweep
    t_agg = time.monotonic()
    summary_map = {}
    for filt in ("b", "a"):
        for w_name in ("q_mix", "uniform"):
            for gate_name in GATE_ORDER:
                for cap_name in ("max3", "max1"):
                    cfg_key = f"{filt}|{w_name}|{gate_name}|{cap_name}"
                    modes = ("W_mean", "W_sum", "U") if (filt == "b" and w_name == "q_mix" and cap_name == "max3") else ("W_mean", "U")
                    for mode in modes:
                        full_key = f"{cfg_key}|{mode}"
                        summary_map[full_key] = analyze_configuration(
                            records, cfg_key, mode, cfg, full_details=(full_key == "b|q_mix|coh95|max3|W_mean"),
                        )
    print(f"[AGG DONE] Aggregated {len(summary_map)} configurations in {time.monotonic() - t_agg:.1f}s.", flush=True)

    total_sec = float(time.monotonic() - t0)
    meta = {
        "prev_artefacts": str(cfg.paths.prev_artefacts),
        "forge_dir": str(tracking.path),
        "max_p_align_err": float(max_p_err),
        "n_shuffles": int(n_shuf),
        "pilot_n": int(n_pilot),
        "pilot_sec_per_item": float(sec_per_item),
        "max_c_curve": int(cfg.gated.max_c_curve),
        "total_nest_viols": int(sum(r["nest_viols"] for r in records)),
        "max_none_sanity_err": float(max(r["none_sanity_err"] for r in records)),
        "total_seconds": total_sec,
    }

    atomic_torch_save({"meta": meta, "compact_slots": compact_slots, "step4_items": step4_ordered}, tracking.path / "swords_spectrum_gated_artefacts.pt")
    atomic_json_save({"meta": meta, "summary": summary_map}, report_dir / "results.json")
    atomic_json_save({"step4_items": step4_ordered}, report_dir / "directions_for_inspection.json")
    make_figures_and_report(summary_map, step4_ordered, meta, report_dir)
    print(f"[ALL DONE] swords_spectrum_gated finished in {total_sec / 60:.1f}m -> {report_dir / 'report.md'}", flush=True)

    hl = summary_map["b|q_mix|coh95|max3|W_mean"]
    hm = hl["acc_vs_unacc"]["metrics"]
    tracking.finish({
        "total_sec": total_sec,
        "n_shuffles": n_shuf,
        "hl_diff_LR2": hm["LR(2)"]["paired_diff"]["point"],
        "hl_auc_LR2": hm["LR(2)"]["within_auc"]["point"],
        "hl_diff_LR4": hm["LR(4)"]["paired_diff"]["point"],
        "hl_auc_LR4": hm["LR(4)"]["within_auc"]["point"],
        "hl_diff_centroid": hm["centroid"]["paired_diff"]["point"],
        "hl_auc_centroid": hm["centroid"]["within_auc"]["point"],
        "hl_sat_rate": hl["basis_stats"]["frac_saturated"],
        "max_none_sanity_err": meta["max_none_sanity_err"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.swords_spectrum_gated",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
