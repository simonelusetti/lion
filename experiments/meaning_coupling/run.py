"""Experiment 3 (meaning_coupling): 2x2 form/meaning coupling matrix across distance."""
from collections import defaultdict
import json
from pathlib import Path
import time

from forge import run, start_run
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import (
    bootstrap_ci,
    check_stop_sentinel,
    cluster_average_linkage,
    far_slot_indices,
    get_candidates,
    js_divergence_matrix,
    ordering_averaged_two_slot_draws,
    ordering_averaged_two_slot_exact_q,
)
from library.io import absolute
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
    run_batched_support,
    support_probs_and_logp_vec,
)
from library.runtime import configure

ENTRY_NAMES = ("M_mm", "M_mf", "M_fm", "M_ff")


@torch.no_grad()
def _build_far_distance_with_two_removed(bert_mlm, base, var_wp, cands_t, other_wp, j_wp, far_wps, head_s, cand_mask, mask_id, n_draws, bsz, rng_np):
    """Build summed JS matrix D_far [C, C] for var_wp over far_wps, with other_wp and j_wp marginalised via n_draws ordering-averaged joint draws."""
    device = base.device
    C = len(cands_t)
    L = len(base)
    if C <= 1 or not far_wps:
        return np.zeros((C, C), dtype=np.float64)

    rows_list, pt_list, k_slices = [], [], []
    cur = 0
    for k_wp in far_wps:
        # 8 ordering-averaged draws of (other_wp, j_wp) with other_wp, j_wp, AND k_wp masked!
        da, db = ordering_averaged_two_slot_draws(
            bert_mlm, base, other_wp, j_wp, (k_wp,), cand_mask, mask_id, n_draws=n_draws, rng=rng_np,
        )
        # C * n_draws filled sentences with k_wp masked
        blk = base[None].expand(C * n_draws, L).clone()
        blk[:, k_wp] = mask_id
        blk[:, var_wp] = cands_t.repeat_interleave(n_draws)
        blk[:, other_wp] = da.repeat(C)
        blk[:, j_wp] = db.repeat(C)
        rows_list.append(blk)
        pt_list.extend([k_wp] * (C * n_draws))
        k_slices.append((cur, cur + C * n_draws))
        cur += C * n_draws

    all_rows = torch.cat(rows_list, dim=0)
    ls = run_batched_support(bert_mlm, all_rows, list(range(cur)), pt_list, head_s, bsz)
    p_all, _ = support_probs_and_logp_vec(ls, torch.full((cur,), -1, dtype=torch.long, device=device))

    D_sum = np.zeros((C, C), dtype=np.float64)
    for r0, r1 in k_slices:
        p_k = p_all[r0:r1].view(C, n_draws, -1).mean(dim=1)  # equal 1/n_draws average in probability space!
        D_sum += js_divergence_matrix(p_k).cpu().numpy()
    return D_sum


@torch.no_grad()
def evaluate_target_coupling(rec, bert_mlm, head_s, cand_mask, mask_id, cfg, rng_np):
    device = cfg.runtime.device
    ec = cfg.exp3
    bsz = int(cfg.runtime.batch_size)
    K = int(ec.k_candidates)
    min_q = float(ec.min_q)
    n_draws = int(ec.n_joint_draws)
    c_def = int(ec.default_c)
    lags = [int(x) for x in ec.lags]
    m_grid = [int(x) for x in ec.m_grid]

    base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
    L = len(base)
    p0 = rec["target_wi"]
    wp0 = rec["target_wp"]
    orig0 = rec["orig_tid"]
    wps = rec["word_pieces"]
    elig = np.array(rec["elig"], dtype=bool)
    W = rec["sent_len"]

    pair_records = []
    max_id_err = 0.0
    cands_counts = []

    for d in lags:
        pd = p0 + d
        if pd < 0 or pd >= W or not elig[pd]:
            continue
        wpd = wps[pd][0]
        origd = int(base[wpd].item())

        # Readouts: up to 2 adjacent to 0 (not pd), up to 2 adjacent to pd (not p0)
        readouts = []
        seen_j = set()
        for off in (-1, 1):
            j = p0 + off
            if 0 <= j < W and elig[j] and j != pd and j not in seen_j:
                readouts.append((j, "adj_0")); seen_j.add(j)
        for off in (-1, 1):
            j = pd + off
            if 0 <= j < W and elig[j] and j != p0 and j not in seen_j:
                readouts.append((j, "adj_d")); seen_j.add(j)

        for j, rtype in readouts:
            wpj = wps[j][0]
            # Candidate sets C_0 and C_d with 0, d, j masked
            c0, _, _, _ = get_candidates(bert_mlm, base, wp0, orig0, cand_mask, mask_id, K, min_q=min_q, mask_extra_wps=(wpd, wpj))
            cd, _, _, _ = get_candidates(bert_mlm, base, wpd, origd, cand_mask, mask_id, K, min_q=min_q, mask_extra_wps=(wp0, wpj))
            C0, Cd = len(c0), len(cd)
            cands_counts.extend([C0, Cd])
            if C0 < 2 or Cd < 2:
                continue

            # Frozen far classes of 0 and d (with other word & j removed via 8 ordering-averaged draws)
            far0_k = far_slot_indices(elig, p0, "absolute", c=c_def, exclude=(p0, pd, j))
            fard_k = far_slot_indices(elig, pd, "absolute", c=c_def, exclude=(p0, pd, j))
            far0_wps = [wps[k][0] for k in far0_k]
            fard_wps = [wps[k][0] for k in fard_k]

            D0 = _build_far_distance_with_two_removed(
                bert_mlm, base, wp0, c0, wpd, wpj, far0_wps, head_s, cand_mask, mask_id, n_draws, bsz, rng_np,
            )
            Dd = _build_far_distance_with_two_removed(
                bert_mlm, base, wpd, cd, wp0, wpj, fard_wps, head_s, cand_mask, mask_id, n_draws, bsz, rng_np,
            )

            # Exact ordering-averaged joint q(x0', xd') on C0 x Cd (with 0, d, j masked)
            q_joint = ordering_averaged_two_slot_exact_q(
                bert_mlm, base, wp0, wpd, c0, cd, (wpj,), cand_mask, mask_id, bsz,
            )  # [C0, Cd] float64

            # Evaluate p(Y_j | x0', xd', rest) for EVERY pair in C0 x Cd (j masked)
            n_grid = C0 * Cd
            g_rows = base[None].expand(n_grid, L).clone()
            g_rows[:, wpj] = mask_id
            g_rows[:, wp0] = c0.repeat_interleave(Cd)
            g_rows[:, wpd] = cd.repeat(C0)
            ls_g = run_batched_support(bert_mlm, g_rows, list(range(n_grid)), [wpj] * n_grid, head_s, bsz)
            p_grid, _ = support_probs_and_logp_vec(ls_g, torch.full((n_grid,), -1, dtype=torch.long, device=device))
            p_grid = p_grid.view(C0, Cd, -1)  # [C0, Cd, M] float64
            p11 = p_grid[0, 0]  # (orig0, origd) since orig is always at index 0!

            by_m = {}
            for m in m_grid:
                l0 = cluster_average_linkage(D0, m)
                ld = cluster_average_linkage(Dd, m)
                T0_idx = torch.tensor(np.where(l0 == l0[0])[0], dtype=torch.long, device=device)
                Td_idx = torch.tensor(np.where(ld == ld[0])[0], dtype=torch.long, device=device)
                all0 = torch.arange(C0, dtype=torch.long, device=device)
                alld = torch.arange(Cd, dtype=torch.long, device=device)
                sets0 = {"1": torch.tensor([0], dtype=torch.long, device=device), "m": T0_idx, "0": all0}
                setsd = {"1": torch.tensor([0], dtype=torch.long, device=device), "m": Td_idx, "0": alld}

                # Compute all 9 states F(s0, sd) = log p(Y_j | s0, sd, rest)
                F_st = {}
                for s0_k, i0 in sets0.items():
                    for sd_k, id_ in setsd.items():
                        q_sub = q_joint[i0][:, id_]
                        w_sub = q_sub / q_sub.sum().clamp_min(1e-30)
                        p_sub = p_grid[i0][:, id_, :]  # [n0, nd, M]
                        p_avg = (w_sub[:, :, None] * p_sub).sum(dim=(0, 1))
                        F_st[(s0_k, sd_k)] = p_avg.clamp_min(1e-30).log()

                M_mm = F_st[("m", "m")] - F_st[("m", "0")] - F_st[("0", "m")] + F_st[("0", "0")]
                M_mf = F_st[("m", "1")] - F_st[("m", "m")] - F_st[("0", "1")] + F_st[("0", "m")]
                M_fm = F_st[("1", "m")] - F_st[("m", "m")] - F_st[("1", "0")] + F_st[("m", "0")]
                M_ff = F_st[("1", "1")] - F_st[("1", "m")] - F_st[("m", "1")] + F_st[("m", "m")]

                full_mod = F_st[("1", "1")] - F_st[("0", "1")] - F_st[("1", "0")] + F_st[("0", "0")]
                id_err = float(((M_mm + M_mf + M_fm + M_ff) - full_mod).abs().max().item())
                if id_err > max_id_err:
                    max_id_err = id_err

                entries = [M_mm, M_mf, M_fm, M_ff]
                levels = [float((p11 * e).sum().item()) for e in entries]
                shapes = [e - lv for e, lv in zip(entries, levels)]
                fnorms = [float((p11 * s * s).sum().clamp_min(0.0).sqrt().item()) for s in shapes]
                gram = np.zeros((4, 4), dtype=np.float64)
                for u in range(4):
                    for v in range(u, 4):
                        g_uv = float((p11 * shapes[u] * shapes[v]).sum().item())
                        gram[u, v] = gram[v, u] = g_uv

                by_m[str(m)] = {
                    "levels": levels, "fnorms": fnorms, "gram": gram.tolist(),
                }

            pair_records.append({"d": d, "abs_d": abs(d), "rtype": rtype, "C0": C0, "Cd": Cd, "by_m": by_m})

    return {
        "target_id": rec["target_id"], "pos_group": rec["pos_group"],
        "max_identity_err": max_id_err, "cands_counts": cands_counts,
        "pairs": pair_records,
    }


def summarize_and_report(records, pilot_info, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    lags = [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]
    abs_ds = [1, 2, 3, 4, 5, 6]
    m_grid = ["3", "4"]
    n_boot = meta["n_bootstrap"]

    def _agg_slice(m_str, rtype_filter, key_fn, vals_keys):
        """Target-level mean across matching readouts, then 2000-resample target bootstrap."""
        out = {}
        for vk in vals_keys:
            per_t_lev = [[] for _ in range(4)]
            per_t_fn = [[] for _ in range(4)]
            per_t_dr = []
            per_t_gr = []
            for r in records:
                pts = [p["by_m"][m_str] for p in r["pairs"] if key_fn(p) == vk and (rtype_filter is None or p["rtype"] == rtype_filter)]
                if not pts:
                    continue
                lv = np.mean([x["levels"] for x in pts], axis=0)
                fn = np.mean([x["fnorms"] for x in pts], axis=0)
                gr = np.mean([x["gram"] for x in pts], axis=0)
                for e_i in range(4):
                    per_t_lev[e_i].append(float(lv[e_i]))
                    per_t_fn[e_i].append(float(fn[e_i]))
                denom = fn[1] + fn[2]
                if denom > 1e-12:
                    per_t_dr.append(float((fn[0] + fn[3]) / denom))
                per_t_gr.append(gr)
            out[str(vk)] = {
                "n_targets": len(per_t_gr),
                "levels": {ENTRY_NAMES[i]: bootstrap_ci(per_t_lev[i], n_boot, seed=10 + i) for i in range(4)},
                "fnorms": {ENTRY_NAMES[i]: bootstrap_ci(per_t_fn[i], n_boot, seed=20 + i) for i in range(4)},
                "diag_ratio": bootstrap_ci(per_t_dr, n_boot, seed=30),
                "gram_mean": (np.mean(per_t_gr, axis=0).tolist() if per_t_gr else np.zeros((4, 4)).tolist()),
            }
        return out

    results_by_m = {}
    for m_str in m_grid:
        results_by_m[m_str] = {}
        for rname, rfilt in (("all_readouts", None), ("adj_0", "adj_0"), ("adj_d", "adj_d")):
            results_by_m[m_str][rname] = {
                "by_lag": _agg_slice(m_str, rfilt, lambda p: p["d"], lags),
                "by_abs_d": _agg_slice(m_str, rfilt, lambda p: p["abs_d"], abs_ds),
            }

    # Explicit sanity check: M_mf and M_ff should be small at large |d| (5,6) for readouts adjacent to 0!
    a0_m3 = results_by_m["3"]["adj_0"]["by_abs_d"]
    mf_near = a0_m3["1"]["fnorms"]["M_mf"]["point"]
    ff_near = a0_m3["1"]["fnorms"]["M_ff"]["point"]
    mf_far = 0.5 * (a0_m3["5"]["fnorms"]["M_mf"]["point"] + a0_m3["6"]["fnorms"]["M_mf"]["point"])
    ff_far = 0.5 * (a0_m3["5"]["fnorms"]["M_ff"]["point"] + a0_m3["6"]["fnorms"]["M_ff"]["point"])
    mm_far = 0.5 * (a0_m3["5"]["fnorms"]["M_mm"]["point"] + a0_m3["6"]["fnorms"]["M_mm"]["point"])
    sanity_passed = (mf_far < 0.5 * mf_near) and (ff_far < 0.5 * ff_near)
    sanity_check = {
        "adj_0_m3_M_mf_absd1": mf_near, "adj_0_m3_M_mf_absd56": mf_far,
        "adj_0_m3_M_ff_absd1": ff_near, "adj_0_m3_M_ff_absd56": ff_far,
        "adj_0_m3_M_mm_absd56": mm_far,
        "passed": bool(sanity_passed),
        "flag": "OK (M_mf and M_ff decay strongly at large |d| for adj_0)" if sanity_passed else "WARNING: M_mf or M_ff did NOT drop below 0.5x near at |d|=5..6 for adj_0 — inspect implementation!",
    }

    all_cc = [c for r in records for c in r["cands_counts"]]
    summary = {
        "meta": meta, "pilot_info": pilot_info,
        "cands_remaining": {"mean": float(np.mean(all_cc)), "median": float(np.median(all_cc))},
        "max_identity_err": float(max(r["max_identity_err"] for r in records)),
        "sanity_check_adj0_far": sanity_check,
        "by_m": results_by_m,
    }

    # Figure: 2x2 Fisher norms vs |d| for adj_0 and adj_d + diagonal ratio (m=3)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    cols = {"M_mm": "#1f77b4", "M_mf": "#ff7f0e", "M_fm": "#2ca02c", "M_ff": "#d62728"}
    for ax, rname, title in ((axes[0], "adj_0", "Readouts adj to 0 (m=3)"), (axes[1], "adj_d", "Readouts adj to d (m=3)")):
        bd = results_by_m["3"][rname]["by_abs_d"]
        for ek in ENTRY_NAMES:
            ys = [bd[str(a)]["fnorms"][ek]["point"] for a in abs_ds]
            lo = [bd[str(a)]["fnorms"][ek]["ci_low"] for a in abs_ds]
            hi = [bd[str(a)]["fnorms"][ek]["ci_high"] for a in abs_ds]
            ax.plot(abs_ds, ys, "o-", color=cols[ek], label=ek)
            ax.fill_between(abs_ds, lo, hi, color=cols[ek], alpha=0.12)
        ax.set_title(title); ax.set_xlabel("|d|"); ax.set_ylabel("Fisher norm under p11")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)

    for rname, col, lbl in (("all_readouts", "#222", "All readouts"), ("adj_0", "#1f77b4", "Adj to 0"), ("adj_d", "#d62728", "Adj to d")):
        bd = results_by_m["3"][rname]["by_abs_d"]
        ys = [bd[str(a)]["diag_ratio"]["point"] for a in abs_ds]
        lo = [bd[str(a)]["diag_ratio"]["ci_low"] for a in abs_ds]
        hi = [bd[str(a)]["diag_ratio"]["ci_high"] for a in abs_ds]
        axes[2].plot(abs_ds, ys, "o-", color=col, label=lbl)
        axes[2].fill_between(abs_ds, lo, hi, color=col, alpha=0.12)
    axes[2].axhline(1.0, color="#555", ls=":", lw=1)
    axes[2].set_title("Diagonal ratio (|mm|+|ff|)/(|mf|+|fm|), m=3")
    axes[2].set_xlabel("|d|"); axes[2].set_ylabel("Diagonal ratio"); axes[2].grid(alpha=0.25); axes[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_coupling_matrix.png", dpi=150); plt.close(fig)

    # Report
    lines = [
        "# Experiment 3: `meaning_coupling`",
        "",
        "## Setup & Verification",
        f"- **Model & support `S`:** `bert-base-cased` (`fp16` passes, `float64` algebra); support `S` (`|S|=6000`) from `{meta['source_run']}/support_and_basis.pt`, softmax over `S` at masked readouts (identical to `semcor_factorial`).",
        f"- **Sample & runtime:** `N = {len(records)}` SemCor targets from Exp 1, `K = 16` (remaining after `q < 0.005`: mean={summary['cands_remaining']['mean']:.2f}, med={summary['cands_remaining']['median']:.1f}), 8 ordering-averaged joint draws for class building, exact ordering-averaged joint `q` over the candidate product, `m in {{3, 4}}`. Pilot: {pilot_info['n_pilot']} targets in {pilot_info['pilot_sec']:.1f}s; actual runtime = {meta['elapsed_seconds']/60:.1f} min.",
        f"- **Exact 4-term identity check:** max `|(M_mm+M_mf+M_fm+M_ff) - (F11-F01-F10+F00)|` = **`{summary['max_identity_err']:.3e}`** (threshold `< 1e-9`).",
        f"- **Sanity check (`adj_0` large `|d|`):** **{sanity_check['flag']}** — `M_mf`: `|d|=1` `{mf_near:.4f}` → `|d|=5..6` `{mf_far:.4f}`; `M_ff`: `|d|=1` `{ff_near:.4f}` → `|d|=5..6` `{ff_far:.4f}` (vs `M_mm` at `|d|=5..6` `{mm_far:.4f}`).",
        "",
        "![Coupling matrix](figures/fig1_coupling_matrix.png)",
        "",
        "## Results (`m = 3`, Folded by `|d|`, Target-Bootstrap 95% CIs)",
        "",
    ]
    for rname, rtitle in (("adj_0", "Readouts Adjacent to 0 (`adj_0`)"), ("adj_d", "Readouts Adjacent to d (`adj_d`)"), ("all_readouts", "All Readouts Pooled")):
        lines.append(f"### {rtitle} — Fisher Norms, Levels & Diagonal Ratio (`m = 3`)")
        lines.append("| `|d|` | `||M_mm||_F` [95% CI] | `||M_mf||_F` [95% CI] | `||M_fm||_F` [95% CI] | `||M_ff||_F` [95% CI] | Diag ratio [95% CI] | Levels `(mm/mf/fm/ff)` |")
        lines.append("|---|---|---|---|---|---|---|")
        bd = results_by_m["3"][rname]["by_abs_d"]
        for a in abs_ds:
            sa = str(a)
            fn = bd[sa]["fnorms"]; lv = bd[sa]["levels"]; dr = bd[sa]["diag_ratio"]
            lines.append(
                f"| {a} | {fn['M_mm']['point']:.4f} [{fn['M_mm']['ci_low']:.4f}, {fn['M_mm']['ci_high']:.4f}] "
                f"| {fn['M_mf']['point']:.4f} [{fn['M_mf']['ci_low']:.4f}, {fn['M_mf']['ci_high']:.4f}] "
                f"| {fn['M_fm']['point']:.4f} [{fn['M_fm']['ci_low']:.4f}, {fn['M_fm']['ci_high']:.4f}] "
                f"| {fn['M_ff']['point']:.4f} [{fn['M_ff']['ci_low']:.4f}, {fn['M_ff']['ci_high']:.4f}] "
                f"| {dr['point']:.3f} [{dr['ci_low']:.3f}, {dr['ci_high']:.3f}] "
                f"| {lv['M_mm']['point']:+.3f}/{lv['M_mf']['point']:+.3f}/{lv['M_fm']['point']:+.3f}/{lv['M_ff']['point']:+.3f} |"
            )
        lines.append("")

    # 4x4 Gram matrix summary at |d|=1 and |d|=4 for adj_0 (m=3)
    lines += ["### 4×4 Shape Gram Matrices (`adj_0`, `m = 3`, rows/cols = `M_mm, M_mf, M_fm, M_ff`)", ""]
    for a in (1, 4):
        gm = results_by_m["3"]["adj_0"]["by_abs_d"][str(a)]["gram_mean"]
        lines.append(f"- `|d| = {a}`: " + "; ".join(f"{ENTRY_NAMES[i]}={[round(x, 4) for x in gm[i]]}" for i in range(4)))
    lines += [
        "",
        "### Sensitivity to `m = 4` (`adj_0`, Fisher norms at `|d| = 1` vs `|d| = 4`)",
        f"- `|d| = 1`: " + ", ".join(f"{k}={results_by_m['4']['adj_0']['by_abs_d']['1']['fnorms'][k]['point']:.4f}" for k in ENTRY_NAMES)
        + f", diag_ratio={results_by_m['4']['adj_0']['by_abs_d']['1']['diag_ratio']['point']:.3f}.",
        f"- `|d| = 4`: " + ", ".join(f"{k}={results_by_m['4']['adj_0']['by_abs_d']['4']['fnorms'][k]['point']:.4f}" for k in ENTRY_NAMES)
        + f", diag_ratio={results_by_m['4']['adj_0']['by_abs_d']['4']['diag_ratio']['point']:.3f}.",
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/exp3_coupling_records.pt`",
        "- Full signed-lag, folded, and Gram JSON: `experiments/meaning_coupling/results.json`",
        "- Figure: `experiments/meaning_coupling/figures/fig1_coupling_matrix.png`",
    ]
    atomic_json_save(summary, report_dir / "results.json")
    (report_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main(cfg):
    if check_stop_sentinel(Path(__file__).resolve().parents[2]):
        print("[EXP3] STOP sentinel detected (experiments/STOP); exiting immediately.", flush=True)
        return 0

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

    # Load Experiment 1's SemCor targets
    exp1_ptr = json.loads(absolute(cfg.paths.exp1_latest).read_text())
    exp1_art = torch.load(exp1_ptr["artefact"], map_location="cpu", weights_only=False)
    targets = list(exp1_art["targets"])
    print(f"[EXP3] Loaded {len(targets)} SemCor targets from Exp 1 ({exp1_ptr['artefact']})", flush=True)

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)
    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)

    ec = cfg.exp3
    n_pilot = min(int(ec.pilot_targets), len(targets))
    rng_np = np.random.default_rng(int(cfg.seed) + 303)
    records = []
    tp = time.monotonic()
    for i in range(n_pilot):
        records.append(evaluate_target_coupling(targets[i], bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, cfg, rng_np))
    dt_p = time.monotonic() - tp
    sec_per = dt_p / max(1, n_pilot)
    allow_sec = float(ec.budget_hours) * 3600.0
    n_target = min(len(targets), int(ec.max_targets), max(n_pilot, int(allow_sec / max(1e-6, sec_per))))
    pilot_info = {
        "n_pilot": n_pilot, "pilot_sec": float(dt_p), "sec_per_target": float(sec_per),
        "projected_max_min": float(sec_per * min(len(targets), int(ec.max_targets)) / 60.0), "chosen_N": n_target,
    }
    print(f"[EXP3 PILOT] {n_pilot} targets in {dt_p:.1f}s ({sec_per:.2f}s/t) -> chosen N={n_target} (ETA ~{sec_per*(n_target-n_pilot)/60:.1f}m)", flush=True)

    t_loop = time.monotonic()
    for i in range(n_pilot, n_target):
        records.append(evaluate_target_coupling(targets[i], bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, cfg, rng_np))
        if (i + 1) % 20 == 0:
            el = time.monotonic() - t_loop
            eta = (n_target - i - 1) / max(1e-6, (i + 1 - n_pilot) / max(1e-6, el)) / 60.0
            print(f"[EXP3] {i+1}/{n_target} ({el/60:.1f}m, ETA {eta:.1f}m)", flush=True)

    elapsed = float(time.monotonic() - t0)
    art_path = tracking.path / "exp3_coupling_records.pt"
    atomic_torch_save({"records": records}, art_path)

    meta = {
        "source_run": str(source_run), "forge_dir": str(tracking.path),
        "elapsed_seconds": elapsed, "n_bootstrap": int(ec.n_bootstrap),
    }
    summary = summarize_and_report(records, pilot_info, meta, report_dir)
    print(f"[EXP3 DONE] Report written to {report_dir / 'report.md'} in {elapsed/60:.1f}m.", flush=True)
    tracking.finish({
        "N": n_target, "elapsed_sec": elapsed,
        "max_identity_err": summary["max_identity_err"],
        "sanity_passed": summary["sanity_check_adj0_far"]["passed"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.meaning_coupling",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
