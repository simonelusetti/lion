"""Figures and plain-language report with both-readout verdict table for marginal_expansion."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _verdict_for_readout(m1, m2, m4, m5, ro):
    """Compute Pass / Fail / Unclear statuses for one readout using prompt guidance thresholds."""
    # M1: cosine(K=64, K=128) >= 0.9 and split-half cosine clearly positive
    c64 = m1["convergence_vs_k128"][ro]["64"]["overall_fcos"]
    sh = m1["split_half_noise_floor"][ro]["overall_fcos"]
    if c64 >= 0.90 and sh >= 0.50:
        v_m1 = "Pass"
    elif c64 >= 0.80 and sh >= 0.30:
        v_m1 = "Unclear"
    else:
        v_m1 = "Fail"

    # M2 (go/no-go): R2 <= 0.2 and clearly below R1
    r1 = m2[ro]["overall"]["R1_F"]["mean"]
    r2 = m2[ro]["overall"]["R2_F"]["mean"]
    r2_med = m2[ro]["overall"]["R2_F"]["median"]
    if r2 <= 0.20 and r2 < 0.7 * r1:
        v_m2 = "Pass"
    elif (r2 <= 0.35 or r2_med <= 0.20) and r2 < r1:
        v_m2 = "Unclear"
    else:
        v_m2 = "Fail"

    # M4: cosine >= 0.8
    m4_c = m4[ro]["overall_fcos_mean"]
    m4_med = m4[ro]["overall_fcos_median"]
    if m4_c >= 0.80:
        v_m4 = "Pass"
    elif m4_c >= 0.65 or m4_med >= 0.80:
        v_m4 = "Unclear"
    else:
        v_m4 = "Fail"

    # M5: content-focal positive-shift form_variant falls with |d| and diff_lemma rises
    cb = m5[ro]["by_stratum"]["content"]["by_lag"]
    near_lags = ("-2", "-1", "1", "2")
    far_lags = ("-6", "-5", "-4", "4", "5", "6")
    fv_near = float(np.mean([cb[l]["pos"]["form_variant"] for l in near_lags]))
    fv_far = float(np.mean([cb[l]["pos"]["form_variant"] for l in far_lags]))
    dl_near = float(np.mean([cb[l]["pos"]["diff_lemma_same_pos"] + cb[l]["pos"]["diff_lemma_diff_pos"] for l in near_lags]))
    dl_far = float(np.mean([cb[l]["pos"]["diff_lemma_same_pos"] + cb[l]["pos"]["diff_lemma_diff_pos"] for l in far_lags]))
    fv_drop = fv_near - fv_far
    dl_rise = dl_far - dl_near
    if fv_drop >= 0.03 and dl_rise >= 0.03:
        v_m5 = "Pass"
    elif fv_drop > 0.0 and dl_rise > 0.0:
        v_m5 = "Unclear"
    else:
        v_m5 = "Fail"

    return {
        "m1": (v_m1, c64, sh),
        "m2": (v_m2, r1, r2, r2_med),
        "m4": (v_m4, m4_c, m4_med),
        "m5": (v_m5, fv_near, fv_far, dl_near, dl_far),
    }


def make_figures(m1, m2, m3, m4, m5, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    abs_d = [1, 2, 3, 4, 5, 6]
    lags = m3["lags"]
    x_l = np.arange(len(lags))

    # Fig 1: M1 K-convergence, split-half noise floor, and KL unique info
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ro, ls, mk in (("off_focal", "-", "o"), ("masked_focal", "--", "s")):
        for kv, col in (("16", "#888"), ("32", "#1f77b4"), ("64", "#d62728")):
            ys = [m1["convergence_vs_k128"][ro][kv]["by_abs_d"][str(a)]["fcos"] for a in abs_d]
            axes[0].plot(abs_d, ys, linestyle=ls, marker=mk, color=col, ms=4,
                         label=f"{'off' if ro == 'off_focal' else 'msk'} K={kv}")
    axes[0].axhline(0.90, color="#222", ls=":", lw=1)
    axes[0].set_title("M1: Fisher cos(U_d(K), U_d(128))")
    axes[0].set_xlabel("|d|"); axes[0].set_ylabel("Fisher cosine")
    axes[0].set_ylim(0.0, 1.02); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7, ncol=2)

    for ro, col, lbl in (("off_focal", "#1f77b4", "off-focal"), ("masked_focal", "#ff7f0e", "masked-focal")):
        ys = [m1["split_half_noise_floor"][ro]["by_abs_d"][str(a)]["fcos"] for a in abs_d]
        axes[1].plot(abs_d, ys, "o-", color=col, label=lbl)
    axes[1].set_title("M1: Split-half noise floor (K=64 halves)")
    axes[1].set_xlabel("|d|"); axes[1].set_ylabel("Fisher cosine (half A vs half B)")
    axes[1].set_ylim(0.0, 1.02); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)

    for ro, col, lbl in (("off_focal", "#1f77b4", "off-focal"), ("masked_focal", "#ff7f0e", "masked-focal")):
        ym = [m1["kl_unique_info"][ro]["by_lag"][str(d)]["mean"] for d in lags]
        ymd = [m1["kl_unique_info"][ro]["by_lag"][str(d)]["median"] for d in lags]
        axes[2].plot(x_l, ym, "o-", color=col, label=f"{lbl} mean")
        axes[2].plot(x_l, ymd, "s--", color=col, alpha=0.65, ms=4, label=f"{lbl} median")
    axes[2].set_xticks(x_l); axes[2].set_xticklabels([f"{d:+d}" for d in lags], fontsize=8)
    axes[2].set_title("M1: Unique info KL(p_all || p_-d)")
    axes[2].set_xlabel("Lag d"); axes[2].set_ylabel("KL (nats)")
    axes[2].set_yscale("log"); axes[2].grid(alpha=0.25); axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_m1_convergence_kl.png", dpi=150)
    plt.close(fig)

    # Fig 2: M2 Order-1 vs Order-2 sufficiency (R_F mean & median)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    groups = ["within_pm3", "near_and_far", "overall"]
    g_lbls = ["Within +/-3", "Near & Far", "Overall"]
    xg = np.arange(len(groups))
    w = 0.2
    for ax, stat in zip(axes, ("mean", "median")):
        for idx_b, (ro, ord_k, col, lbl) in enumerate((
            ("off_focal", "R1_F", "#aec7e8", "off-focal Ord-1"),
            ("off_focal", "R2_F", "#1f77b4", "off-focal Ord-2"),
            ("masked_focal", "R1_F", "#ffbb78", "masked-focal Ord-1"),
            ("masked_focal", "R2_F", "#d62728", "masked-focal Ord-2"),
        )):
            vals = [m2[ro][g][ord_k][stat] for g in groups]
            ax.bar(xg + (idx_b - 1.5) * w, vals, w, color=col, label=lbl)
        ax.axhline(0.20, color="#222", ls=":", lw=1.1, label="Guidance R=0.2")
        ax.set_xticks(xg); ax.set_xticklabels(g_lbls)
        ax.set_ylabel("Relative squared Fisher residual R")
        ax.set_title(f"M2: Order-2 sufficiency ({stat})")
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_m2_sufficiency.png", dpi=150)
    plt.close(fig)

    # Fig 3: M3 12x12 interaction heatmaps (both readouts) + by-gap curve
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.2))
    lag_lbls = [f"{d:+d}" for d in lags]
    for row_i, (ro, rtitle) in enumerate((("off_focal", "Off-focal"), ("masked_focal", "Masked-focal"))):
        rmat = np.asarray(m3[ro]["rel_size_fisher_12x12"])
        dmat = np.asarray(m3[ro]["redundancy_frac_12x12"])
        np.fill_diagonal(rmat, np.nan)
        np.fill_diagonal(dmat, np.nan)

        im0 = axes[row_i, 0].imshow(rmat, cmap="viridis", vmin=0.0, vmax=max(0.5, float(np.nanmax(rmat))))
        axes[row_i, 0].set_title(f"M3 ({rtitle}): ||I_dd'||_F / (||U_d||_F + ||U_d'||_F)")
        axes[row_i, 0].set_xticks(x_l); axes[row_i, 0].set_xticklabels(lag_lbls, fontsize=7)
        axes[row_i, 0].set_yticks(x_l); axes[row_i, 0].set_yticklabels(lag_lbls, fontsize=7)
        fig.colorbar(im0, ax=axes[row_i, 0], fraction=0.046, pad=0.04)

        im1 = axes[row_i, 1].imshow(dmat, cmap="RdBu_r", vmin=0.0, vmax=1.0)
        axes[row_i, 1].set_title(f"M3 ({rtitle}): P(<I_dd', U_d+U_d'>_F > 0) [Redundancy]")
        axes[row_i, 1].set_xticks(x_l); axes[row_i, 1].set_xticklabels(lag_lbls, fontsize=7)
        axes[row_i, 1].set_yticks(x_l); axes[row_i, 1].set_yticklabels(lag_lbls, fontsize=7)
        fig.colorbar(im1, ax=axes[row_i, 1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_m3_interactions.png", dpi=150)
    plt.close(fig)

    # Fig 4: M4 stability + M5 content-focal positive-shift category shares
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    nl = m4["near_lags"]
    xn = np.arange(len(nl))
    for ro, col, lbl in (("off_focal", "#1f77b4", "off-focal"), ("masked_focal", "#ff7f0e", "masked-focal")):
        ys = [m4[ro]["by_lag"][str(d)]["fcos_mean"] for d in nl]
        axes[0].plot(xn, ys, "o-", color=col, label=lbl)
    axes[0].axhline(0.80, color="#222", ls=":", lw=1)
    axes[0].set_xticks(xn); axes[0].set_xticklabels([f"{d:+d}" for d in nl])
    axes[0].set_title("M4: Stability of U_d (1 far-word swap)")
    axes[0].set_xlabel("Near lag d"); axes[0].set_ylabel("Fisher cosine")
    axes[0].set_ylim(0.0, 1.02); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

    for ax, ro, rtitle in ((axes[1], "off_focal", "M5 Off-focal (content, +dp)"),
                           (axes[2], "masked_focal", "M5 Masked-focal (content, +dp)")):
        cb = m5[ro]["by_stratum"]["content"]["by_lag"]
        for cname, col, lbl in (
            ("form_variant", "#d62728", "Form variant"),
            ("diff_lemma_same_pos", "#1f77b4", "Diff lemma, same POS"),
            ("diff_lemma_diff_pos", "#2ca02c", "Diff lemma, diff POS"),
            ("unknown", "#7f7f7f", "Unknown"),
        ):
            ys = [cb[str(d)]["pos"][cname] for d in lags]
            ax.plot(x_l, ys, "o-", color=col, ms=4, label=lbl)
        ax.set_xticks(x_l); ax.set_xticklabels([f"{d:+d}" for d in lags], fontsize=7)
        ax.set_title(rtitle); ax.set_xlabel("Lag d"); ax.set_ylabel("Share of +dp")
        ax.set_ylim(0.0, 1.0); ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_m4_m5.png", dpi=150)
    plt.close(fig)


def write_report(m1, m2, m3, m4, m5, meta, report_path):
    v_off = _verdict_for_readout(m1, m2, m4, m5, "off_focal")
    v_msk = _verdict_for_readout(m1, m2, m4, m5, "masked_focal")

    # Decide which readout is better behaved across M1, M2, M4 (lower R2, higher M1 cos & M4 stability)
    score_off = (v_off["m1"][1] - m2["off_focal"]["overall"]["R2_F"]["mean"] + v_off["m4"][1])
    score_msk = (v_msk["m1"][1] - m2["masked_focal"]["overall"]["R2_F"]["mean"] + v_msk["m4"][1])
    better_ro = "masked-focal" if score_msk > score_off else "off-focal"

    lags = m3["lags"]
    sk = m1["window_skip_stats"]

    lines = [
        "# Marginalised Context-Removal Expansion (`marginal_expansion`)",
        "",
        "## Setup & Removal Operator Coverage",
        f"- **Model & precision:** `bert-base-cased`, `fp16` forward passes, `float64` probability/log-prob algebra; shared support $|S| = {meta['support_size']}$ from `{meta['source_run']}`.",
        f"- **Focal sample:** {m1['n_focals_all']} focals ({meta['strata_counts']}), exact same seed & sentence filter as `interaction_expansion`.",
        f"- **Readouts reported everywhere:** PRIMARY **off-focal** (focal visible, own logit dropped) and SECONDARY **masked-focal** (focal slot `[MASK]`, all context words filled).",
        f"- **Window-word skipping:** {sk['skipped_multi_wp']}/{sk['total_slots'] - sk['skipped_oob']} in-bounds window slots skipped as multi-WordPiece ({sk['multi_wp_skip_frac_in_bounds']*100:.2f}%); {sk['skipped_oob']} out-of-bounds slots (at `|d| in {{5, 6}}`). All candidates restricted to single-WordPiece non-special tokens.",
        f"- **Proposal mass covered (`q`):** singles top-64+orig mean={m1['q_mass_top64_mean']:.4f} (median={m1['q_mass_top64_median']:.4f}); pairs 16×16 mean={m3['pair_covered_mass_mean']:.4f} (median={m3['pair_covered_mass_median']:.4f}); triples 8×8×8 mean={m2['triple_covered_mass_mean']:.4f} (median={m2['triple_covered_mass_median']:.4f}).",
        f"- **Total runtime:** {meta['total_seconds'] / 60:.2f} min.",
        "",
        "## Verdict Table (Both Readouts)",
        "",
        "| Module | Off-focal (Primary) | Off-focal Deciding Numbers | Masked-focal (Secondary) | Masked-focal Deciding Numbers |",
        "|---|---|---|---|---|",
        f"| **M1** Converged & above noise (`cos(64,128) >= 0.9`) | **{v_off['m1'][0]}** | cos(64,128)={v_off['m1'][1]:.4f}, split-half={v_off['m1'][2]:.4f} | **{v_msk['m1'][0]}** | cos(64,128)={v_msk['m1'][1]:.4f}, split-half={v_msk['m1'][2]:.4f} |",
        f"| **M2** Order-2 suffices (**go/no-go**, `R_2 <= 0.2`) | **{v_off['m2'][0]}** | R1={v_off['m2'][1]:.4f}, R2={v_off['m2'][2]:.4f} (med {v_off['m2'][3]:.4f}) | **{v_msk['m2'][0]}** | R1={v_msk['m2'][1]:.4f}, R2={v_msk['m2'][2]:.4f} (med {v_msk['m2'][3]:.4f}) |",
        f"| **M3** Interaction structure (descriptive) | *See M3* | near×near rel={m3['off_focal']['by_block']['near_x_near']['rel_mean']:.3f}, far×far={m3['off_focal']['by_block']['far_x_far']['rel_mean']:.3f} | *See M3* | near×near rel={m3['masked_focal']['by_block']['near_x_near']['rel_mean']:.3f}, far×far={m3['masked_focal']['by_block']['far_x_far']['rel_mean']:.3f} |",
        f"| **M4** `U_d` stable (`cos >= 0.8`) | **{v_off['m4'][0]}** | cos={v_off['m4'][1]:.4f} (med {v_off['m4'][2]:.4f}) | **{v_msk['m4'][0]}** | cos={v_msk['m4'][1]:.4f} (med {v_msk['m4'][2]:.4f}) |",
        f"| **M5** Near/far form→lemma shift (content `+dp`) | **{v_off['m5'][0]}** | form {v_off['m5'][1]:.3f}→{v_off['m5'][2]:.3f}, diff-lem {v_off['m5'][3]:.3f}→{v_off['m5'][4]:.3f} | **{v_msk['m5'][0]}** | form {v_msk['m5'][1]:.3f}→{v_msk['m5'][2]:.3f}, diff-lem {v_msk['m5'][3]:.3f}→{v_msk['m5'][4]:.3f} |",
        "",
        f"**Better-behaved readout:** **{better_ro}** (composite M1 convergence + M4 stability − M2 residual: off-focal {score_off:.3f} vs masked-focal {score_msk:.3f}).",
        "",
        "## M1 — Convergence & Noise Floor",
        "![M1 convergence and KL](figures/fig1_m1_convergence_kl.png)",
        "",
        "| Readout | K=16 cos (norm rat / Eucl cos) | K=32 cos (norm rat / Eucl cos) | K=64 cos (norm rat / Eucl cos) | Split-half cos (norm rat) |",
        "|---|---|---|---|---|",
    ]
    for ro, lbl in (("off_focal", "Off-focal"), ("masked_focal", "Masked-focal")):
        c = m1["convergence_vs_k128"][ro]
        sh = m1["split_half_noise_floor"][ro]
        lines.append(
            f"| {lbl} | {c['16']['overall_fcos']:.4f} ({c['16']['overall_fnrat']:.3f} / {c['16']['overall_ecos']:.3f}) "
            f"| {c['32']['overall_fcos']:.4f} ({c['32']['overall_fnrat']:.3f} / {c['32']['overall_ecos']:.3f}) "
            f"| {c['64']['overall_fcos']:.4f} ({c['64']['overall_fnrat']:.3f} / {c['64']['overall_ecos']:.3f}) "
            f"| {sh['overall_fcos']:.4f} ({sh['overall_fnrat']:.3f}) |"
        )

    lines += [
        "",
        "Per-`|d|` K=64 vs K=128 Fisher cosine and split-half cosine:",
        "",
        "| `|d|` | Off K=64 cos | Off split-half | Msk K=64 cos | Msk split-half |",
        "|---|---|---|---|---|",
    ]
    for a in range(1, 7):
        sa = str(a)
        lines.append(
            f"| {a} | {m1['convergence_vs_k128']['off_focal']['64']['by_abs_d'][sa]['fcos']:.4f} "
            f"| {m1['split_half_noise_floor']['off_focal']['by_abs_d'][sa]['fcos']:.4f} "
            f"| {m1['convergence_vs_k128']['masked_focal']['64']['by_abs_d'][sa]['fcos']:.4f} "
            f"| {m1['split_half_noise_floor']['masked_focal']['by_abs_d'][sa]['fcos']:.4f} |"
        )

    lines += [
        "",
        "Unique information `KL(p_all || p_{-d})` (nats) by signed lag and stratum:",
        "",
        "| Lag | Off mean (med / p90) | Msk mean (med / p90) |",
        "|---|---|---|",
    ]
    for d in lags:
        sd = str(d)
        ko = m1["kl_unique_info"]["off_focal"]["by_lag"][sd]
        km = m1["kl_unique_info"]["masked_focal"]["by_lag"][sd]
        lines.append(f"| `{d:+d}` | {ko['mean']:.4f} ({ko['median']:.4f} / {ko['p90']:.4f}) | {km['mean']:.4f} ({km['median']:.4f} / {km['p90']:.4f}) |")

    lines += [
        "",
        "By stratum (mean / median nats): "
        + ", ".join(
            f"{st}: off {m1['kl_unique_info']['off_focal']['by_stratum'][st]['mean']:.4f}/{m1['kl_unique_info']['off_focal']['by_stratum'][st]['median']:.4f}, "
            f"msk {m1['kl_unique_info']['masked_focal']['by_stratum'][st]['mean']:.4f}/{m1['kl_unique_info']['masked_focal']['by_stratum'][st]['median']:.4f}"
            for st in ("function", "content", "proper")
        ) + ".",
        "",
        "## M2 — Order-2 Sufficiency (Go/No-Go)",
        "![M2 sufficiency](figures/fig2_m2_sufficiency.png)",
        "",
        f"Evaluated on {m2['n_triples']} triples (100 within `±3`, 100 spanning near & far):",
        "",
        "| Readout | Slice | Order-1 `R_F` mean (med) | Order-2 `R_F` mean (med) | 3rd-order `||r||_F / ||D||_F` mean (med) | Order-1 `R_E` mean | Order-2 `R_E` mean |",
        "|---|---|---|---|---|---|---|",
    ]
    for ro, lbl in (("off_focal", "Off-focal"), ("masked_focal", "Masked-focal")):
        for grp, glbl in (("within_pm3", "Within ±3"), ("near_and_far", "Near & Far"), ("overall", "**Overall**")):
            g = m2[ro][grp]
            lines.append(
                f"| {lbl} | {glbl} | {g['R1_F']['mean']:.4f} ({g['R1_F']['median']:.4f}) "
                f"| {g['R2_F']['mean']:.4f} ({g['R2_F']['median']:.4f}) "
                f"| {g['ord3_rel_F']['mean']:.4f} ({g['ord3_rel_F']['median']:.4f}) "
                f"| {g['R1_E']['mean']:.4f} | {g['R2_E']['mean']:.4f} |"
            )

    lines += [
        "",
        "## M3 — Pairwise Interactions vs Distance",
        "![M3 interactions](figures/fig3_m3_interactions.png)",
        "",
        f"Computed across {m3['n_focals']} focals × all 66 lag pairs (`±1..±6`). Block summary (`near = |d|<=2`, `far = |d|>=4`):",
        "",
        "| Block | Off rel-size `||I||_F/(||U_d||_F+||U_d'||_F)` | Off redundancy frac | Msk rel-size | Msk redundancy frac |",
        "|---|---|---|---|---|",
    ]
    for blk, blbl in (("near_x_near", "Near × Near"), ("near_x_far", "Near × Far"), ("far_x_far", "Far × Far")):
        bo = m3["off_focal"]["by_block"][blk]
        bm = m3["masked_focal"]["by_block"][blk]
        lines.append(f"| {blbl} | {bo['rel_mean']:.4f} | {bo['red_mean']:.4f} | {bm['rel_mean']:.4f} | {bm['red_mean']:.4f} |")

    lines += [
        "",
        "By distance gap `|d - d'|`:",
        "",
        "| Gap | Off rel-size | Off redundancy | Msk rel-size | Msk redundancy |",
        "|---|---|---|---|---|",
    ]
    for g_str, gv_o in m3["off_focal"]["by_gap"].items():
        gv_m = m3["masked_focal"]["by_gap"][g_str]
        lines.append(f"| {g_str} | {gv_o['rel_mean']:.4f} | {gv_o['red_mean']:.4f} | {gv_m['rel_mean']:.4f} | {gv_m['red_mean']:.4f} |")

    lines += [
        "",
        "## M4 — Stability of `U_d` Under a Single Far-Word Replacement",
        "![M4 and M5](figures/fig4_m4_m5.png)",
        "",
        f"Tested on {m4['n_focals']} focals (`|d| <= 3`, replacing one single-WP word at `|d| >= 5`, opposite side preferred):",
        "",
        "| Readout | Overall Fisher cos mean (med) | Overall norm ratio mean (med) | Overall Euclidean cos |",
        "|---|---|---|---|",
    ]
    for ro, lbl in (("off_focal", "Off-focal"), ("masked_focal", "Masked-focal")):
        d = m4[ro]
        lines.append(
            f"| {lbl} | {d['overall_fcos_mean']:.4f} ({d['overall_fcos_median']:.4f}) "
            f"| {d['overall_fnrat_mean']:.4f} ({d['overall_fnrat_median']:.4f}) | {d['overall_ecos_mean']:.4f} |"
        )

    lines += [
        "",
        "Per near lag (Fisher cosine mean): "
        + ", ".join(
            f"`{d:+d}`: off {m4['off_focal']['by_lag'][str(d)]['fcos_mean']:.3f} / msk {m4['masked_focal']['by_lag'][str(d)]['fcos_mean']:.3f}"
            for d in m4["near_lags"]
        ) + ".",
        "",
        "## M5 — What `U_d` Moves (Linearized Shifts `dp` by Category)",
        "",
        "Content-focal positive-shift (`+dp`) and negative-shift (`-dp`) shares across signed lags (with `p_all` baseline and random-other-focal `+dp` baseline):",
        "",
    ]
    for ro, lbl in (("off_focal", "Off-focal"), ("masked_focal", "Masked-focal")):
        cs = m5[ro]["by_stratum"]["content"]
        pb = cs["p_all_baseline"]
        lines.append(f"### {lbl} (content focals, n={cs['n']})")
        lines.append(
            f"`p_all` baseline: form={pb['form_variant']:.3f}, diff-lem/same-POS={pb['diff_lemma_same_pos']:.3f}, "
            f"diff-lem/diff-POS={pb['diff_lemma_diff_pos']:.3f}, unknown={pb['unknown']:.3f}."
        )
        lines.append("")
        lines.append("| Lag | `+dp` Form | `+dp` SamePOS | `+dp` DiffPOS | `-dp` Form | `-dp` SamePOS | Rand-other `+dp` Form |")
        lines.append("|---|---|---|---|---|---|---|")
        for d in lags:
            ld = cs["by_lag"][str(d)]
            lines.append(
                f"| `{d:+d}` | {ld['pos']['form_variant']:.3f} | {ld['pos']['diff_lemma_same_pos']:.3f} | {ld['pos']['diff_lemma_diff_pos']:.3f} "
                f"| {ld['neg']['form_variant']:.3f} | {ld['neg']['diff_lemma_same_pos']:.3f} | {ld['rand_other_pos']['form_variant']:.3f} |"
            )
        lines.append("")

    lines += [
        "Overall (`all strata`) near (`|d|<=2`) vs far (`|d|>=4`) `+dp` form-variant share: "
        + ", ".join(
            f"{lbl}: near={np.mean([m5[ro]['overall']['by_lag'][l]['pos']['form_variant'] for l in ('-2', '-1', '1', '2')]):.3f} "
            f"vs far={np.mean([m5[ro]['overall']['by_lag'][l]['pos']['form_variant'] for l in ('-6', '-5', '-4', '4', '5', '6')]):.3f}"
            for ro, lbl in (("off_focal", "off-focal"), ("masked_focal", "masked-focal"))
        ) + ".",
        "",
        "## Persisted Artefacts (Forge Store)",
        f"- Forge run directory: `{meta['forge_dir']}`",
        f"  - `{meta['forge_dir']}/U_singles.pt` — `p_all`, `ell_all`, and `U_d` (`K=64+orig`, all 1,000 focals × 12 lags × both readouts, fp16).",
        f"  - `{meta['forge_dir']}/I_pairs_300.pt` — pairwise interactions `I_dd'` (300 focals × 66 pairs × both readouts, fp16).",
        f"  - `{meta['forge_dir']}/triples_200.pt` — triple `D(abc)` and order-2 residuals `D(abc) - pred2` (200 triples × both readouts, fp16).",
        "- Per-module JSON summaries saved in `experiments/marginal_expansion/` (`moduleM1_convergence.json` … `moduleM5_categories.json`).",
    ]

    Path(report_path).write_text("\n".join(lines) + "\n")
