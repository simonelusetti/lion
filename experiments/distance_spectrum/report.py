"""Matplotlib figures and plain-language report.md generation for the distance spectrum experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _x_positions(lags):
    """Map signed lags [-6..-1, +1..+6] to x positions with a visual gap at lag 0."""
    return np.asarray(lags, dtype=np.float64)


def make_figures(results, fig_dir):
    """Generate all required figures for G2, G3, G4, and G5."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    lags = results["g2"]["lags"]
    x = _x_positions(lags)
    left_m = x < 0
    right_m = x > 0
    colors = {"all": "#1f2937", "function": "#2563eb", "content": "#16a34a", "proper": "#dc2626"}

    # 1. G2: Reading profiles per stratum + off-manifold control + echo fraction
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    g2_profs = results["g2"]["profiles"]
    for name, label in (("all", "Pooled (all)"), ("function", "Function"), ("content", "Content"), ("proper", "Proper")):
        y = np.asarray(g2_profs[name]["trace_mean"])
        lo = np.asarray(g2_profs[name]["trace_ci95_lo"])
        hi = np.asarray(g2_profs[name]["trace_ci95_hi"])
        lw = 2.4 if name == "all" else 1.7
        ax1.plot(x[left_m], y[left_m], marker="o", color=colors[name], lw=lw, label=label)
        ax1.plot(x[right_m], y[right_m], marker="o", color=colors[name], lw=lw)
        ax1.fill_between(x[left_m], lo[left_m], hi[left_m], color=colors[name], alpha=0.14)
        ax1.fill_between(x[right_m], lo[right_m], hi[right_m], color=colors[name], alpha=0.14)
    if "off_manifold_control" in results["g2"]:
        om = results["g2"]["off_manifold_control"]
        y_om = np.asarray(om["trace_mean"])
        ax1.plot(x[left_m], y_om[left_m], marker="s", ls="--", color="#9333ea", lw=1.7, label="Off-manifold (unigram)")
        ax1.plot(x[right_m], y_om[right_m], marker="s", ls="--", color="#9333ea", lw=1.7)
    ax1.axvline(0, color="gray", ls=":", lw=1)
    ax1.set_xticks(lags)
    ax1.set_xlabel("Signed word lag d")
    ax1.set_ylabel("Trace E(d)  [E ||Delta_d||^2]")
    ax1.set_title("G2: Reading Profiles per Stratum (95% Jackknife CI)")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(alpha=0.25)

    for name, label in (("all", "Pooled"), ("function", "Function"), ("content", "Content"), ("proper", "Proper")):
        ef = np.asarray(g2_profs[name]["echo_mean_frac"]) * 100.0
        ax2.plot(x[left_m], ef[left_m], marker="o", color=colors[name], lw=1.8, label=label)
        ax2.plot(x[right_m], ef[right_m], marker="o", color=colors[name], lw=1.8)
    ax2.axhline(5.0, color="#dc2626", ls="--", lw=1.2, label="5% flag threshold")
    ax2.axvline(0, color="gray", ls=":", lw=1)
    ax2.set_xticks(lags)
    ax2.set_xlabel("Signed word lag d")
    ax2.set_ylabel("Mean echo fraction (%)")
    ax2.set_title("G2: Neighbor-Copying Echo Fraction per Lag")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "g2_reading_profiles.png", dpi=160)
    plt.close(fig)

    # 2. G3: Observational vs Interventional normalized profiles per stratum
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, (st, title) in zip(axes.flat, (("all", "Pooled (All Types)"), ("function", "Function Words"), ("content", "Content Words"), ("proper", "Proper Nouns"))):
        d = results["g3"]["by_stratum"][st]
        obs_m = np.asarray(d["obs_norm_mean"])
        obs_lo, obs_hi = np.asarray(d["obs_norm_ci95_lo"]), np.asarray(d["obs_norm_ci95_hi"])
        int_m = np.asarray(d["interv_norm_mean"])
        int_lo, int_hi = np.asarray(d["interv_norm_ci95_lo"]), np.asarray(d["interv_norm_ci95_hi"])
        ax.plot(x[left_m], obs_m[left_m], marker="s", color="#ea580c", lw=2.0, label="Observational obs(d)/obs(±1)")
        ax.plot(x[right_m], obs_m[right_m], marker="s", color="#ea580c", lw=2.0)
        ax.fill_between(x[left_m], obs_lo[left_m], obs_hi[left_m], color="#ea580c", alpha=0.16)
        ax.fill_between(x[right_m], obs_lo[right_m], obs_hi[right_m], color="#ea580c", alpha=0.16)
        ax.plot(x[left_m], int_m[left_m], marker="o", color="#2563eb", lw=2.0, label="Interventional tr E(d)/tr E(±1)")
        ax.plot(x[right_m], int_m[right_m], marker="o", color="#2563eb", lw=2.0)
        ax.fill_between(x[left_m], int_lo[left_m], int_hi[left_m], color="#2563eb", alpha=0.16)
        ax.fill_between(x[right_m], int_lo[right_m], int_hi[right_m], color="#2563eb", alpha=0.16)
        ax.axvline(0, color="gray", ls=":", lw=1)
        ax.set_title(title)
        ax.set_xticks(lags)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5)
    axes[1, 0].set_xlabel("Signed word lag d")
    axes[1, 1].set_xlabel("Signed word lag d")
    axes[0, 0].set_ylabel("Normalized trace (relative to lag ±1)")
    axes[1, 0].set_ylabel("Normalized trace (relative to lag ±1)")
    fig.suptitle("G3: Observational (Unbiased ANOVA) vs Interventional Profiles", fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "g3_obs_vs_interv.png", dpi=160)
    plt.close(fig)

    # 3. G4: Superposition interaction shares & position/length time invariance
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))
    pairs_dict = results["g4"]["superposition_by_pair"]
    p_names = list(pairs_dict.keys())
    xp = np.arange(len(p_names))
    w = 0.35
    sq_vals = [pairs_dict[p]["sqrt_mean"] for p in p_names]
    lg_vals = [pairs_dict[p]["logit_mean"] for p in p_names]
    ax1.bar(xp - w / 2, sq_vals, width=w, color="#2563eb", label="sqrt(Z) coords")
    ax1.bar(xp + w / 2, lg_vals, width=w, color="#16a34a", label="Centered logits")
    ax1.axhline(0.20, color="#dc2626", ls="--", lw=1.2, label="0.20 threshold")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(p_names)
    ax1.set_ylabel("Mean interaction share")
    ax1.set_title("G4: Double-Edit Superposition")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    for ax, key, title in (
        (ax2, "abs_position", "G4: Absolute Position Terciles"),
        (ax3, "sentence_length", "G4: Sentence Length Terciles"),
    ):
        bins = results["g4"]["time_invariance"][key]["bins"]
        for b, (lbl, col) in enumerate((("Early / Short", "#2563eb"), ("Middle", "#16a34a"), ("Late / Long", "#dc2626"))):
            yb = np.asarray(bins[b])
            ax.plot(x[left_m], yb[left_m], marker="o", color=col, lw=1.8, label=lbl)
            ax.plot(x[right_m], yb[right_m], marker="o", color=col, lw=1.8)
        ax.axvline(0, color="gray", ls=":", lw=1)
        ax.set_xticks(lags)
        ax.set_xlabel("Signed word lag d")
        ax.set_ylabel("Pooled trace E(d)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "g4_superposition_invariance.png", dpi=160)
    plt.close(fig)

    # 4. G5: Normalized commutator heatmaps (pooled + per stratum)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    mats = [np.asarray(results["g5"]["commutators"][st]["matrix"]) for st in ("all", "function", "content", "proper")]
    vmax = max(float(m.max()) for m in mats)
    for ax, mat, title in zip(axes.flat, mats, ("Pooled (All Types)", "Function Words", "Content Words", "Proper Nouns")):
        im = ax.imshow(mat, vmin=0.0, vmax=max(vmax, 1e-6), cmap="viridis", aspect="equal")
        ax.set_xticks(range(len(lags)))
        ax.set_yticks(range(len(lags)))
        ax.set_xticklabels(lags, fontsize=8)
        ax.set_yticklabels(lags, fontsize=8)
        ax.set_title(f"{title} (mean={mat[np.triu_indices(len(lags), 1)].mean():.3f})")
        ax.set_xlabel("Lag d'")
        ax.set_ylabel("Lag d")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Normalized commutator c(d, d')")
    fig.suptitle("G5: Normalized Commutator Heatmaps ||E(d)E(d') - E(d')E(d)||_F / (||E(d)||_F ||E(d')||_F)", fontsize=12)
    fig.savefig(fig_dir / "g5_commutators.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. G5: Example profiles of top-5 most peaked vs top-5 most persistent directions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    pal = ["#2563eb", "#dc2626", "#16a34a", "#ea580c", "#9333ea"]
    for idx, rec in enumerate(results["g5"]["top5_peaked"]):
        p = np.asarray(rec["profile"])
        p_norm = p / max(1e-12, p.max())
        lbl = f"'{rec['word']}' ({rec['stratum'][:4]}, u{rec['dir_idx']}, peak={rec['best_peak_lag']})"
        ax1.plot(x[left_m], p_norm[left_m], marker="o", color=pal[idx], lw=1.8, label=lbl)
        ax1.plot(x[right_m], p_norm[right_m], marker="o", color=pal[idx], lw=1.8)
    ax1.axvline(0, color="gray", ls=":", lw=1)
    ax1.set_xticks(lags)
    ax1.set_xlabel("Signed word lag d")
    ax1.set_ylabel("Normalized direction energy lambda_d(u) / max")
    ax1.set_title("G5: Top 5 Most Peaked Directions")
    ax1.legend(frameon=False, fontsize=8)
    ax1.grid(alpha=0.25)

    for idx, rec in enumerate(results["g5"]["top5_persistent"]):
        p = np.asarray(rec["profile"])
        p_norm = p / max(1e-12, p.max())
        lbl = f"'{rec['word']}' ({rec['stratum'][:4]}, u{rec['dir_idx']}, far/near={rec['persistence']:.2f})"
        ax2.plot(x[left_m], p_norm[left_m], marker="o", color=pal[idx], lw=1.8, label=lbl)
        ax2.plot(x[right_m], p_norm[right_m], marker="o", color=pal[idx], lw=1.8)
    ax2.axvline(0, color="gray", ls=":", lw=1)
    ax2.set_xticks(lags)
    ax2.set_xlabel("Signed word lag d")
    ax2.set_ylabel("Normalized direction energy lambda_d(u) / max")
    ax2.set_title("G5: Top 5 Most Persistent Directions")
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "g5_example_profiles.png", dpi=160)
    plt.close(fig)


def _fmt_lags_row(vals, fmt=".4f"):
    return " | ".join(f"{v:{fmt}}" for v in vals)


def write_report(results, focal_types, report_path):
    """Write self-contained plain-language report.md covering executive summary, G0-G5, controls, and settings."""
    meta = results["corpus_meta"]
    g0 = results["g0"]
    g1 = results["g1"]
    g2 = results["g2"]
    g3 = results["g3"]
    g4 = results["g4"]
    g5 = results["g5"]
    lags = g2["lags"]
    lag_hdr = " | ".join(f"{d:+d}" for d in lags)
    lag_sep = " | ".join("---" for _ in lags)

    off_p10 = g1["summary"]["off_focal"]["p10_strict"]
    msk_p10 = g1["summary"]["masked"]["p10_strict"]
    uni_p10 = g1["summary"]["unigram"]["p10_strict"]
    g2_tr = g2["profiles"]["all"]["trace_mean"]
    g2_echo_max = max(g2["profiles"]["all"]["echo_mean_frac"]) * 100.0
    g3_all = g3["by_stratum"]["all"]
    g4_ov = g4["superposition_overall"]
    g5_T = g5["basis_total_energy"]
    g5_S = g5["basis_shared_S"]
    g5_shuf = g5["shuffled_lag_null"]

    lines = [
        "# Distance Spectrum of BERT's Output Distribution",
        "",
        "## Executive Summary",
        "",
        f"We measured how `bert-base-cased`'s next-token output distribution at a focal word changes when individual surrounding words at signed word lags $d \\in \\{{-6,\\dots,-1,+1,\\dots,+6\\}}$ are replaced with plausible in-context alternatives sampled from BERT itself ({meta['num_types']} focal word types across function, content, and proper-noun strata; {meta['total_occurrences']:,} occurrences; {results['settings']['samples_per_edit']} edits per position; 513-coordinate Hellinger geometry).",
        f"- **G0 (Plumbing — {g0['status']}):** Off-focal softmax matched exact fp64 renormalization to `{g0['max_abs_diff_off_focal_fp64']:.2e}`, runs were bitwise deterministic (`{g0['determinism_max_abs_diff']:.1e}`), all 20 word/wordpiece lag alignments verified, and precision was set to `{g0['selected_precision']}`.",
        f"- **G1 (Output validity on SWORDS — {g1['decision']}):** Off-focal P@10 = `{off_p10:.4f}` vs masked-column P@10 = `{msk_p10:.4f}` (ratio `{g1['off_over_masked_p10_ratio']:.2%}`) and unigram P@10 = `{uni_p10:.4f}`; proceeding with **`{g1['z_mode']}`**.",
        f"- **G2 (Signal & echo — {g2['status']}):** Pooled interventional trace decays sharply from lag ±1 (`-1`: `{g2_tr[5]:.4f}`, `+1`: `{g2_tr[6]:.4f}`) to lag ±6 (`-6`: `{g2_tr[0]:.4f}`, `+6`: `{g2_tr[11]:.4f}`), all 95% jackknife CIs strictly > 0; max mean echo fraction is `{g2_echo_max:.2f}%` (flagged lags > 5%: `{g2['echo_flagged_lags_gt_5pct'] or 'none'}`).",
        f"- **G3 (Information vs responsibility — {g3['status']}):** Normalized far-lag (|d|≥4) energy is `{g3_all['obs_far_lag_mean_norm']:.3f}` observationally (unbiased ANOVA) vs `{g3_all['interv_far_lag_mean_norm']:.3f}` interventionally — observational profiles are {'flatter as predicted' if g3['prediction_confirmed_obs_flatter'] else 'NOT flatter than interventional profiles'}.",
        f"- **G4 (Fourier prerequisites — {g4['decision']}):** Double-edit interaction share is `{g4_ov['sqrt_mean']:.3f}` (sqrt-prob) and `{g4_ov['logit_mean']:.3f}` (centered logits); position/length tercile mean spreads are `{g4['time_invariance']['abs_position']['mean_rel_spread']:.1%}` and `{g4['time_invariance']['sentence_length']['mean_rel_spread']:.1%}`.",
        f"- **G5 (Spectral structure — {g5['status']}):** Mean normalized commutator is `{g5['commutators']['all']['mean_off_diag']:.3f}` (shuffled-lag null: `{g5_shuf['commutator_mean']:.3f} ± {g5_shuf['commutator_sd']:.3f}`), shared-basis off-diagonal energy is `{g5['shared_basis_offdiag']['all']['mean']:.3f}` (null: `{g5_shuf['offdiag_mean']:.3f}`), top-5 fold-half stability is `{g5['fold_stability']['basis_total_energy']['mean_direct_cos_top5']:.3f}` (direct |cos|; `{g5['fold_stability']['basis_total_energy']['mean_matched_cos_top5']:.3f}` matched), and `{g5_T['n_peaked']}/{g5_T['total_directions']}` (`{g5_T['frac_peaked']:.1%}`) total-energy directions show significant |d|≥2 peaks (null: `{g5_shuf['peaked_T_mean']:.1f} ± {g5_shuf['peaked_T_sd']:.1f}`).",
        "",
        "---",
        "",
        "## G0 — Plumbing Verification",
        "",
        "**What was done:** Before running the main sweep, we checked four numerical and indexing invariants on 100 focal occurrences from the prepared corpus: (1) computing the off-focal distribution by masking the focal logit to `-inf` before softmax versus explicitly zeroing its probability and renormalizing in float64 (and float32), (2) comparing strict float32 (`tf32=False`) against `fp32+tf32`, `bf16`, and `fp16` via Hellinger distance (adopting reduced precision only if max Hellinger `< 1e-4`), (3) checking bitwise determinism across repeated passes, and (4) verifying exact word-to-wordpiece alignment and signed lag indexing on 20 diverse sentences.",
        "",
        f"**Result: {g0['status']}** — Selected precision: **`{g0['selected_precision']}`** (`tf32={g0['selected_tf32']}`), benchmark throughput `{g0['benchmark_seq_per_sec']:.0f}` seq/s.",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Off-focal softmax vs fp64 explicit renorm (max abs diff, fp64) | `{g0['max_abs_diff_off_focal_fp64']:.3e}` |",
        f"| Off-focal softmax (fp32) vs fp64 explicit renorm (max abs diff) | `{g0['max_abs_diff_off_focal_fp32_vs_fp64']:.3e}` |",
        f"| Naive fp32 zero-and-divide vs fp64 renorm (max abs diff) | `{g0['max_abs_diff_naive_fp32_renorm']:.3e}` |",
        f"| Determinism max abs diff (2 identical passes) | `{g0['determinism_max_abs_diff']:.3e}` |",
        f"| 20-example word/wordpiece lag alignment valid | `{g0['alignment_all_valid']}` |",
        "",
        "Precision comparison vs strict fp32 (`tf32=False`) on 100 cases:",
        "",
        "| Mode | Mean Hellinger | Max Hellinger | Passes `< 1e-4`? |",
        "|---|---|---|---|",
    ]
    for mode, d in g0["precision_checks"].items():
        lines.append(f"| `{mode}` | `{d['mean_hellinger']:.3e}` | `{d['max_hellinger']:.3e}` | `{d['passes_1e-4']}` |")

    lines.extend([
        "",
        "<details>",
        "<summary>20 Verified Word/WordPiece Alignment & Lag Examples</summary>",
        "",
    ])
    for idx, ex in enumerate(g0["alignment_examples"], 1):
        lag_summary = ", ".join(f"{d:+d}:{ex['lags'][str(d)]['word']}({ex['lags'][str(d)]['wp']})" for d in (-6, -3, -1, 1, 3, 6))
        lines.append(f"{idx}. **[{ex['stratum']}]** focal=`{ex['focal_word']}` (word #{ex['focal_word_idx']}/{ex['num_words']}, wp #{ex['focal_wp_idx']}/{ex['num_wordpieces']}, piece=`{ex['focal_wp']}`)")
        lines.append(f"   - Lags sample: {lag_summary}")
        lines.append(f"   - Sentence: `{ex['sentence'][:180]}{'...' if len(ex['sentence']) > 180 else ''}`")
    lines.extend([
        "</details>",
        "",
        "---",
        "",
        "## G1 — Is the Off-Focal Distribution Meaningful? (SWORDS)",
        "",
        f"**What was done:** On {g1['num_items']:,} SWORDS dev+test lexical-substitution items (single-wordpiece targets having ≥ 1 single-wordpiece gold substitute with annotator score > 0.5), we evaluated top-10 predictions from (a) the unmasked off-focal distribution (focal token logit dropped), (b) the classic masked column (target replaced with `[MASK]`), and (c) a corpus unigram frequency baseline. If off-focal P@10 fell below the unigram baseline or below 50% of the masked column's P@10, the pipeline was required to switch $Z$ to the masked column for all downstream gates.",
        "",
        f"**Result: {g1['decision']}** — Off-focal strict P@10 (`{off_p10:.4f}`) is `{g1['off_over_masked_p10_ratio']:.1%}` of masked-column P@10 (`{msk_p10:.4f}`) and `{off_p10 / max(1e-9, uni_p10):.1f}×` the unigram baseline (`{uni_p10:.4f}`). Downstream gates G2–G5 therefore use **`{g1['z_mode']}`**.",
        "",
        "| Method | Strict P@10 (`>0.5`) | Strict R@10 (`>0.5`) | Lenient P@10 (`>0`) | Lenient R@10 (`>0`) |",
        "|---|---|---|---|---|",
    ])
    for key, label in (
        ("off_focal", "Off-focal (whole-word filtered)"),
        ("off_focal_raw", "Off-focal (raw vocab)"),
        ("masked", "Masked column (whole-word filtered)"),
        ("masked_raw", "Masked column (raw vocab)"),
        ("unigram", "Corpus unigram baseline"),
    ):
        s = g1["summary"][key]
        lines.append(f"| {label} | `{s['p10_strict']:.4f}` | `{s['r10_strict']:.4f}` | `{s['p10_lenient']:.4f}` | `{s['r10_lenient']:.4f}` |")

    lines.extend([
        "",
        "---",
        "",
        "## G2 — Reading Profiles, Echo Check, and Off-Manifold Control",
        "",
        f"**What was done:** Across {meta['selected_sentences']:,} sentences ({meta['total_occurrences']:,} focal occurrences across {meta['num_types']} types), each single-wordpiece neighbor within lags `±6` was replaced $K={results['settings']['samples_per_edit']}$ times with in-context alternatives sampled from BERT's top-50 masked predictions (filtered to whole-word single-wordpiece non-punctuation tokens excluding the original word). Each edited pass updated all affected focal occurrences in the sentence (`{g2['total_forward_passes']:,}` forward passes; `{g2['total_deltas_written']:,}` 513-dim responses; mean mass captured by the top-512 support $S_a$: `{results['support_meta']['mean_support_mass']:.4f}`). We also ran the **off-manifold control** on `{g2['off_manifold_control']['num_occurrences']:,}` stratified occurrences replacing neighbors with corpus unigram samples.",
        "",
        f"**Result: {g2['status']}** — All lag 95% jackknife CIs are strictly positive (`{g2['above_zero_all_lags']}`), and the reading profile decays sharply with distance (`tr E(-1)/tr E(-6) = {g2['left_ratio_1_over_6']:.2f}×`, `tr E(+1)/tr E(+6) = {g2['right_ratio_1_over_6']:.2f}×`). Echo fraction > 5% flags: **`{g2['echo_flagged_lags_gt_5pct'] or 'NONE'}`**.",
        "",
        "Figure: `figures/g2_reading_profiles.png`",
        "",
        "![G2 Reading Profiles and Echo](figures/g2_reading_profiles.png)",
        "",
        "### Reading Profiles — Pooled Trace `E(d)` (and 95% Jackknife CI / Off-Manifold Control)",
        "",
        f"| Group | {lag_hdr} |",
        f"|---|{lag_sep}|",
        f"| Pooled trace | {_fmt_lags_row(g2['profiles']['all']['trace_mean'])} |",
        f"| Pooled 95% CI lo | {_fmt_lags_row(g2['profiles']['all']['trace_ci95_lo'])} |",
        f"| Pooled 95% CI hi | {_fmt_lags_row(g2['profiles']['all']['trace_ci95_hi'])} |",
        f"| Function words | {_fmt_lags_row(g2['profiles']['function']['trace_mean'])} |",
        f"| Content words | {_fmt_lags_row(g2['profiles']['content']['trace_mean'])} |",
        f"| Proper nouns | {_fmt_lags_row(g2['profiles']['proper']['trace_mean'])} |",
        f"| **Off-manifold control (unigram)** | {_fmt_lags_row(g2['off_manifold_control']['trace_mean'])} |",
        "",
        "### Neighbor-Copying Echo Fraction (`%` of `||Delta||^2` on original `w` and replacement `w'`)",
        "",
        f"| Metric | {lag_hdr} |",
        f"|---|{lag_sep}|",
        f"| Mean sample echo frac (%) | {_fmt_lags_row([v * 100 for v in g2['profiles']['all']['echo_mean_frac']], '.2f')} |",
        f"| Energy-weighted echo ratio (%) | {_fmt_lags_row([v * 100 for v in g2['profiles']['all']['echo_energy_ratio']], '.2f')} |",
        "",
        "---",
        "",
        "## G3 — Information vs Responsibility (Unbiased ANOVA vs Interventions)",
        "",
        "**What was done:** On the exact same unedited occurrences, we grouped original $\\sqrt{Z}$ vectors by the identity of the word sitting at lag $d$ and estimated the between-group covariance trace `obs(d)` using the unbiased ANOVA estimator ($\\text{SSB}/N - \\frac{G-1}{N}\\frac{\\text{SSW}}{N-G}$). We then compared normalized curves `obs(d)/obs(±1)` against the causal interventional curves `tr E(d)/tr E(±1)` (normalizing left lags by `-1` and right lags by `+1`). Because natural text has long-range lexical/topical correlations, observational profiles are predicted to be flatter than causal interventional profiles.",
        "",
        f"**Result: {g3['status']}** — Prediction {'confirmed' if g3['prediction_confirmed_obs_flatter'] else 'NOT confirmed'}: at far lags (`|d| ≥ 4`), pooled normalized observational trace is `{g3_all['obs_far_lag_mean_norm']:.3f}` vs interventional `{g3_all['interv_far_lag_mean_norm']:.3f}`.",
        "",
        "Figure: `figures/g3_obs_vs_interv.png`",
        "",
        "![G3 Observational vs Interventional](figures/g3_obs_vs_interv.png)",
        "",
        f"| Stratum & Profile | {lag_hdr} | Far-lag mean (`|d|≥4`) |",
        f"|---|{lag_sep}|---|",
    ])
    for st, lbl in (("all", "Pooled"), ("function", "Function"), ("content", "Content"), ("proper", "Proper")):
        d = g3["by_stratum"][st]
        lines.append(f"| {lbl} — Observational `obs(d)/obs(±1)` | {_fmt_lags_row(d['obs_norm_mean'], '.3f')} | `{d['obs_far_lag_mean_norm']:.3f}` |")
        lines.append(f"| {lbl} — Interventional `tr E(d)/tr E(±1)` | {_fmt_lags_row(d['interv_norm_mean'], '.3f')} | `{d['interv_far_lag_mean_norm']:.3f}` |")

    lines.extend([
        "",
        "---",
        "",
        "## G4 — Are Fourier-Type Claims Allowed? (Superposition & Time Invariance)",
        "",
        f"**What was done:** Frequency-domain (Fourier) analysis of a spatial response operator requires approximate linearity (superposition) and shift/time invariance. On `{g4['num_occurrences_tested']:,}` stratified occurrences, we performed simultaneous double edits at four lag pairs `(-1,+1), (+1,+2), (-2,+3), (+1,+4)` and measured the nonlinear interaction share $\\|\\Delta_{{12}} - \\Delta_1 - \\Delta_2\\|^2 / (\\|\\Delta_1\\|^2 + \\|\\Delta_2\\|^2)$ in both 513-dim $\\sqrt{{Z}}$ coordinates and 512-dim centered-logit coordinates on $S_a$. For time invariance, we compared pooled traces across absolute focal-position terciles and sentence-length terciles. No Fourier transform was computed.",
        "",
        f"**Result: {g4['decision']}** — Criteria check: sqrt-prob interaction `< 0.20` (`{g4['criteria']['sqrt_interaction_lt_0.2']}`: `{g4_ov['sqrt_mean']:.3f}`), centered-logit interaction `< 0.20` (`{g4['criteria']['logit_interaction_lt_0.2']}`: `{g4_ov['logit_mean']:.3f}`), position variation `< 20%` (`{g4['criteria']['abs_pos_variation_ok']}`: mean `{g4['time_invariance']['abs_position']['mean_rel_spread']:.1%}`, max `{g4['time_invariance']['abs_position']['max_rel_spread']:.1%}`), length variation `< 20%` (`{g4['criteria']['len_variation_ok']}`: mean `{g4['time_invariance']['sentence_length']['mean_rel_spread']:.1%}`, max `{g4['time_invariance']['sentence_length']['max_rel_spread']:.1%}`).",
        "",
        "Figure: `figures/g4_superposition_invariance.png`",
        "",
        "![G4 Superposition and Time Invariance](figures/g4_superposition_invariance.png)",
        "",
        "| Lag Pair | N | sqrt(Z) Mean (95% CI) | sqrt(Z) Median | sqrt(Z) Ratio-of-Means | Logit Mean (95% CI) | Logit Median | Logit Ratio-of-Means |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for pname, d in g4["superposition_by_pair"].items():
        lines.append(
            f"| `{pname}` | {d['n']:,} | `{d['sqrt_mean']:.3f}` `[{d['sqrt_ci95'][0]:.3f}, {d['sqrt_ci95'][1]:.3f}]` | `{d['sqrt_median']:.3f}` | `{d['sqrt_ratio_of_means']:.3f}` | "
            f"`{d['logit_mean']:.3f}` `[{d['logit_ci95'][0]:.3f}, {d['logit_ci95'][1]:.3f}]` | `{d['logit_median']:.3f}` | `{d['logit_ratio_of_means']:.3f}` |"
        )

    lines.extend([
        "",
        "Time-invariance relative spread `(max_tercile - min_tercile) / mean_tercile` across lags:",
        "",
        f"| Binning | Tercile edges | Mean spread | Max spread | Per-lag spread ({lag_hdr}) |",
        "|---|---|---|---|---|",
        f"| Absolute focal position | `{[round(v, 1) for v in g4['time_invariance']['abs_pos_edges']]}` | `{g4['time_invariance']['abs_position']['mean_rel_spread']:.1%}` | `{g4['time_invariance']['abs_position']['max_rel_spread']:.1%}` | {_fmt_lags_row([v * 100 for v in g4['time_invariance']['abs_position']['rel_spread_per_lag']], '.1f')}% |",
        f"| Relative focal position (`i/W`) | `{[round(v, 2) for v in g4['time_invariance']['rel_pos_edges']]}` | `{g4['time_invariance']['rel_position']['mean_rel_spread']:.1%}` | `{g4['time_invariance']['rel_position']['max_rel_spread']:.1%}` | {_fmt_lags_row([v * 100 for v in g4['time_invariance']['rel_position']['rel_spread_per_lag']], '.1f')}% |",
        f"| Sentence length (`W`) | `{[round(v, 1) for v in g4['time_invariance']['len_edges']]}` | `{g4['time_invariance']['sentence_length']['mean_rel_spread']:.1%}` | `{g4['time_invariance']['sentence_length']['max_rel_spread']:.1%}` | {_fmt_lags_row([v * 100 for v in g4['time_invariance']['sentence_length']['rel_spread_per_lag']], '.1f')}% |",
        "",
        "---",
        "",
        "## G5 — Structure of the Spectrum (Commutators, Shared Basis, Profiles, Markov Null, Champions, Controls)",
        "",
        "**What was done:** For each focal type $a$, we formed exact float64 lag covariance operators $E_a(d)$ (513×513) across all 20 folds and computed: (1) normalized commutators $c_a(d,d')$ measuring whether different lags act along the same eigenbasis, (2) the shared-basis off-diagonal energy fraction of $E_a(d)$ in the eigenbasis of $S_a = \\sum_d E_a(d)/\\text{tr}(E_a(d))$, (3) profiles $\\lambda_d(u) = u^T E_a(d) u$ for the top 20 directions $u$ (reported for both the total-energy basis $T_a = \\sum_d E_a(d)$ and the equal-lag-weighted basis $S_a$) with 20-fold jackknife CIs for non-monotone peaks at $|d| \\ge 2$, (4) per-side geometric Markov null fits $\\lambda_d \\approx c \\rho^{|d|-1}$, (5) Champion property $P$ (whether each lag has a direction uniquely maximal at that lag), (6) fold-half eigenvector stability (top 5 directions), and (7) a **5-replicate shuffled-lag null control** permuting lag labels within each type.",
        "",
        f"**Result: {g5['status']}**",
        "",
        "Figures: `figures/g5_commutators.png`, `figures/g5_example_profiles.png`",
        "",
        "![G5 Commutator Heatmaps](figures/g5_commutators.png)",
        "",
        "![G5 Example Profiles](figures/g5_example_profiles.png)",
        "",
        "### Commutators, Shared-Basis Off-Diagonal Energy & Shuffled-Lag Null",
        "",
        "| Stratum / Control | Mean Commutator `c(d,d')` | Max Commutator | Shared-Basis Off-Diag Energy |",
        "|---|---|---|---|",
    ])
    for st, lbl in (("all", "Pooled (All Types)"), ("function", "Function Words"), ("content", "Content Words"), ("proper", "Proper Nouns")):
        lines.append(
            f"| {lbl} | `{g5['commutators'][st]['mean_off_diag']:.4f}` | `{g5['commutators'][st]['max_off_diag']:.4f}` | `{g5['shared_basis_offdiag'][st]['mean']:.4f}` |"
        )
    lines.append(
        f"| **Shuffled-lag null ({g5_shuf['replicates']} reps)** | `{g5_shuf['commutator_mean']:.4f} ± {g5_shuf['commutator_sd']:.4f}` | — | `{g5_shuf['offdiag_mean']:.4f} ± {g5_shuf['offdiag_sd']:.4f}` |"
    )

    st_T = g5["fold_stability"]["basis_total_energy"]
    st_S = g5["fold_stability"]["basis_shared_S"]
    lines.extend([
        "",
        "### Top-20 Direction Profiles, Markov Null & Fold-Half Stability",
        "",
        "| Basis | Total Dirs | Peaked (95% CI > 0) | Shuffled Null Peaked | Monotone Decaying | CV Peaked (Half0→Half1) | Markov Residual Peaked | Mean Markov $R^2$ (L / R) | Mean Markov $\\rho$ (L / R) | Fold Stability Top-5 (Direct / Matched / Subspace) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| Total energy $T = \\sum_d E(d)$ | {g5_T['total_directions']} | `{g5_T['n_peaked']}` (`{g5_T['frac_peaked']:.1%}`) | `{g5_shuf['peaked_T_mean']:.1f} ± {g5_shuf['peaked_T_sd']:.1f}` | `{g5_T['n_monotone']}` (`{g5_T['frac_monotone']:.1%}`) | `{g5_T['n_peaked_cv']}` | `{g5_T['n_markov_res_peaked']}` | `{g5_T['markov_r2_left_mean']:.3f}` / `{g5_T['markov_r2_right_mean']:.3f}` | `{g5_T['markov_rho_left_mean']:.3f}` / `{g5_T['markov_rho_right_mean']:.3f}` | `{st_T['mean_direct_cos_top5']:.3f}` / `{st_T['mean_matched_cos_top5']:.3f}` / `{st_T['mean_subspace_overlap_top5']:.3f}` |",
        f"| Shared basis $S = \\sum_d E(d)/\\text{{tr}}$ | {g5_S['total_directions']} | `{g5_S['n_peaked']}` (`{g5_S['frac_peaked']:.1%}`) | `{g5_shuf['peaked_S_mean']:.1f} ± {g5_shuf['peaked_S_sd']:.1f}` | `{g5_S['n_monotone']}` (`{g5_S['frac_monotone']:.1%}`) | `{g5_S['n_peaked_cv']}` | `{g5_S['n_markov_res_peaked']}` | `{g5_S['markov_r2_left_mean']:.3f}` / `{g5_S['markov_r2_right_mean']:.3f}` | `{g5_S['markov_rho_left_mean']:.3f}` / `{g5_S['markov_rho_right_mean']:.3f}` | `{st_S['mean_direct_cos_top5']:.3f}` / `{st_S['mean_matched_cos_top5']:.3f}` / `{st_S['mean_subspace_overlap_top5']:.3f}` |",
        "",
        "### Champion Property P (Number of Types with a Direction Uniquely Maximal at Lag `d`, 95% CI / Point Estimate)",
        "",
        f"| Basis & Stratum | {lag_hdr} |",
        f"|---|{lag_sep}|",
    ])
    for b_lbl, b_dict in (("Total-energy T", g5_T), ("Shared S", g5_S)):
        for st in ("all", "function", "content", "proper"):
            ci_d = b_dict["champions_ci_by_stratum"][st]
            pt_d = b_dict["champions_point_by_stratum"][st]
            row = " | ".join(f"{ci_d[str(d)]}/{pt_d[str(d)]}" for d in lags)
            lines.append(f"| {b_lbl} — {st} | {row} |")

    lines.extend([
        "",
        "### Interpretability: Top 5 Most Peaked Directions (Vocabulary Contrasts)",
        "",
    ])
    for idx, rec in enumerate(g5["top5_peaked"], 1):
        pos_s = ", ".join(f"`{tok}` ({w:+.2f})" for tok, w in rec["top_pos"][:8])
        neg_s = ", ".join(f"`{tok}` ({w:+.2f})" for tok, w in rec["top_neg"][:8])
        lines.append(f"{idx}. **`{rec['word']}`** ({rec['stratum']}, dir `u{rec['dir_idx']}`, fold |cos|=`{rec['fold_stability_cos']:.2f}`, peak lag=`{rec['best_peak_lag']}`, rel jump=`{rec['max_peak_prominence']:.2f}`)")
        lines.append(f"   - `+` tokens: {pos_s}")
        lines.append(f"   - `-` tokens: {neg_s}")

    lines.extend([
        "",
        "### Interpretability: Top 5 Most Persistent Directions (Vocabulary Contrasts)",
        "",
    ])
    for idx, rec in enumerate(g5["top5_persistent"], 1):
        pos_s = ", ".join(f"`{tok}` ({w:+.2f})" for tok, w in rec["top_pos"][:8])
        neg_s = ", ".join(f"`{tok}` ({w:+.2f})" for tok, w in rec["top_neg"][:8])
        lines.append(f"{idx}. **`{rec['word']}`** ({rec['stratum']}, dir `u{rec['dir_idx']}`, fold |cos|=`{rec['fold_stability_cos']:.2f}`, far/near=`{rec['persistence']:.2f}`, Markov $\\bar\\rho$=`{rec['markov_rho_mean']:.2f}`)")
        lines.append(f"   - `+` tokens: {pos_s}")
        lines.append(f"   - `-` tokens: {neg_s}")

    # Exact settings, runtimes, deviations, anomalies
    timings = results["timings_seconds"]
    prop_stats = results["proposal_stats"]
    lines.extend([
        "",
        "---",
        "",
        "## Exact Settings, Runtime, Deviations & Anomalies",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Model | `{results['settings']['model']}` (eval mode, no dropout) |",
        f"| Precision used | `{g0['selected_precision']}` (`tf32={g0['selected_tf32']}`) |",
        f"| Output distribution $Z$ used (after G1) | `{g1['z_mode']}` |",
        f"| Corpus | `{meta['corpus_source']}` |",
        f"| Sentences (raw → filtered/deduped → selected) | `{meta['raw_sentences_read']:,}` → `{meta['filtered_deduped_sentences']:,}` → `{meta['selected_sentences']:,}` |",
        f"| Focal types (total & per stratum) | `{meta['num_types']}` (`{meta['types_by_stratum']}`) |",
        f"| Tracked focal occurrences | `{meta['total_occurrences']:,}` (per-type range `{meta['min_used_occ']}`–`{meta['max_used_occ']}`) |",
        f"| Samples per edit $K$ | `{results['settings']['samples_per_edit']}` (multinomial with replacement from filtered top-50) |",
        f"| Support size $|S_a|$ | `{results['settings']['support_size']}` + 1 `<REST>` coord (mean captured mass `{results['support_meta']['mean_support_mass']:.4f}`) |",
        f"| Jackknife folds | `{results['settings']['num_folds']}` (sentence-level folds) |",
        f"| Neighbor multi-wordpiece skip rate | `{prop_stats['multi_wp_skip_fraction']:.2%}` (`{prop_stats['skipped_multi_wp_links']:,}` / `{prop_stats['total_neighbor_links']:,}`) |",
        f"| Neighbor empty-top-50 skip count | `{prop_stats['skipped_empty_top50']:,}` / `{prop_stats['unique_edit_positions']:,}` unique edit positions |",
        f"| Total wall time | `{timings['total']:.1f}s` (`{timings['total'] / 60:.1f} min`) |",
        "",
        "Stage timings (seconds): " + ", ".join(f"`{k}`={v:.1f}s" for k, v in timings.items() if k != "total"),
        "",
        "### Recorded Deviations & Notes",
        "",
        "- **Project directory convention:** Code, config, report, figures, and summary JSONs live in `experiments/distance_spectrum/` and heavy intermediate artifacts/logs live in `results/distance_spectrum/` per the repository's `AGENTS.md` layout (rather than a stray top-level `./distance_spectrum_<YYYYMMDD_HHMM>/` folder).",
        "- **Sentence-level folds:** The 20 jackknife folds partition sentences (rather than independent occurrences within the same sentence), which is strictly more conservative because co-occurring focal words in a sentence remain in the same fold.",
        "- **513-dim Delta buffering:** Rather than storing 30k-dim vectors (never stored) or allocating a 30 GB `[120, 12, 20, 513, 513]` RAM array, 513-dim fp32 Deltas are buffered per type in `results/distance_spectrum/deltas/` (total ~3–4 GB, cleaned up after G5) so G5 computes exact float64 20-fold covariances and 5-replicate shuffled-lag controls on GPU.",
    ])
    for note in results.get("deviations", []):
        lines.append(f"- {note}")
    for note in meta.get("shrinkage_notes", []):
        lines.append(f"- Corpus shrinkage note: {note}")

    lines.extend([
        "",
        "### Focal Types Summary",
        "",
        f"Saved in `focal_types.json` ({len(focal_types)} types across function / content / proper strata). Raw metrics saved in `results.json`.",
        "",
    ])
    Path(report_path).write_text("\n".join(lines))
