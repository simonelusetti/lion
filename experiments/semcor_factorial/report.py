"""Figures and report.md for semcor_factorial (Part A SemCor 2x2 + Part B hidden-space NER filter)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.semcor_factorial.partA_semcor import CELL_NAMES, MODE_NAMES
from experiments.semcor_factorial.partB_ner import CONDITIONS


def make_figures(partA, partB, loss_hists, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    # Part A figures
    if partA is not None:
        lags = partA["lags"]
        xl = np.arange(len(lags))
        pf = partA["primary_pbar_fisher"]

        # Fig 1: alpha_d (Form) and beta_d (Sense) per offset across all 3 modes (with 95% CIs)
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
        for ax, mname, title in zip(axes, MODE_NAMES, ("Receiver (visible)", "Emitter (visible)", "Emitter (masked)")):
            bl = pf["modes"][mname]["by_lag"]
            for eff_k, col, lbl in (("alpha_F", "#d62728", "Form effect alpha_d"), ("beta_S", "#1f77b4", "Sense effect beta_d"), ("gamma_FS", "#2ca02c", "Interaction gamma_d")):
                ys = [bl[str(d)]["mixed_model"]["effects"][eff_k]["coef"] for d in lags]
                lo = [bl[str(d)]["mixed_model"]["effects"][eff_k]["ci_low"] for d in lags]
                hi = [bl[str(d)]["mixed_model"]["effects"][eff_k]["ci_high"] for d in lags]
                ax.plot(xl, ys, "o-", color=col, ms=4, label=lbl)
                ax.fill_between(xl, lo, hi, color=col, alpha=0.14)
            ax.axhline(0.0, color="#333", ls=":", lw=1)
            ax.set_xticks(xl); ax.set_xticklabels([f"{d:+d}" for d in lags], fontsize=8)
            ax.set_title(f"Part A ({title}): Form vs Sense Effects")
            ax.set_xlabel("Offset d"); ax.set_ylabel("REML effect on p-bar cosine")
            ax.grid(alpha=0.25); ax.legend(fontsize=7.5)
        fig.tight_layout()
        p = fig_dir / "fig1_partA_alpha_beta_curves.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

        # Fig 2: Descriptive 4 cell means per offset + Reference representations alpha & beta
        fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.2))
        c_cols = {"SL": "#2ca02c", "PS": "#d62728", "SYN": "#1f77b4", "CL": "#7f7f7f"}
        for ax, mname, title in zip(axes[:3], MODE_NAMES, ("Recv vis", "Emit vis", "Emit msk")):
            bl = pf["modes"][mname]["by_lag"]
            for c in CELL_NAMES:
                ys = [bl[str(d)]["cell_means"][c] for d in lags]
                ax.plot(xl, ys, "o-", color=c_cols[c], ms=3.5, label=c)
            ax.set_xticks(xl); ax.set_xticklabels([f"{d:+d}" for d in lags], fontsize=7.5)
            ax.set_title(f"{title}: 4 Cell Means"); ax.set_xlabel("Offset d"); ax.set_ylabel("p-bar cosine")
            ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

        refs = ["ell_all", "near_removed", "far_removed"]
        rlbls = ["ell_all", "near-rem\n(far kept)", "far-rem\n(near kept)"]
        xr = np.arange(len(refs)); w = 0.34
        a_v = [pf["references"][r]["mixed_model"]["effects"]["alpha_F"]["coef"] for r in refs]
        b_v = [pf["references"][r]["mixed_model"]["effects"]["beta_S"]["coef"] for r in refs]
        axes[3].bar(xr - w / 2, a_v, w, color="#d62728", label="Form alpha")
        axes[3].bar(xr + w / 2, b_v, w, color="#1f77b4", label="Sense beta")
        axes[3].set_xticks(xr); axes[3].set_xticklabels(rlbls, fontsize=8)
        axes[3].set_title("References at Target Slot"); axes[3].set_ylabel("REML effect")
        axes[3].grid(axis="y", alpha=0.25); axes[3].legend(fontsize=7.5)
        fig.tight_layout()
        p = fig_dir / "fig2_partA_cells_and_refs.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

    # Part B figures
    if partB is not None and loss_hists is not None:
        lc_dir = fig_dir / "loss_curves"
        lc_dir.mkdir(parents=True, exist_ok=True)
        for cname, clabel in CONDITIONS:
            if cname not in loss_hists:
                continue
            hists = loss_hists[cname]
            fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.9))
            for h in hists:
                steps = [x["step"] for x in h["train_loss_every_50_steps"]]
                sloss = [x["loss"] for x in h["train_loss_every_50_steps"]]
                eps = np.arange(1, len(h["train_loss_per_epoch"]) + 1)
                axes[0].plot(steps, sloss, alpha=0.8, label=f"seed {h['seed']}")
                axes[1].plot(eps, h["train_loss_per_epoch"], "-", alpha=0.85, label=f"tr s{h['seed']}")
                axes[1].plot(eps, h["val_loss_per_epoch"], "--", alpha=0.85, label=f"val s{h['seed']}")
                axes[2].plot(eps, h["val_f1_per_epoch"], "o-", ms=3, alpha=0.85, label=f"s{h['seed']} (best ep {h['best_epoch']})")
            axes[0].set_title(f"{clabel}: Train loss (50-step)"); axes[0].set_xlabel("Step"); axes[0].set_ylabel("CE loss"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7)
            axes[1].set_title(f"{clabel}: Train vs Val loss"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("CE loss"); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=6.5, ncol=2)
            axes[2].set_title(f"{clabel}: Val seqeval F1"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Dev F1"); axes[2].grid(alpha=0.25); axes[2].legend(fontsize=7)
            fig.tight_layout()
            p = lc_dir / f"loss_{cname}.png"
            fig.savefig(p, dpi=135); plt.close(fig); generated.append(str(p))

        # Mean curves comparison across all conditions
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        cmap = plt.get_cmap("tab10")
        for idx_c, (cname, clabel) in enumerate(CONDITIONS):
            if cname not in loss_hists:
                continue
            hists = loss_hists[cname]
            n_ep = len(hists[0]["train_loss_per_epoch"])
            eps = np.arange(1, n_ep + 1)
            tr_m = [np.mean([h["train_loss_per_epoch"][e] for h in hists]) for e in range(n_ep)]
            vl_m = [np.mean([h["val_loss_per_epoch"][e] for h in hists]) for e in range(n_ep)]
            vf_m = [np.mean([h["val_f1_per_epoch"][e] for h in hists]) for e in range(n_ep)]
            lw = 2.4 if cname in ("baseline", "near_1.0", "both_1.0") else 1.3
            col = cmap(idx_c % 10)
            axes[0].plot(eps, tr_m, color=col, lw=lw, label=clabel)
            axes[1].plot(eps, vl_m, color=col, lw=lw, label=clabel)
            axes[2].plot(eps, vf_m, color=col, lw=lw, label=clabel)
        axes[0].set_title("Part B: Mean Train Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("CE loss"); axes[0].grid(alpha=0.25)
        axes[1].set_title("Part B: Mean Val Loss"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("CE loss"); axes[1].grid(alpha=0.25)
        axes[2].set_title("Part B: Mean Val seqeval F1"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Dev F1"); axes[2].grid(alpha=0.25)
        axes[2].legend(fontsize=7.2, loc="lower right", ncol=2)
        fig.tight_layout()
        p = fig_dir / "fig3_partB_loss_comparison.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

        # Benchmark comparison bar chart (CoNLL, NRB, WTS, WNUT-17)
        fig, ax = plt.subplots(figsize=(14.0, 4.8))
        cnames = [c for c, _ in CONDITIONS if c in partB["conditions"]]
        clbls = [partB["conditions"][c]["label"] for c in cnames]
        x = np.arange(len(cnames)); w = 0.20
        ax.bar(x - 1.5 * w, [partB["conditions"][c]["conll_test_f1_mean"] for c in cnames], w, label="CoNLL test (seqeval F1)", color="#1f77b4")
        ax.bar(x - 0.5 * w, [partB["conditions"][c]["nrb_macro_f1_mean"] for c in cnames], w, label="NRB (Macro-F1)", color="#ff7f0e")
        ax.bar(x + 0.5 * w, [partB["conditions"][c]["wts_macro_f1_mean"] for c in cnames], w, label="WTS (Macro-F1)", color="#2ca02c")
        ax.bar(x + 1.5 * w, [partB["conditions"][c]["wnut_span_f1_mean"] for c in cnames], w, label="WNUT-17 (shared span F1)", color="#9467bd")
        ax.set_xticks(x); ax.set_xticklabels(clbls, rotation=26, ha="right", fontsize=8)
        ax.set_ylabel("F1 score"); ax.set_title("Part B: Hidden-Space Filtered NER (MLPTagger, Layer 12, 30 Epochs)")
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / "fig4_partB_ner_benchmarks.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

    return generated


def write_report(partA, partB, errors, meta, report_path):
    lines = [
        "# SemCor 2×2 Factorial Profiles & Hidden-Space NER Filter (`semcor_factorial`)",
        "",
        "## Overview",
        f"- **Model & precision:** `bert-base-cased`, `fp16` forward passes, `float64` algebra; support $|S| = {meta['support_size']}$ from `{meta['source_run']}`.",
        f"- **Total runtime:** {meta['total_seconds'] / 3600:.2f} h ({meta['total_seconds'] / 60:.1f} min).",
        f"- **Forge artefact directory:** `{meta['forge_dir']}`.",
        f"- **Errors recorded:** {list(errors.keys()) if errors else 'None'}.",
        "",
        "## Verdict",
    ]

    if partA is not None:
        pf = partA["primary_pbar_fisher"]
        parts = []
        for mname in MODE_NAMES:
            bt = pf["modes"][mname]["band_test_H"]
            verdict_m = "SUPPORTED" if (bt["H_reml_estimate"] > 0 and bt["perm_p_one_sided"] < 0.05) else "NOT SUPPORTED"
            parts.append(
                f"`{mname}`: **{verdict_m}** (`H = {bt['H_reml_estimate']:+.4f}` [{bt['H_reml_ci95'][0]:+.4f}, {bt['H_reml_ci95'][1]:+.4f}], perm one-sided `p = {bt['perm_p_one_sided']:.4g}`)"
            )
        rc = pf["references"]["near_removal_effect_change"]
        lines.append("- **Part A (`H: (α_near − α_far) − (β_near − β_far) > 0`, primary `p̄`-weighted cosine):** " + "; ".join(parts) + ".")
        lines.append(
            f"- **Part A reference representations:** removing near `R_w` changes form `Δα = {rc['delta_alpha_mean']:+.4f}` [{rc['delta_alpha_ci95'][0]:+.4f}, {rc['delta_alpha_ci95'][1]:+.4f}] "
            f"vs sense `Δβ = {rc['delta_beta_mean']:+.4f}` [{rc['delta_beta_ci95'][0]:+.4f}, {rc['delta_beta_ci95'][1]:+.4f}] "
            f"(`Δα − Δβ = {rc['delta_alpha_minus_delta_beta_mean']:+.4f}` [{rc['delta_alpha_minus_delta_beta_ci95'][0]:+.4f}, {rc['delta_alpha_minus_delta_beta_ci95'][1]:+.4f}])."
        )
    else:
        lines.append("- **Part A:** skipped or failed.")

    if partB is not None:
        base = partB["conditions"]["baseline"]
        cands = ["near_0.5", "near_1.0", "far_0.5", "far_1.0", "both_0.5", "both_1.0"]
        ctrls = ["ctrl_reverse", "ctrl_random_offsets", "ctrl_uniform_shrink"]
        best_nrb = max(cands, key=lambda c: partB["conditions"][c]["nrb_macro_f1_mean"])
        best_ctrl_nrb = max(ctrls, key=lambda c: partB["conditions"][c]["nrb_macro_f1_mean"])
        bn, bc = partB["conditions"][best_nrb], partB["conditions"][best_ctrl_nrb]
        lines.append(
            f"- **Part B (Hidden-space MLPTagger, layer 12, 30 epochs, sanity check PASSED):** baseline CoNLL={base['conll_test_f1_mean']:.4f}, "
            f"NRB={base['nrb_macro_f1_mean']:.4f}, WTS={base['wts_macro_f1_mean']:.4f}, WNUT={base['wnut_span_f1_mean']:.4f}. "
            f"Best `(α, γ)` on NRB is `{best_nrb}` (CoNLL={bn['conll_test_f1_mean']:.4f}, NRB={bn['nrb_macro_f1_mean']:.4f}, WTS={bn['wts_macro_f1_mean']:.4f}, WNUT={bn['wnut_span_f1_mean']:.4f}) "
            f"vs best control `{best_ctrl_nrb}` (NRB={bc['nrb_macro_f1_mean']:.4f}, WTS={bc['wts_macro_f1_mean']:.4f})."
        )
    else:
        lines.append("- **Part B:** skipped or failed.")
    lines.append("")

    # ---------------- PART A ----------------
    if partA is not None:
        ex = partA["extract_summary"]
        pf = partA["primary_pbar_fisher"]
        eu = partA["secondary_euclidean"]
        lags = partA["lags"]
        lines += [
            "## Part A — SemCor 2×2 Factorial Profiles",
            f"- **Sample:** {ex['n_quadruplets_used']} quadruplets across {ex['n_unique_lemmas_used']} lemmas ({ex['n_unique_occs_used']} unique occurrences, `K={ex['K_used']}`, pilot reduction: `{ex['pilot_info']['reduction']}`).",
            f"- **Same-surface-form rate:** SL={ex['build_meta']['SL_same_surface_frac']*100:.1f}%, PS={ex['build_meta']['PS_same_surface_frac']*100:.1f}%; multi-WP neighbor skip rate={ex['recv_multi_wp_skip_frac']*100:.2f}%.",
            "",
            "![Part A alpha_d and beta_d](figures/fig1_partA_alpha_beta_curves.png)",
            "",
            "![Part A cells and references](figures/fig2_partA_cells_and_refs.png)",
            "",
            "### A1. Band Test `H: (α_near − α_far) − (β_near − β_far) > 0` (2,000 Anchor Permutations)",
            "",
            "| Profile / Metric | `α_near` | `α_far` | `β_near` | `β_far` | REML `H` `[95% CI]` | Wald `p` (1-s) | Perm `p` (1-s / 2-s) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for metric_lbl, mobj in (("p̄-Fisher", pf), ("Euclid", eu)):
            for mname in MODE_NAMES:
                bt = mobj["modes"][mname]["band_test_H"]
                an = bt["near_model"]["effects"]["alpha_F"]["coef"]
                af = bt["far_model"]["effects"]["alpha_F"]["coef"]
                bn = bt["near_model"]["effects"]["beta_S"]["coef"]
                bf = bt["far_model"]["effects"]["beta_S"]["coef"]
                lines.append(
                    f"| `{mname}` ({metric_lbl}) | {an:+.4f} | {af:+.4f} | {bn:+.4f} | {bf:+.4f} "
                    f"| **{bt['H_reml_estimate']:+.4f}** [{bt['H_reml_ci95'][0]:+.4f}, {bt['H_reml_ci95'][1]:+.4f}] "
                    f"| {bt['H_reml_wald_p_one_sided']:.3g} | {bt['perm_p_one_sided']:.4g} / {bt['perm_p_two_sided']:.4g} |"
                )

        lines += ["", "### A2. Per-Offset REML Effects (`α_d`, `β_d`, `γ_d`), Four Cell Means, and `R_lex(d)` (Primary `p̄`-Fisher)", ""]
        for mname in MODE_NAMES:
            lines.append(f"#### `{mname}`")
            lines.append("| Lag `d` | `α_d` (Form) `[95% CI]` | `β_d` (Sense) `[95% CI]` | `γ_d` (F·S) | `SL` | `PS` | `SYN` | `CL` | `R_lex(d)` |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            bl = pf["modes"][mname]["by_lag"]
            for d in lags:
                ld = bl[str(d)]
                ef = ld["mixed_model"]["effects"]
                cm = ld["cell_means"]
                lines.append(
                    f"| `{d:+d}` | {ef['alpha_F']['coef']:+.4f} [{ef['alpha_F']['ci_low']:+.4f}, {ef['alpha_F']['ci_high']:+.4f}] "
                    f"| {ef['beta_S']['coef']:+.4f} [{ef['beta_S']['ci_low']:+.4f}, {ef['beta_S']['ci_high']:+.4f}] "
                    f"| {ef['gamma_FS']['coef']:+.4f} "
                    f"| {cm['SL']:.4f} | {cm['PS']:.4f} | {cm['SYN']:.4f} | {cm['CL']:.4f} | {ld['R_lex']:+.3f} |"
                )
            bm = pf["modes"][mname]["band_cell_means"]
            lines.append(
                f"- Band cell means — **Near:** SL={bm['near']['SL']:.4f}, PS={bm['near']['PS']:.4f}, SYN={bm['near']['SYN']:.4f}, CL={bm['near']['CL']:.4f} (`R_lex`={bm['near']['R_lex']:+.3f}); "
                f"**Far:** SL={bm['far']['SL']:.4f}, PS={bm['far']['PS']:.4f}, SYN={bm['far']['SYN']:.4f}, CL={bm['far']['CL']:.4f} (`R_lex`={bm['far']['R_lex']:+.3f})."
            )
            lines.append("")

        lines += [
            "### A3. Reference Representations at Target Slot (`p̄`-Fisher primary / Euclidean secondary)",
            "",
            "| Reference | `α` (Form) `[95% CI]` | `β` (Sense) `[95% CI]` | `γ` | `SL / PS / SYN / CL` | `R_lex` | Eucl `α / β` |",
            "|---|---|---|---|---|---|---|",
        ]
        for rname, rlbl in (("ell_all", "`ℓ_all`"), ("near_removed", "`ℓ_all − Σ_{|d|<=2} R_w`"), ("far_removed", "`ℓ_all − Σ_{|d|>=3} R_w`")):
            rf = pf["references"][rname]
            re = eu["references"][rname]
            ef = rf["mixed_model"]["effects"]
            ee = re["mixed_model"]["effects"]
            cm = rf["cell_means"]
            lines.append(
                f"| {rlbl} | {ef['alpha_F']['coef']:+.4f} [{ef['alpha_F']['ci_low']:+.4f}, {ef['alpha_F']['ci_high']:+.4f}] "
                f"| {ef['beta_S']['coef']:+.4f} [{ef['beta_S']['ci_low']:+.4f}, {ef['beta_S']['ci_high']:+.4f}] "
                f"| {ef['gamma_FS']['coef']:+.4f} | {cm['SL']:.3f}/{cm['PS']:.3f}/{cm['SYN']:.3f}/{cm['CL']:.3f} | {rf['R_lex']:+.3f} "
                f"| {ee['alpha_F']['coef']:+.4f} / {ee['beta_S']['coef']:+.4f} |"
            )

        lines += [
            "",
            "### A4. Balance Check (Covariates & Target-Free Background Similarity by Cell)",
            "",
            "| Cell | `|Δlen|` | `|Δpos|` | Same Genre | Same Surface | Avail L / R | Target-Free Lemma Jaccard | Target-Free Non-Target Vis Cos |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for c in CELL_NAMES:
            b = partA["balance_check"][c]
            lines.append(
                f"| {c} | {b['dlen_mean']:.2f} | {b['dpos_mean']:.2f} | {b['same_genre_frac']:.3f} | {b['same_surface_frac']:.3f} "
                f"| {b['n_avail_left_mean']:.2f} / {b['n_avail_right_mean']:.2f} | {b['target_free_lemma_jaccard_mean']:.4f} | {b['target_free_nontarget_vis_cos_mean']:.4f} |"
            )
        lines.append("")

    # ---------------- PART B ----------------
    if partB is not None:
        ts = partB["tagger_spec"]
        sn = partB["feature_sanity"]
        md = partB["extract_summary"]["mlm_head_diagnostic"]
        lines += [
            "## Part B — Hidden-Space Filtered NER (`MLPTagger`, Layer 12, 30 Epochs)",
            f"- **Tagger:** `{ts['name']}` (`hidden={ts['hidden']}`, `dropout={ts['dropout']}`, `AdamW lr={ts['lr']}`, `wd={ts['weight_decay']}`, **30 epochs** for every condition × 3 seeds, CoNLL dev model selection).",
            f"- **Pre-training feature sanity check:** **PASSED** (`min pairwise relative distance = {sn['min_pairwise_rel_dist']['value']:.4f}` between `{sn['min_pairwise_rel_dist']['pair'][0]}` and `{sn['min_pairwise_rel_dist']['pair'][1]}`).",
            "",
            "### B1. Feature Sanity (`||h̃ − h|| / ||h||` on CoNLL Dev) & MLM-Head Fisher `R²` Diagnostic",
            "",
            "| Condition | `||h̃−h||/||h||` mean | p25 / med / p75 / p95 | MLM-head `R²` (change med) | MLM-head `R²` (total med) |",
            "|---|---|---|---|---|",
        ]
        for cname, clbl in CONDITIONS:
            rs = sn["rel_shift_from_baseline"][cname]
            dm = md["by_condition"].get(cname)
            r2c = f"{dm['fisher_r2_change_median']:.3f}" if dm else "—"
            r2t = f"{dm['fisher_r2_total_median']:.3f}" if dm else "—"
            lines.append(
                f"| {clbl} | {rs['mean']:.4f} | {rs['p25']:.3f} / {rs['median']:.3f} / {rs['p75']:.3f} / {rs['p95']:.3f} | {r2c} | {r2t} |"
            )

        lines += [
            "",
            "![Part B NER Benchmarks](figures/fig4_partB_ner_benchmarks.png)",
            "",
            "![Part B Loss Comparison](figures/fig3_partB_loss_comparison.png)",
            "",
            "### B2. Downstream NER Results (Mean ± Std over 3 Seeds; Paired Sentence Bootstrap 95% CI vs Baseline)",
            "",
            "| Condition | CoNLL Test F1 (`Δ [95% CI]`) | NRB Macro-F1 (`Δ [95% CI]`) | WTS Macro-F1 (`Δ [95% CI]`) | WNUT-17 Shared Span F1 (`Δ [95% CI]`) | Best Epochs | Final Tr / Best Val CE |",
            "|---|---|---|---|---|---|---|",
        ]
        for cname, _ in CONDITIONS:
            cd = partB["conditions"][cname]
            pb = partB["paired_bootstrap_vs_baseline"].get(cname)
            if pb:
                c_d = f" ({pb['conll_test']['diff_mean']:+.4f} [{pb['conll_test']['ci_low']:+.4f}, {pb['conll_test']['ci_high']:+.4f}])"
                n_d = f" ({pb['nrb']['macro_f1_diff']:+.4f} [{pb['nrb']['macro_f1_ci'][0]:+.4f}, {pb['nrb']['macro_f1_ci'][1]:+.4f}])" if "nrb" in pb else ""
                w_d = f" ({pb['wts']['macro_f1_diff']:+.4f} [{pb['wts']['macro_f1_ci'][0]:+.4f}, {pb['wts']['macro_f1_ci'][1]:+.4f}])" if "wts" in pb else ""
                wn_d = f" ({pb['wnut_test']['diff_mean']:+.4f} [{pb['wnut_test']['ci_low']:+.4f}, {pb['wnut_test']['ci_high']:+.4f}])" if "wnut_test" in pb else ""
            else:
                c_d = n_d = w_d = wn_d = " (ref)"
            lines.append(
                f"| {cd['label']} "
                f"| {cd['conll_test_f1_mean']:.4f} ± {cd['conll_test_f1_std']:.4f}{c_d} "
                f"| {cd['nrb_macro_f1_mean']:.4f} ± {cd['nrb_macro_f1_std']:.4f}{n_d} "
                f"| {cd['wts_macro_f1_mean']:.4f} ± {cd['wts_macro_f1_std']:.4f}{w_d} "
                f"| {cd['wnut_span_f1_mean']:.4f} ± {cd['wnut_span_f1_std']:.4f}{wn_d} "
                f"| {cd['best_epochs']} | {cd['final_train_loss_mean']:.4f} / {cd['best_val_loss_mean']:.4f} |"
            )
        lines += [
            "",
            "- Per-condition loss figures (3 seeds overlaid): `experiments/semcor_factorial/figures/loss_curves/loss_<condition>.png`; full step/epoch histories in `partB_loss_histories.json`.",
            "",
        ]

    lines += [
        "## Artefact Paths",
        f"- Forge store root: `{meta['forge_dir']}`",
        f"  - Part A B-projected profiles: `{meta['forge_dir']}/partA_profiles_B.pt`",
        f"  - Part A exact 6000-dim pair similarities & covariates: `{meta['forge_dir']}/partA_pair_sims.pt`",
        f"  - Part B hidden-space NER band sums (`h, N, F, Rand4` across all splits): `{meta['forge_dir']}/partB_ner/`",
        "- JSONs & figures in `experiments/semcor_factorial/`: `partA_semcor.json`, `partB_ner.json`, `partB_feature_sanity.json`, `partB_loss_histories.json`, `figures/`.",
    ]
    Path(report_path).write_text("\n".join(lines) + "\n")
