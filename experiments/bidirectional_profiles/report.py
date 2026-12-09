"""Figures (including per-condition NER loss curves) and report.md for bidirectional_profiles."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.bidirectional_profiles.mod3_analyses import CELL_NAMES, MODE_NAMES
from experiments.bidirectional_profiles.mod5_ner_eval import CONDITIONS


def make_all_figures(m3a, m3b, m5, loss_hists, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    # Fig 1: Module 3a — SWORDS per-d c(d) curves & rho comparison across modes
    if m3a is not None:
        lags = m3a["lags"]
        xl = np.arange(len(lags))
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
        c_cols = {"FORM": "#1f77b4", "MEANING": "#d62728", "PURE_FORM": "#2ca02c"}
        for ax, mname, title in zip(axes, MODE_NAMES, ("Receiver (visible)", "Emitter (visible)", "Emitter (masked)")):
            md = m3a["modes"][mname]["by_cell"]
            for cell in CELL_NAMES:
                meds = [md[cell]["c_F_by_lag"][str(d)]["median"] for d in lags]
                p25s = [md[cell]["c_F_by_lag"][str(d)]["p25"] for d in lags]
                p75s = [md[cell]["c_F_by_lag"][str(d)]["p75"] for d in lags]
                rho_m = md[cell]["rho"]["median"]
                ax.plot(xl, meds, "o-", color=c_cols[cell], ms=4, label=f"{cell} (rho={rho_m:.2f})")
                ax.fill_between(xl, p25s, p75s, color=c_cols[cell], alpha=0.12)
            ax.set_xticks(xl); ax.set_xticklabels([f"{d:+d}" for d in lags], fontsize=8)
            ax.set_title(f"3a SWORDS c(d): {title}")
            ax.set_xlabel("Offset d"); ax.set_ylabel("Normalized Fisher change c(d)")
            ax.grid(alpha=0.25); ax.legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / "fig1_m3a_swords_cd.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

    # Fig 2: Module 3b — CoarseWSD accuracy vs |d|, bands, and filtered references
    if m3b is not None:
        abs_d = [1, 2, 3, 4, 5, 6]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
        m_cols = {"recv_vis": "#1f77b4", "emit_vis": "#ff7f0e", "emit_msk": "#2ca02c"}
        for mname, lbl in (("recv_vis", "Receiver (vis)"), ("emit_vis", "Emitter (vis)"), ("emit_msk", "Emitter (msk)")):
            ys = [m3b["modes"][mname]["by_abs_d"][str(a)]["acc"]["mean"] for a in abs_d]
            lo = [m3b["modes"][mname]["by_abs_d"][str(a)]["acc"]["ci_low"] for a in abs_d]
            hi = [m3b["modes"][mname]["by_abs_d"][str(a)]["acc"]["ci_high"] for a in abs_d]
            axes[0].plot(abs_d, ys, "o-", color=m_cols[mname], label=lbl)
            axes[0].fill_between(abs_d, lo, hi, color=m_cols[mname], alpha=0.14)
        maj = m3b["majority_baseline"]["mean"]
        axes[0].axhline(maj, color="#222", ls=":", lw=1.2, label=f"Majority ({maj:.3f})")
        axes[0].set_title("3b CoarseWSD-20: 5-fold balanced probe vs |d|")
        axes[0].set_xlabel("|d|"); axes[0].set_ylabel("Word-mean accuracy")
        axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

        # Panel B: Bands + Reference readouts
        bar_lbls = [
            "Maj", "R near", "R far", "Ev near", "Ev far", "Em near", "Em far",
            "ell_all", "ell-near", "ell-far",
        ]
        bar_vals = [
            maj,
            m3b["modes"]["recv_vis"]["bands"]["near_sum"]["acc"]["mean"],
            m3b["modes"]["recv_vis"]["bands"]["far_sum"]["acc"]["mean"],
            m3b["modes"]["emit_vis"]["bands"]["near_sum"]["acc"]["mean"],
            m3b["modes"]["emit_vis"]["bands"]["far_sum"]["acc"]["mean"],
            m3b["modes"]["emit_msk"]["bands"]["near_sum"]["acc"]["mean"],
            m3b["modes"]["emit_msk"]["bands"]["far_sum"]["acc"]["mean"],
            m3b["references"]["ell_all"]["acc"]["mean"],
            m3b["references"]["near_filtered"]["acc"]["mean"],
            m3b["references"]["far_filtered"]["acc"]["mean"],
        ]
        bar_cols = ["#999", "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#9467bd", "#d62728", "#8c564b"]
        xb = np.arange(len(bar_lbls))
        axes[1].bar(xb, bar_vals, color=bar_cols)
        axes[1].set_xticks(xb); axes[1].set_xticklabels(bar_lbls, rotation=32, ha="right", fontsize=8)
        axes[1].set_title("3b CoarseWSD-20: Bands & Filtered References")
        axes[1].set_ylabel("Word-mean accuracy"); axes[1].grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p = fig_dir / "fig2_m3b_coarsewsd.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

    # Fig 3 + Per-condition loss curves for Module 5
    if m5 is not None and loss_hists is not None:
        lc_dir = fig_dir / "loss_curves"
        lc_dir.mkdir(parents=True, exist_ok=True)

        # 3a) One figure per condition (seeds overlaid: train step loss, epoch train/val loss, val F1)
        for cname, clabel in CONDITIONS:
            if cname not in loss_hists:
                continue
            hists = loss_hists[cname]
            fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.9))
            for s_i, h in enumerate(hists):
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

        # 3b) One comparison figure across all conditions on mean curves
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        cmap = plt.get_cmap("tab20")
        for idx_c, (cname, clabel) in enumerate(CONDITIONS):
            if cname not in loss_hists:
                continue
            hists = loss_hists[cname]
            max_e = max(len(h["train_loss_per_epoch"]) for h in hists)
            tr_m = [np.mean([h["train_loss_per_epoch"][e] for h in hists if e < len(h["train_loss_per_epoch"])]) for e in range(max_e)]
            vl_m = [np.mean([h["val_loss_per_epoch"][e] for h in hists if e < len(h["val_loss_per_epoch"])]) for e in range(max_e)]
            vf_m = [np.mean([h["val_f1_per_epoch"][e] for h in hists if e < len(h["val_f1_per_epoch"])]) for e in range(max_e)]
            eps = np.arange(1, max_e + 1)
            lw = 2.2 if cname in ("baseline_t", "near_1.0", "ref_hidden_h") else 1.3
            col = cmap(idx_c % 20)
            axes[0].plot(eps, tr_m, color=col, lw=lw, label=clabel)
            axes[1].plot(eps, vl_m, color=col, lw=lw, label=clabel)
            axes[2].plot(eps, vf_m, color=col, lw=lw, label=clabel)
        axes[0].set_title("Mean Train Loss per Epoch"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("CE loss"); axes[0].grid(alpha=0.25)
        axes[1].set_title("Mean Val Loss per Epoch"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("CE loss"); axes[1].grid(alpha=0.25)
        axes[2].set_title("Mean Val seqeval F1 per Epoch"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Dev F1"); axes[2].grid(alpha=0.25)
        axes[2].legend(fontsize=7, loc="lower right", ncol=2)
        fig.tight_layout()
        p = fig_dir / "fig3_m5_loss_comparison.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

        # 3c) NER Benchmark summary bar chart (CoNLL test, NRB, WTS)
        fig, ax = plt.subplots(figsize=(13.5, 4.8))
        cnames = [c for c, _ in CONDITIONS if c in m5["conditions"]]
        clbls = [m5["conditions"][c]["label"] for c in cnames]
        x = np.arange(len(cnames)); w = 0.26
        ax.bar(x - w, [m5["conditions"][c]["conll_test_f1_mean"] for c in cnames], w, label="CoNLL test (seqeval F1)", color="#1f77b4")
        ax.bar(x, [m5["conditions"][c]["nrb_macro_f1_mean"] for c in cnames], w, label="NRB (Macro-F1)", color="#ff7f0e")
        ax.bar(x + w, [m5["conditions"][c]["wts_macro_f1_mean"] for c in cnames], w, label="WTS (Macro-F1)", color="#2ca02c")
        ax.set_xticks(x); ax.set_xticklabels(clbls, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("F1 score"); ax.set_title("Module 5: Downstream NER on CoNLL test, NRB, and WTS")
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.5)
        fig.tight_layout()
        p = fig_dir / "fig4_m5_ner_benchmarks.png"
        fig.savefig(p, dpi=150); plt.close(fig); generated.append(str(p))

    return generated


def write_report(m0, m1, m2, m3a, m3b, m3c, m4, m5, errors, meta, report_path):
    lines = [
        "# Bidirectional Marginalised Profiles (`bidirectional_profiles`)",
        "",
        "## Executive Summary & Run Audit",
        f"- **Model & precision:** `bert-base-cased`, `fp16` forward passes, `float64` probability/log-prob/Fisher algebra; shared support $|S| = {meta['support_size']}$ and 1024-dim PCA basis `B` from `{meta['source_run']}`.",
        f"- **Total runtime:** {meta['total_seconds'] / 3600:.2f} h ({meta['total_seconds'] / 60:.1f} min).",
        f"- **Forge artefact directory:** `{meta['forge_dir']}`.",
    ]
    if errors:
        lines.append(f"- **Module errors recorded:** {list(errors.keys())} (see `errors.json`).")
    else:
        lines.append("- **Module status:** All modules completed with zero errors.")
    lines.append("")

    # Verdict Section upfront
    lines.append("## Verdict")
    if m3a is not None:
        bits = []
        for mname in MODE_NAMES:
            md = m3a["modes"][mname]
            rf = md["by_cell"]["FORM"]["rho"]["median"]
            rm = md["by_cell"]["MEANING"]["rho"]["median"]
            rp = md["by_cell"]["PURE_FORM"]["rho"]["median"]
            mm = md["mixed_model_log_rho"]
            p_fm = mm["effects"].get("FORM_minus_MEANING", {}).get("p_value", float("nan")) if mm.get("ok") else float("nan")
            bits.append(f"`{mname}`: median ρ FORM={rf:.3f}, PURE-FORM={rp:.3f}, MEANING={rm:.3f} (mixed-model FORM−MEANING p={p_fm:.3g})")
        lines.append("- **3a (SWORDS form vs meaning separation via ρ):** " + "; ".join(bits) + ".")
    else:
        lines.append("- **3a (SWORDS):** skipped or failed.")

    if m3b is not None:
        maj = m3b["majority_baseline"]["mean"]
        ea = m3b["references"]["ell_all"]["acc"]["mean"]
        nf = m3b["references"]["near_filtered"]["acc"]["mean"]
        ff = m3b["references"]["far_filtered"]["acc"]["mean"]
        rn = m3b["modes"]["recv_vis"]["bands"]["near_sum"]["acc"]["mean"]
        rf = m3b["modes"]["recv_vis"]["bands"]["far_sum"]["acc"]["mean"]
        en = m3b["modes"]["emit_msk"]["bands"]["near_sum"]["acc"]["mean"]
        ef = m3b["modes"]["emit_msk"]["bands"]["far_sum"]["acc"]["mean"]
        lines.append(
            f"- **3b (CoarseWSD-20 sense recovery):** majority={maj:.3f}; `ell_all`={ea:.3f}; "
            f"**near-filtered (`ell_all − near`, far-kept)={nf:.3f}** vs far-filtered (`ell_all − far`)={ff:.3f}; "
            f"bands: `recv_vis` near={rn:.3f}/far={rf:.3f}, `emit_msk` near={en:.3f}/far={ef:.3f}."
        )
    else:
        lines.append("- **3b (CoarseWSD-20):** skipped or failed.")

    if m5 is not None:
        base = m5["conditions"]["baseline_t"]
        cands = ["near_0.5", "near_1.0", "far_0.5", "far_1.0", "both_0.5", "both_1.0"]
        ctrls = ["ctrl_reverse", "ctrl_random_offsets", "ctrl_uniform_shrink"]
        best_nrb = max(cands, key=lambda c: m5["conditions"][c]["nrb_macro_f1_mean"])
        best_ctrl_nrb = max(ctrls, key=lambda c: m5["conditions"][c]["nrb_macro_f1_mean"])
        bn = m5["conditions"][best_nrb]
        bc = m5["conditions"][best_ctrl_nrb]
        lines.append(
            f"- **Module 5 (Downstream NER, λ={m5['chosen_ridge_lambda']}):** baseline `t` CoNLL={base['conll_test_f1_mean']:.4f}, "
            f"NRB={base['nrb_macro_f1_mean']:.4f}, WTS={base['wts_macro_f1_mean']:.4f}. "
            f"Best `(α, γ)` on NRB is `{best_nrb}` (CoNLL={bn['conll_test_f1_mean']:.4f}, NRB={bn['nrb_macro_f1_mean']:.4f}, WTS={bn['wts_macro_f1_mean']:.4f}) "
            f"vs best control `{best_ctrl_nrb}` (NRB={bc['nrb_macro_f1_mean']:.4f}, WTS={bc['wts_macro_f1_mean']:.4f})."
        )
    else:
        lines.append("- **Module 5 (Downstream NER):** skipped or failed.")
    lines.append("")

    # Module 0
    if m0 is not None:
        lines += [
            "## Module 0 — Dataset & Throughput Audit",
            f"- **Downloads performed:** {m0['downloads_performed'] or 'None (all datasets local/cached)'}.",
            f"- **GPU fp16 throughput:** {m0['gpu_throughput']['seq_per_sec']:.0f} seq/s (batch={m0['gpu_throughput']['batch_size']}, L={m0['gpu_throughput']['seq_len']}; `marginal_expansion` ref ~5,400 seq/s).",
            f"- **SWORDS:** dev={m0['swords']['dev']['targets']} targets ({m0['swords']['dev']['substitutes']} subs), test={m0['swords']['test']['targets']} targets ({m0['swords']['test']['substitutes']} subs).",
            f"- **CoarseWSD-20:** {m0['coarsewsd20']['n_words']} words, {m0['coarsewsd20']['total_instances']} total instances.",
            f"- **CoNLL-2003:** train={m0['conll2003']['train']['sentences']} sents ({m0['conll2003']['train']['tokens']} toks), dev={m0['conll2003']['validation']['sentences']} ({m0['conll2003']['validation']['tokens']}), test={m0['conll2003']['test']['sentences']} ({m0['conll2003']['test']['tokens']}).",
            f"- **NRB:** {m0['nrb'].get('sentences', 0)} sents ({m0['nrb'].get('tokens', 0)} toks, tags={m0['nrb'].get('annotated_entity_tags', {})}).",
            f"- **WTS:** {m0['wts'].get('sentences', 0)} sents ({m0['wts'].get('tokens', 0)} toks, tags={m0['wts'].get('annotated_entity_tags', {})}).",
            "",
        ]

    # Module 1 + Module 3a
    if m1 is not None:
        bi = m1["build_info"]
        lines += [
            "## Module 1 & 3a — SWORDS: Form vs Meaning Switches",
            f"- **Completed:** {m1['n_instances_completed']} instances (`K={m1['K_used']}`, pilot reduction: `{m1['pilot_info']['reduction']}`).",
            f"- **Version counts:** { {k: v for k, v in bi['counts'].items() if k.startswith('ver_')} }; PURE-FORM breakdown: {bi['pure_form_breakdown']}.",
            f"- **Thresholds & matching:** FORM acceptability `>= {bi['form_score_threshold']}` (fallback `{bi['form_score_fallback']}`); MEANING `score == 0`, same WordNet POS, matched by `{bi['meaning_freq_source']}` (median |Δ log-freq| = {bi['meaning_log_freq_gap_median']:.3f}).",
            f"- **Multi-WP skip rate (receiver neighbors):** {m1['recv_multi_wp_skip_frac']*100:.2f}%; mean `q`-mass covered: recv={m1['qmass_recv_mean']:.4f}, emit_vis={m1['qmass_emit_vis_mean']:.4f}, emit_msk={m1['qmass_emit_msk_mean']:.4f}.",
            "",
        ]
    if m3a is not None:
        lines += [
            "![Module 3a SWORDS c(d)](figures/fig1_m3a_swords_cd.png)",
            "",
            "### 3a Summary: `ρ = median_{|d|<=2} c(d) / median_{|d|>=3} c(d)` & REML Mixed Model `log ρ ~ cell + (1 | instance)`",
            "",
            "| Direction / Readout | FORM ρ med (IQR) [boot 95% CI] | PURE-FORM ρ med (IQR) [boot CI] | MEANING ρ med (IQR) [boot CI] | REML β(FORM−MEANING) (p) | REML β(PURE−MEANING) (p) |",
            "|---|---|---|---|---|---|",
        ]
        for mname in MODE_NAMES:
            md = m3a["modes"][mname]
            bc = md["by_cell"]
            mm = md["mixed_model_log_rho"]
            ef_fm = mm["effects"].get("FORM_minus_MEANING", {}) if mm.get("ok") else {}
            ef_pm = mm["effects"].get("PURE_FORM_minus_MEANING", {}) if mm.get("ok") else {}
            def _fmt_rho(d):
                ci = d["boot_ci95_median"]
                return f"{d['median']:.3f} ({d['p25']:.2f}–{d['p75']:.2f}) [{ci[0]:.2f}, {ci[1]:.2f}] (n={d['n']})"
            lines.append(
                f"| `{mname}` | {_fmt_rho(bc['FORM']['rho'])} | {_fmt_rho(bc['PURE_FORM']['rho'])} | {_fmt_rho(bc['MEANING']['rho'])} "
                f"| {ef_fm.get('coef', float('nan')):+.3f} (p={ef_fm.get('p_value', float('nan')):.2g}) "
                f"| {ef_pm.get('coef', float('nan')):+.3f} (p={ef_pm.get('p_value', float('nan')):.2g}) |"
            )

        lines += ["", "Cosine p25-norm filter counts (kept / excluded at `<= p25(offset)`):"]
        for mname in MODE_NAMES:
            bc = m3a["modes"][mname]["by_cell"]
            lines.append(
                f"- `{mname}`: " + ", ".join(f"{c} kept={bc[c]['cos_p25_kept']} / excl={bc[c]['cos_p25_excluded']}" for c in CELL_NAMES)
            )
        lines += ["", "Mean category-share shift `Δ(cat_pos)` (near `|d|<=2` / far `|d|>=3`) for `[form, samePOS, diffPOS, unk]`:"]
        for mname in MODE_NAMES:
            bc = m3a["modes"][mname]["by_cell"]
            for c in CELL_NAMES:
                dn = [round(x, 4) for x in bc[c]["cat_pos_delta_near_mean"]]
                df = [round(x, 4) for x in bc[c]["cat_pos_delta_far_mean"]]
                lines.append(f"- `{mname}` / {c}: near={dn}, far={df}")
        lines.append("")

    # Module 2 + Module 3b
    if m2 is not None:
        lines += [
            "## Module 2 & 3b — CoarseWSD-20: Sense Probing by Offset & Band",
            f"- **Completed:** {m2['n_instances_completed']} instances across 20 words (`per_sense_cap={m2['sample_info']['per_sense_cap']}`, `K={m2['K_used']}`, pilot reduction: `{m2['pilot_info']['reduction']}`).",
            f"- **Multi-WP skip rate (receiver neighbors):** {m2['recv_multi_wp_skip_frac']*100:.2f}%; mean `q`-mass: recv={m2['qmass_recv_mean']:.4f}, emit_vis={m2['qmass_emit_vis_mean']:.4f}, emit_msk={m2['qmass_emit_msk_mean']:.4f}.",
            "",
        ]
    if m3b is not None:
        lines += [
            "![Module 3b CoarseWSD](figures/fig2_m3b_coarsewsd.png)",
            "",
            f"Word-mean 5-fold balanced logistic probe accuracy across {m3b['n_words']} words (word-level bootstrap 95% CI). Majority baseline = **{m3b['majority_baseline']['mean']:.4f}** [{m3b['majority_baseline']['ci_low']:.4f}, {m3b['majority_baseline']['ci_high']:.4f}].",
            "",
            "| Feature / Offset | `recv_vis` Acc [95% CI] | `emit_vis` Acc [95% CI] | `emit_msk` Acc [95% CI] |",
            "|---|---|---|---|",
        ]
        for ad in range(1, 7):
            sa = str(ad)
            row = [f"`|d| = {ad}`"]
            for mname in MODE_NAMES:
                d = m3b["modes"][mname]["by_abs_d"][sa]["acc"]
                row.append(f"{d['mean']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]")
            lines.append("| " + " | ".join(row) + " |")
        for bname, blbl in (("near_sum", "**Near band (`Σ_{|d|<=2}`)**"), ("far_sum", "**Far band (`Σ_{|d|>=3}`)**")):
            row = [blbl]
            for mname in MODE_NAMES:
                d = m3b["modes"][mname]["bands"][bname]["acc"]
                row.append(f"{d['mean']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]")
            lines.append("| " + " | ".join(row) + " |")
        lines += [
            "",
            "Reference representations at `w`'s slot:",
            "",
            "| Reference | Word-mean Acc [95% CI] | Balanced Acc [95% CI] | Gain over majority |",
            "|---|---|---|---|",
        ]
        for rname, rlbl in (
            ("ell_all", "`ell_all` (full visible)"),
            ("near_filtered", "`ell_all − Σ_{|d|<=2} R_w(d)` (near-filtered, far-kept)"),
            ("far_filtered", "`ell_all − Σ_{|d|>=3} R_w(d)` (far-filtered, near-kept)"),
        ):
            rd = m3b["references"][rname]
            lines.append(
                f"| {rlbl} | {rd['acc']['mean']:.4f} [{rd['acc']['ci_low']:.4f}, {rd['acc']['ci_high']:.4f}] "
                f"| {rd['bal_acc']['mean']:.4f} [{rd['bal_acc']['ci_low']:.4f}, {rd['bal_acc']['ci_high']:.4f}] "
                f"| {rd['gain_over_maj']['mean']:+.4f} |"
            )
        lines.append("")

    # Module 3c
    if m3c is not None:
        lines += ["## Module 3c — Offset-Wise Power-Law Fits `log(KL(d) + ε) ≈ a − b log|d|`", ""]
        if "swords" in m3c:
            lines += ["SWORDS median slope `b` and median `R²` (left / right):", ""]
            lines += ["| Mode | Cell | Left `b` (med `R²`) | Right `b` (med `R²`) |", "|---|---|---|---|"]
            for mname in MODE_NAMES:
                for c in ("ORIG", *CELL_NAMES):
                    d = m3c["swords"][mname]["by_cell"][c]
                    lines.append(f"| `{mname}` | {c} | {d['left_b_med']:.3f} ({d['left_r2_med']:.3f}) | {d['right_b_med']:.3f} ({d['right_r2_med']:.3f}) |")
            lines.append("")
        if "coarsewsd" in m3c:
            lines += ["CoarseWSD median slope `b`, median `R²`, and median within-word cross-sense `b` spread:", ""]
            for mname in MODE_NAMES:
                d = m3c["coarsewsd"][mname]
                lines.append(
                    f"- `{mname}`: left `b`={d['left_b_med']:.3f} (`R²`={d['left_r2_med']:.3f}), "
                    f"right `b`={d['right_b_med']:.3f} (`R²`={d['right_r2_med']:.3f}), "
                    f"within-word sense `b` spread={d['within_word_sense_b_spread_med']:.3f}."
                )
            lines.append("")

    # Module 4 + Module 5
    if m4 is not None:
        lines += [
            "## Module 4 & 5 — Filtered Word Representations for Downstream NER",
            f"- **Compute:** `K={m4['K_used']}`, solver=`{m4['solver']}`, pilot reduction: `{m4['pilot_info']['reduction']}`.",
            "- **Split coverage:** " + ", ".join(
                f"{sp}: {d['sentences']} sents / {d['tokens']} toks (skip {d['multi_wp_skip_frac']*100:.1f}%)"
                for sp, d in m4["splits"].items()
            ) + ".",
            "",
        ]
    if m5 is not None:
        lines += [
            f"- **Ridge λ selection on CoNLL dev (using `(1, 0)`):** chosen **`λ = {m5['chosen_ridge_lambda']}`**.",
            "  - Dev grid: " + ", ".join(
                f"λ={k}: dev F1={v['dev_f1_near1']:.4f}, Fisher R²(change N)={v['dev_fisher_r2_change_N_median']:.3f}, R²(total)={v['dev_fisher_r2_total_N_median']:.3f}"
                for k, v in m5["ridge_selection_dev"].items()
            ) + ".",
            "",
            "![Module 5 NER Benchmarks](figures/fig4_m5_ner_benchmarks.png)",
            "",
            "![Module 5 Loss Comparison](figures/fig3_m5_loss_comparison.png)",
            "",
            "### Benchmark Results (Mean ± Std over 3 Seeds; Paired Sentence Bootstrap 95% CI vs `baseline (0, 0)`)",
            "",
            "| Condition | CoNLL Test F1 (Δ vs base [95% CI]) | NRB Macro-F1 (Δ [95% CI]) | NRB 3-way F1 | WTS Macro-F1 (Δ [95% CI]) | WTS 3-way F1 | Best Epochs |",
            "|---|---|---|---|---|---|---|",
        ]
        for cname, _ in CONDITIONS:
            if cname not in m5["conditions"]:
                continue
            cd = m5["conditions"][cname]
            pb = m5["paired_bootstrap_vs_baseline"].get(cname)
            if pb:
                c_diff = f" ({pb['conll_test']['diff_mean']:+.4f} [{pb['conll_test']['ci_low']:+.4f}, {pb['conll_test']['ci_high']:+.4f}])"
                n_diff = f" ({pb['nrb']['macro_f1_diff']:+.4f} [{pb['nrb']['macro_f1_ci'][0]:+.4f}, {pb['nrb']['macro_f1_ci'][1]:+.4f}])" if "nrb" in pb else ""
                w_diff = f" ({pb['wts']['macro_f1_diff']:+.4f} [{pb['wts']['macro_f1_ci'][0]:+.4f}, {pb['wts']['macro_f1_ci'][1]:+.4f}])" if "wts" in pb else ""
            else:
                c_diff = n_diff = w_diff = " (ref)"
            lines.append(
                f"| {cd['label']} "
                f"| {cd['conll_test_f1_mean']:.4f} ± {cd['conll_test_f1_std']:.4f}{c_diff} "
                f"| {cd['nrb_macro_f1_mean']:.4f} ± {cd['nrb_macro_f1_std']:.4f}{n_diff} "
                f"| {cd['nrb_con3_f1_mean']:.4f} "
                f"| {cd['wts_macro_f1_mean']:.4f} ± {cd['wts_macro_f1_std']:.4f}{w_diff} "
                f"| {cd['wts_con3_f1_mean']:.4f} "
                f"| {cd['best_epochs']} |"
            )

        lines += [
            "",
            "### Loss Curves & Overfitting Diagnostics",
            "- Per-condition loss figures (all 3 seeds overlaid) saved under `experiments/bidirectional_profiles/figures/loss_curves/loss_<condition>.png`; full step/epoch histories in `module5_loss_histories.json`.",
            "- Final train CE loss vs best val CE loss (mean across seeds): "
            + ", ".join(
                f"`{c}`: tr={m5['conditions'][c]['final_train_loss_mean']:.4f} / val={m5['conditions'][c]['best_val_loss_mean']:.4f}"
                for c, _ in CONDITIONS if c in m5["conditions"]
            ) + ".",
            "",
        ]

    # Artefact paths
    lines += [
        "## Artefact Paths",
        f"- Forge store root: `{meta['forge_dir']}`",
        f"  - Module 1 SWORDS profiles: `{meta['forge_dir']}/module1_swords.pt`",
        f"  - Module 2 CoarseWSD-20 profiles: `{meta['forge_dir']}/module2_coarsewsd.pt`",
        f"  - Module 3c power-law fits: `{meta['forge_dir']}/module3c_powerlaw_fits.pt`",
        f"  - Module 4 NER splits (`conll_train/dev/test`, `nrb`, `wts`): `{meta['forge_dir']}/module4_ner/`",
        "- Per-module JSONs & figures in `experiments/bidirectional_profiles/`: `module0_audit.json`, `module1_swords.json`, `module2_coarsewsd.json`, `module3_analyses.json`, `module4_ner_compute.json`, `module5_ner_eval.json`, `module5_loss_histories.json`, `figures/`.",
    ]

    Path(report_path).write_text("\n".join(lines) + "\n")
