"""Figures and report.md writer for interaction_expansion (T1-T5 + Verdict)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figures(t1, t2, t3, t4, t5, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    lags = t3["lags"]
    x_l = np.asarray(lags, dtype=np.float64)

    # Fig 1: T1 masking vs marginalising + T2 truncation error R_k & per-order energy
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    x1 = np.arange(2)
    fcos = [t1["singles"]["fisher_cos"]["mean"], t1["pairs"]["fisher_cos"]["mean"]]
    frel = [t1["singles"]["fisher_rel_err"]["mean"], t1["pairs"]["fisher_rel_err"]["mean"]]
    ax1.bar(x1 - 0.18, fcos, 0.35, color="#2563eb", label="Fisher cos")
    ax1.bar(x1 + 0.18, frel, 0.35, color="#ea580c", label="Fisher rel err")
    ax1.axhline(0.8, color="#2563eb", ls="--", lw=1, alpha=0.6)
    ax1.axhline(0.3, color="#ea580c", ls="--", lw=1, alpha=0.6)
    ax1.set_xticks(x1); ax1.set_xticklabels(["Singles (n=300)", "Pairs (n=150)"])
    ax1.set_title("T1: Masking vs Marginalising"); ax1.legend(frameon=False, fontsize=8.5); ax1.grid(axis="y", alpha=0.25)

    ks = np.arange(1, 9)
    ax2.plot(ks, t2["overall"]["R_k_fisher_mean"], "o-", color="#2563eb", lw=2, label="Overall Fisher R_k")
    ax2.plot(ks, t2["overall"]["R_k_euclid_mean"], "s--", color="#6b7280", lw=1.6, label="Overall Euclid R_k")
    for st, col in (("function", "#16a34a"), ("content", "#ea580c"), ("proper", "#dc2626")):
        ax2.plot(ks, t2["by_stratum"][st]["R_k_fisher_mean"], lw=1.3, alpha=0.8, color=col, label=f"{st} (F)")
    ax2.axhline(0.10, color="#dc2626", ls=":", lw=1.2, label="0.10 guide")
    ax2.set_xticks(ks); ax2.set_xlabel("Max order k"); ax2.set_ylabel("Truncation error R_k")
    ax2.set_title("T2: Truncation Error by Order"); ax2.legend(frameon=False, fontsize=8); ax2.grid(alpha=0.25)

    ax3.bar(ks, t2["overall"]["order_energy_fisher_norm_by_dW"], color="#2563eb", alpha=0.85)
    ax3.set_xticks(ks); ax3.set_xlabel("Order k"); ax3.set_ylabel("Σ_{|S|=k} ||φ_S||²_F / ||Δ_W||²_F")
    ax3.set_title("T2: Normalized Per-Order Energy (Non-Orthogonal)"); ax3.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_t1_t2.png", dpi=150); plt.close(fig)

    # Fig 2: T3 own-term alpha_d, interaction residual, and pairwise heatmap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.7))
    a_m = [t3["by_lag"][str(d)]["alpha_fisher"]["mean"] for d in lags]
    a_lo = [t3["by_lag"][str(d)]["alpha_fisher"]["ci95"][0] for d in lags]
    a_hi = [t3["by_lag"][str(d)]["alpha_fisher"]["ci95"][1] for d in lags]
    r_m = [t3["by_lag"][str(d)]["resid_fisher"]["mean"] for d in lags]
    r_lo = [t3["by_lag"][str(d)]["resid_fisher"]["ci95"][0] for d in lags]
    r_hi = [t3["by_lag"][str(d)]["resid_fisher"]["ci95"][1] for d in lags]
    ax1.errorbar(x_l, a_m, yerr=[np.asarray(a_m) - np.asarray(a_lo), np.asarray(a_hi) - np.asarray(a_m)], fmt="o-", color="#2563eb", lw=1.8, capsize=3, label="α_d = <φ_d, LOO_d>_F / ||LOO_d||²_F")
    ax1.errorbar(x_l, r_m, yerr=[np.asarray(r_m) - np.asarray(r_lo), np.asarray(r_hi) - np.asarray(r_m)], fmt="s-", color="#dc2626", lw=1.8, capsize=3, label="Resid ||LOO_d - φ_d||_F / ||LOO_d||_F")
    ax1.axvline(0, color="gray", ls=":"); ax1.set_xticks(lags); ax1.set_xlabel("Signed lag d")
    ax1.set_title("T3: Own-Term Share vs Interaction Residual"); ax1.legend(frameon=False, fontsize=8.5); ax1.grid(alpha=0.25)

    mat = np.zeros((len(lags), len(lags)), dtype=np.float64)
    for i, da in enumerate(lags):
        for j, db in enumerate(lags):
            if i < j:
                val = t3["pairwise"][f"({da:+d},{db:+d})"]["norm_ratio_to_singles"]
                mat[i, j] = mat[j, i] = val
    im = ax2.imshow(mat, cmap="viridis", vmin=0)
    ax2.set_xticks(range(len(lags))); ax2.set_yticks(range(len(lags)))
    ax2.set_xticklabels(lags); ax2.set_yticklabels(lags)
    ax2.set_title("T3: Normalized Pairwise ||φ_{d,d'}||_F / mean(||φ_d||,||φ_{d'}||)")
    fig.colorbar(im, ax=ax2, shrink=0.85)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_t3_interactions.png", dpi=150); plt.close(fig)

    # Fig 3: T4 ±4 vs ±6 stability + T5 form vs diff-lemma shifts
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    c46 = [t4["by_lag"][str(d)]["fisher_cos_mean"] for d in lags]
    nr46 = [t4["by_lag"][str(d)]["norm_ratio_6_over_4_mean"] for d in lags]
    ax1.plot(x_l, c46, "o-", color="#2563eb", lw=1.9, label="Fisher cos (±4 vs ±6)")
    ax1.plot(x_l, nr46, "s--", color="#ea580c", lw=1.8, label="Norm ratio ||φ_6|| / ||φ_4||")
    ax1.axhline(0.8, color="#2563eb", ls=":", lw=1); ax1.axhline(1.0, color="#ea580c", ls=":", lw=1)
    ax1.axvline(0, color="gray", ls=":"); ax1.set_xticks(lags); ax1.set_xlabel("Signed lag d")
    ax1.set_title("T4: Single-Term Stability (±4 vs ±6)"); ax1.legend(frameon=False, fontsize=8.5); ax1.grid(alpha=0.25)

    for ax, st, title in ((ax2, "content", "T5 (Content Focals): +δp Category Shares"), (ax3, "function", "T5 (Function Focals): +δp Category Shares")):
        blk = t5["by_stratum"][st]
        for cat, col, lbl in (
            ("form_variant", "#dc2626", "Form variant"),
            ("diff_lemma_same_pos", "#2563eb", "Diff lemma, same POS"),
            ("diff_lemma_diff_pos", "#16a34a", "Diff lemma, diff POS"),
            ("unknown", "#9ca3af", "Unknown"),
        ):
            y = [blk["by_lag"][str(d)]["pos"][cat] * 100 for d in lags]
            ax.plot(x_l, y, "o-", color=col, lw=1.8, label=lbl)
        ax.axvline(0, color="gray", ls=":"); ax.set_xticks(lags); ax.set_xlabel("Signed lag d")
        ax.set_ylabel("Share of Σ|δp+| (%)"); ax.set_title(title); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_t4_t5.png", dpi=150); plt.close(fig)


def write_report(t1, t2, t3, t4, t5, meta_info, report_path):
    lags = t3["lags"]

    # Module pass/fail/unclear evaluation against prompt guidance
    t1_sc, t1_sr = t1["singles"]["fisher_cos"]["mean"], t1["singles"]["fisher_rel_err"]["mean"]
    t1_pc, t1_pr = t1["pairs"]["fisher_cos"]["mean"], t1["pairs"]["fisher_rel_err"]["mean"]
    t1_status = "PASS" if (t1_sc >= 0.80 and t1_sr <= 0.35 and t1_pc >= 0.65) else ("FAIL" if (t1_sc < 0.70 or t1_sr > 0.50 or t1_pc < 0.50) else "UNCLEAR")

    r1_f, r2_f = t2["overall"]["R_k_fisher_mean"][0], t2["overall"]["R_k_fisher_mean"][1]
    t2_status = "PASS" if r2_f <= 0.10 else ("FAIL" if r2_f > 0.25 else "UNCLEAR")

    sl_a = t3["alpha_fisher_slope_vs_absd"]
    sl_r = t3["resid_fisher_slope_vs_absd"]
    t3_status = "PASS" if (sl_a["ci95"][1] < 0 and sl_r["ci95"][0] > 0) else ("FAIL" if (sl_a["slope"] >= 0 or sl_r["slope"] <= 0) else "UNCLEAR")

    t4_c, t4_nr = t4["overall_fisher_cos_mean"], t4["overall_norm_ratio_median"]
    t4_status = "PASS" if (t4_c >= 0.80 and 0.80 <= t4_nr <= 1.25) else ("FAIL" if (t4_c < 0.70 or t4_nr < 0.65 or t4_nr > 1.50) else "UNCLEAR")

    # T5 content focals: form share at |d|=1 vs |d|=4 and diff-lemma share at |d|=1 vs |d|=4
    c_blk = t5["by_stratum"]["content"]["by_lag"]
    form_d1 = 0.5 * (c_blk["-1"]["pos"]["form_variant"] + c_blk["1"]["pos"]["form_variant"])
    form_d4 = 0.5 * (c_blk["-4"]["pos"]["form_variant"] + c_blk["4"]["pos"]["form_variant"])
    diff_d1 = 0.5 * (c_blk["-1"]["pos"]["diff_lemma_same_pos"] + c_blk["-1"]["pos"]["diff_lemma_diff_pos"] + c_blk["1"]["pos"]["diff_lemma_same_pos"] + c_blk["1"]["pos"]["diff_lemma_diff_pos"])
    diff_d4 = 0.5 * (c_blk["-4"]["pos"]["diff_lemma_same_pos"] + c_blk["-4"]["pos"]["diff_lemma_diff_pos"] + c_blk["4"]["pos"]["diff_lemma_same_pos"] + c_blk["4"]["pos"]["diff_lemma_diff_pos"])
    t5_status = "PASS" if (form_d4 < form_d1 - 0.02 and diff_d4 > diff_d1 + 0.02) else ("FAIL" if (form_d4 >= form_d1 or diff_d4 <= diff_d1) else "UNCLEAR")

    if t2_status == "FAIL":
        overall_verdict = "NOT PRODUCTIVE"
    elif t1_status == "PASS" and t2_status == "PASS" and t4_status == "PASS":
        overall_verdict = "WORTH BUILDING ON" if (t3_status == "PASS" or t5_status == "PASS") else "PRODUCTIVE"
    else:
        overall_verdict = "NOT PRODUCTIVE (failed/unclear prerequisites: " + ", ".join(
            k for k, v in (("T1", t1_status), ("T2", t2_status), ("T4", t4_status)) if v != "PASS"
        ) + ")"

    lines = [
        "# Interaction Expansion (Möbius / Harsanyi Decomposition of Off-Focal Log-Probabilities)",
        "",
        "## Setup & Notes",
        "",
        f"- **Model & precision:** `bert-base-cased` (eval mode, `fp16` forward passes; float64 Fisher inner products & Möbius inversion). Exact Möbius identity error `max |Σ_S φ_S − ℓ_all| = {t2['mobius_identity_max_abs_err']:.2e}`.",
        f"- **Shared support & focal slot handling:** Reused `|S| = {meta_info['support_size']:,}` from `{meta_info['source_run']}/support_and_basis.pt`. For each focal word $w$, $w$'s own logit is dropped (`-inf`) before renormalizing over $S \\setminus \\{{w\\}}$; when $w \\in S$, its coordinate in $\\ell$ is set to `0` after centering over $S \\setminus \\{{w\\}}$ (contributing 0 to both Fisher and Euclidean norms).",
        f"- **Whole-word masking caveat:** Removing a word replaces all of its WordPiece tokens with `[MASK]`, preserving its subword count and therefore leaking word length as part of the masking operator.",
        f"- **Sample:** `1,000` distinct-sentence WikiText-103 focal positions (15–40 words; `{meta_info['strata_counts']}`), `±4` window ($2^8 = 256$ subsets/focal), mean `ℓ_∅` mask rate `8 / L = {t2['mask_rate_stats']['mean']:.3f}` (range `{t2['mask_rate_stats']['min']:.3f}`–`{t2['mask_rate_stats']['max']:.3f}`).",
        f"- **Persisted Forge artefacts (`{meta_info['forge_dir']}`):**",
        f"  - `{meta_info['forge_dir']}/phi_order1_and_2.pt` (`p_all`, `delta_W`, `phi_1`, `phi_2`, `loo` for all 1,000 focals)",
        f"  - `{meta_info['forge_dir']}/per_focal_summaries.pt` (float64 per-focal T2/T3 arrays)",
        f"- **Total wall time:** `{meta_info['total_seconds']:.1f}s` (`{meta_info['total_seconds'] / 60:.1f} min`).",
        "",
        "---",
        "",
        "## Module T1 — Masking vs Marginalising",
        "",
        f"On `{t1['n_singles']}` single-wordpiece `(focal, word)` pairs (top-64 + original covers mean `{t1['single_q_mass_top64']['mean']:.4f}` of BERT's MLM probability mass $q$) and `{t1['n_pairs']}` `(focal, j, k)` pairs (64 sequential samples):",
        "",
        "![T1 and T2](figures/fig1_t1_t2.png)",
        "",
        "| Comparison | Fisher Cosine (mean / med) | Fisher Rel Err (mean / med) | Euclid Cosine (mean) | Euclid Rel Err (mean) |",
        "|---|---|---|---|---|",
        f"| Singles (`LOO_mask` vs `LOO_marg`, `n={t1['n_singles']}`) | `{t1['singles']['fisher_cos']['mean']:.3f}` / `{t1['singles']['fisher_cos']['median']:.3f}` | `{t1['singles']['fisher_rel_err']['mean']:.3f}` / `{t1['singles']['fisher_rel_err']['median']:.3f}` | `{t1['singles']['euclid_cos']['mean']:.3f}` | `{t1['singles']['euclid_rel_err']['mean']:.3f}` |",
        f"| Pairs (`I_jk_mask` vs `I_jk_marg`, `n={t1['n_pairs']}`) | `{t1['pairs']['fisher_cos']['mean']:.3f}` / `{t1['pairs']['fisher_cos']['median']:.3f}` | `{t1['pairs']['fisher_rel_err']['mean']:.3f}` / `{t1['pairs']['fisher_rel_err']['median']:.3f}` | `{t1['pairs']['euclid_cos']['mean']:.3f}` | `{t1['pairs']['euclid_rel_err']['mean']:.3f}` |",
        "",
        f"KL comparison on singles: mean `KL(p_all || p_mask) = {t1['singles']['kl_mask']['mean']:.4f}` vs `KL(p_all || p_marg) = {t1['singles']['kl_marg']['mean']:.4f}` (ratio `{t1['singles']['kl_ratio_mask_over_marg']:.2f}×`, Pearson `r = {t1['singles']['kl_pearson_r']:.3f}`).",
        "",
        "---",
        "",
        "## Module T2 — Low-Order Sufficiency (Main Go / No-Go)",
        "",
        "Truncation error $R_k = \\|\\Delta_W - \\sum_{1\\le|S|\\le k} \\varphi_S\\|_F^2 / \\|\\Delta_W\\|_F^2$ and normalized per-order energy $\\sum_{|S|=k}\\|\\varphi_S\\|_F^2 / \\|\\Delta_W\\|_F^2$ across all 1,000 focals (`±4` window):",
        "",
        "| Order `k` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` |",
        "|---|---|---|---|---|---|---|---|---|",
        "| Overall Fisher `R_k` (mean) | " + " | ".join(f"{v:.4f}" for v in t2["overall"]["R_k_fisher_mean"]) + " |",
        "| Overall Fisher `R_k` (median) | " + " | ".join(f"{v:.4f}" for v in t2["overall"]["R_k_fisher_median"]) + " |",
        "| Overall Euclid `R_k` (mean) | " + " | ".join(f"{v:.4f}" for v in t2["overall"]["R_k_euclid_mean"]) + " |",
        "| Norm per-order energy (Fisher) | " + " | ".join(f"{v:.4f}" for v in t2["overall"]["order_energy_fisher_norm_by_dW"]) + " |",
        "| Function stratum Fisher `R_k` | " + " | ".join(f"{v:.4f}" for v in t2["by_stratum"]["function"]["R_k_fisher_mean"]) + " |",
        "| Content stratum Fisher `R_k` | " + " | ".join(f"{v:.4f}" for v in t2["by_stratum"]["content"]["R_k_fisher_mean"]) + " |",
        "| Proper stratum Fisher `R_k` | " + " | ".join(f"{v:.4f}" for v in t2["by_stratum"]["proper"]["R_k_fisher_mean"]) + " |",
        "| Low mask-rate tercile `R_k` | " + " | ".join(f"{v:.4f}" for v in t2["by_mask_rate_tercile"]["low_mask_rate"]["R_k_fisher_mean"]) + " |",
        "| Mid mask-rate tercile `R_k` | " + " | ".join(f"{v:.4f}" for v in t2["by_mask_rate_tercile"]["mid_mask_rate"]["R_k_fisher_mean"]) + " |",
        "| High mask-rate tercile `R_k` | " + " | ".join(f"{v:.4f}" for v in t2["by_mask_rate_tercile"]["high_mask_rate"]["R_k_fisher_mean"]) + " |",
        "",
        "---",
        "",
        "## Module T3 — Own-Term Share vs Interaction Residual in `LOO_d`",
        "",
        f"Slopes against $|d|$ (Fisher, 500 sentence bootstrap resamples): $\\alpha_d$ slope = **`{sl_a['slope']:+.4f}`** `[{sl_a['ci95'][0]:+.4f}, {sl_a['ci95'][1]:+.4f}]`; interaction residual slope = **`{sl_r['slope']:+.4f}`** `[{sl_r['ci95'][0]:+.4f}, {sl_r['ci95'][1]:+.4f}]`.",
        "",
        "![T3 Interactions](figures/fig2_t3_interactions.png)",
        "",
        "| Lag `d` | `α_d` Fisher (95% CI) | Resid Fisher (95% CI) | `α_d` Euclid | Resid Euclid |",
        "|---|---|---|---|---|",
    ]
    for d in lags:
        b = t3["by_lag"][str(d)]
        lines.append(
            f"| `{d:+d}` | `{b['alpha_fisher']['mean']:.3f}` `[{b['alpha_fisher']['ci95'][0]:.3f}, {b['alpha_fisher']['ci95'][1]:.3f}]` | `{b['resid_fisher']['mean']:.3f}` `[{b['resid_fisher']['ci95'][0]:.3f}, {b['resid_fisher']['ci95'][1]:.3f}]` | `{b['alpha_euclid']['mean']:.3f}` | `{b['resid_euclid']['mean']:.3f}` |"
        )

    # Top pairwise interactions & redundancy summary
    pw_items = sorted(t3["pairwise"].items(), key=lambda kv: kv[1]["norm_ratio_to_singles"], reverse=True)
    mean_red = float(np.mean([v["frac_redundant_neg_fisher"] for v in t3["pairwise"].values()]))
    lines.extend([
        "",
        f"Pairwise `φ_{{d,d'}}`: across all 28 pairs in $W$, mean fraction of focals with negative $\\langle \\varphi_{{d,d'}}, \\varphi_d + \\varphi_{{d'}} \\rangle_F$ (redundancy) is **`{mean_red:.1%}`**. Top 8 normalized pairwise interactions:",
        "",
        "| Pair `(d, d')` | Mean `||φ_{d,d'}||_F` | Ratio to mean single norm | Frac Redundant (`<0`, Fisher) |",
        "|---|---|---|---|",
    ])
    for pk, pv in pw_items[:8]:
        lines.append(f"| `{pk}` | `{pv['mean_norm_fisher']:.3f}` | `{pv['norm_ratio_to_singles']:.3f}` | `{pv['frac_redundant_neg_fisher']:.1%}` |")

    lines.extend([
        "",
        "---",
        "",
        "## Module T4 — Stability of `φ_d` Across Window Size (`±4` vs `±6`, `n=100`)",
        "",
        f"Comparing `φ_d` (`|d| ≤ 4`) from the `±4` window against the `±6` window (4,096 subsets/focal): overall Fisher cosine = **`{t4_c:.3f}`** (Euclid `{t4['overall_euclid_cos_mean']:.3f}`), norm ratio `||φ_6||_F / ||φ_4||_F` mean = **`{t4['overall_norm_ratio_mean']:.3f}`** (median `{t4_nr:.3f}`). In the `±6` window, Fisher truncation errors are **`R_1 = {t4['pm6_R1_fisher_mean']:.4f}`**, **`R_2 = {t4['pm6_R2_fisher_mean']:.4f}`** (Euclid: `R_1 = {t4['pm6_R1_euclid_mean']:.4f}`, `R_2 = {t4['pm6_R2_euclid_mean']:.4f}`).",
        "",
        "![T4 and T5](figures/fig3_t4_t5.png)",
        "",
        "| Lag `d` | " + " | ".join(f"{d:+d}" for d in lags) + " |",
        "|---|" + "|".join("---" for _ in lags) + "|",
        "| Fisher cos (±4 vs ±6) | " + " | ".join(f"{t4['by_lag'][str(d)]['fisher_cos_mean']:.3f}" for d in lags) + " |",
        "| Norm ratio `||φ_6||/||φ_4||` (med) | " + " | ".join(f"{t4['by_lag'][str(d)]['norm_ratio_6_over_4_median']:.3f}" for d in lags) + " |",
        "",
        "---",
        "",
        "## Module T5 — What Near and Far `φ_d` Move (Form vs Different-Lemma Shifts)",
        "",
        "Linearized probability shifts $\\delta p(v) = p_{\\text{all}}(v)(\\varphi_d(v) - \\mathbb{E}_{p_{\\text{all}}}[\\varphi_d])$ partitioned into `(a) form_variant`, `(b) diff_lemma_same_pos`, `(c) diff_lemma_diff_pos`, `(d) unknown` (WordNet POS + morphy + UK/US map + `##` subwords):",
        "",
        "### Content Focals (`n=" + str(t5["by_stratum"]["content"]["n"]) + "`): Positive Shift `+δp` / Negative Shift `-δp` Shares (%)",
        "",
        "| Lag `d` | Form (`+` / `-`) | Diff-Lemma Same-POS (`+` / `-`) | Diff-Lemma Diff-POS (`+` / `-`) | Unknown (`+` / `-`) | Rand-Other Form (`+`) |",
        "|---|---|---|---|---|---|",
    ])
    cb = t5["by_stratum"]["content"]
    pb = cb["p_all_baseline"]
    lines.append(
        f"| **`p_all` baseline** | `{pb['form_variant']*100:.1f}%` | `{pb['diff_lemma_same_pos']*100:.1f}%` | `{pb['diff_lemma_diff_pos']*100:.1f}%` | `{pb['unknown']*100:.1f}%` | — |"
    )
    for d in lags:
        bl = cb["by_lag"][str(d)]
        p, n, r = bl["pos"], bl["neg"], bl["rand_other_pos"]
        lines.append(
            f"| `{d:+d}` | `{p['form_variant']*100:.1f}%` / `{n['form_variant']*100:.1f}%` | `{p['diff_lemma_same_pos']*100:.1f}%` / `{n['diff_lemma_same_pos']*100:.1f}%` | `{p['diff_lemma_diff_pos']*100:.1f}%` / `{n['diff_lemma_diff_pos']*100:.1f}%` | `{p['unknown']*100:.1f}%` / `{n['unknown']*100:.1f}%` | `{r['form_variant']*100:.1f}%` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Verdict",
        "",
        "| Module | Status | Deciding Numbers |",
        "|---|---|---|",
        f"| **T1: Masking usable** | **{t1_status}** | Singles Fisher cos `{t1_sc:.3f}`, rel err `{t1_sr:.3f}` (`q_top64={t1['single_q_mass_top64']['mean']:.3f}`); Pairs Fisher cos `{t1_pc:.3f}`, rel err `{t1_pr:.3f}`. |",
        f"| **T2: Low order suffices (go/no-go)** | **{t2_status}** | `±4` Fisher `R_1 = {r1_f:.4f}`, **`R_2 = {r2_f:.4f}`** (median `{t2['overall']['R_k_fisher_median'][1]:.4f}`; Euclid `R_2 = {t2['overall']['R_k_euclid_mean'][1]:.4f}`); `±6` Fisher `R_2 = {t4['pm6_R2_fisher_mean']:.4f}`. |",
        f"| **T3: Interaction share rises with `|d|`** | **{t3_status}** | `α_d` slope vs `|d|`: `{sl_a['slope']:+.4f}` `[{sl_a['ci95'][0]:+.4f}, {sl_a['ci95'][1]:+.4f}]`; residual slope: `{sl_r['slope']:+.4f}` `[{sl_r['ci95'][0]:+.4f}, {sl_r['ci95'][1]:+.4f}]`. |",
        f"| **T4: `φ_d` stable (`±4` vs `±6`)** | **{t4_status}** | Overall Fisher cos `{t4_c:.3f}`, median norm ratio `{t4_nr:.3f}` (mean `{t4['overall_norm_ratio_mean']:.3f}`). |",
        f"| **T5: Near/far category shift (content)** | **{t5_status}** | Form share `|d|=1 → |d|=4`: `{form_d1*100:.1f}% → {form_d4*100:.1f}%`; Diff-lemma share: `{diff_d1*100:.1f}% → {diff_d4*100:.1f}%` (p_all form baseline `{pb['form_variant']*100:.1f}%`). |",
        "",
        f"**Overall Verdict: {overall_verdict}**",
        "",
        "One JSON per module saved in `experiments/interaction_expansion/moduleT{1,2,3,4,5}_*.json`.",
        "",
    ])
    Path(report_path).write_text("\n".join(lines))
