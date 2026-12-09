# Bidirectional Marginalised Profiles (`bidirectional_profiles`)

## Executive Summary & Run Audit
- **Model & precision:** `bert-base-cased`, `fp16` forward passes, `float64` probability/log-prob/Fisher algebra; shared support $|S| = 6000$ and 1024-dim PCA basis `B` from `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924`.
- **Total runtime:** 2.95 h (177.1 min).
- **Forge artefact directory:** `/mnt/storage/simonelusetti/lion/forge/xps/1125b87c/87877727`.
- **Module status:** All modules completed with zero errors.

## Verdict
- **3a (SWORDS form vs meaning separation via ρ):** `recv_vis`: median ρ FORM=1.237, PURE-FORM=1.334, MEANING=1.484 (mixed-model FORM−MEANING p=0); `emit_vis`: median ρ FORM=1.014, PURE-FORM=1.051, MEANING=1.056 (mixed-model FORM−MEANING p=0.113); `emit_msk`: median ρ FORM=0.785, PURE-FORM=0.789, MEANING=0.891 (mixed-model FORM−MEANING p=7.84e-12).
- **3b (CoarseWSD-20 sense recovery):** majority=0.555; `ell_all`=0.945; **near-filtered (`ell_all − near`, far-kept)=0.923** vs far-filtered (`ell_all − far`)=0.931; bands: `recv_vis` near=0.725/far=0.631, `emit_msk` near=0.903/far=0.879.
- **Module 5 (Downstream NER, λ=1.0):** baseline `t` CoNLL=0.7654, NRB=0.5551, WTS=0.7659. Best `(α, γ)` on NRB is `near_1.0` (CoNLL=0.7642, NRB=0.5599, WTS=0.7670) vs best control `ctrl_random_offsets` (NRB=0.5426, WTS=0.7302).

## Module 0 — Dataset & Throughput Audit
- **Downloads performed:** None (all datasets local/cached).
- **GPU fp16 throughput:** 3475 seq/s (batch=512, L=48; `marginal_expansion` ref ~5,400 seq/s).
- **SWORDS:** dev=370 targets (22978 subs), test=762 targets (45705 subs).
- **CoarseWSD-20:** 20 words, 33566 total instances.
- **CoNLL-2003:** train=14041 sents (203621 toks), dev=3250 (51362), test=3453 (46435).
- **NRB:** 5257 sents (119146 toks, tags={'B-ORG': 930, 'B-LOC': 2634, 'B-PER': 1693}).
- **WTS:** 5192 sents (132480 toks, tags={'B-PER': 3815, 'B-ORG': 442, 'B-LOC': 935}).

## Module 1 & 3a — SWORDS: Form vs Meaning Switches
- **Completed:** 942 instances (`K=64`, pilot reduction: `sample 1072->942`).
- **Version counts:** {'ver_ORIG': 1072, 'ver_MEANING': 2081, 'ver_FORM': 793, 'ver_PURE_FORM': 672}; PURE-FORM breakdown: {'case_only': 664, 'uk_us': 8}.
- **Thresholds & matching:** FORM acceptability `>= 0.8` (fallback `0.7`); MEANING `score == 0`, same WordNet POS, matched by `wordnet_lemma_counts` (median |Δ log-freq| = 0.269).
- **Multi-WP skip rate (receiver neighbors):** 5.43%; mean `q`-mass covered: recv=0.9491, emit_vis=0.9159, emit_msk=0.8999.

![Module 3a SWORDS c(d)](figures/fig1_m3a_swords_cd.png)

### 3a Summary: `ρ = median_{|d|<=2} c(d) / median_{|d|>=3} c(d)` & REML Mixed Model `log ρ ~ cell + (1 | instance)`

| Direction / Readout | FORM ρ med (IQR) [boot 95% CI] | PURE-FORM ρ med (IQR) [boot CI] | MEANING ρ med (IQR) [boot CI] | REML β(FORM−MEANING) (p) | REML β(PURE−MEANING) (p) |
|---|---|---|---|---|---|
| `recv_vis` | 1.237 (0.93–1.88) [1.17, 1.30] (n=683) | 1.334 (1.01–2.19) [1.26, 1.40] (n=590) | 1.484 (1.04–2.73) [1.41, 1.59] (n=1828) | -0.303 (p=0) | -0.114 (p=2.8e-05) |
| `emit_vis` | 1.014 (0.80–1.31) [0.99, 1.05] (n=683) | 1.051 (0.81–1.45) [1.02, 1.11] (n=590) | 1.056 (0.82–1.36) [1.03, 1.09] (n=1828) | -0.023 (p=0.11) | +0.031 (p=0.034) |
| `emit_msk` | 0.785 (0.53–1.09) [0.74, 0.83] (n=683) | 0.789 (0.49–1.28) [0.73, 0.88] (n=590) | 0.891 (0.57–1.28) [0.86, 0.93] (n=1828) | -0.125 (p=7.8e-12) | -0.066 (p=0.0004) |

Cosine p25-norm filter counts (kept / excluded at `<= p25(offset)`):
- `recv_vis`: FORM kept=5786 / excl=1929, MEANING kept=15419 / excl=5162, PURE_FORM kept=5039 / excl=1625
- `emit_vis`: FORM kept=6278 / excl=1864, MEANING kept=16250 / excl=5511, PURE_FORM kept=5061 / excl=1967
- `emit_msk`: FORM kept=6184 / excl=1958, MEANING kept=16266 / excl=5495, PURE_FORM kept=5124 / excl=1904

Mean category-share shift `Δ(cat_pos)` (near `|d|<=2` / far `|d|>=3`) for `[form, samePOS, diffPOS, unk]`:
- `recv_vis` / FORM: near=[-0.0619, 0.0534, 0.0065, 0.002], far=[-0.047, 0.0355, 0.0065, 0.005]
- `recv_vis` / MEANING: near=[-0.1162, 0.0837, 0.0151, 0.0174], far=[-0.0988, 0.0645, 0.0147, 0.0196]
- `recv_vis` / PURE_FORM: near=[0.2144, -0.2298, -0.0014, 0.0168], far=[0.2007, -0.2221, -0.0022, 0.0236]
- `emit_vis` / FORM: near=[0.0026, -0.0174, 0.0061, 0.0087], far=[-0.0051, -0.0005, 0.0031, 0.0024]
- `emit_vis` / MEANING: near=[-0.0014, -0.0256, 0.0114, 0.0156], far=[0.0003, -0.0051, 0.0005, 0.0043]
- `emit_vis` / PURE_FORM: near=[0.1249, -0.0835, -0.0055, -0.036], far=[0.061, -0.0299, -0.0034, -0.0277]
- `emit_msk` / FORM: near=[-0.1488, 0.0287, 0.0113, 0.1087], far=[-0.074, 0.0172, 0.0031, 0.0538]
- `emit_msk` / MEANING: near=[-0.2452, 0.0377, 0.021, 0.1865], far=[-0.118, 0.0254, 0.0051, 0.0875]
- `emit_msk` / PURE_FORM: near=[-0.2166, 0.0176, 0.0089, 0.1901], far=[-0.11, 0.0169, 0.0022, 0.0909]

## Module 2 & 3b — CoarseWSD-20: Sense Probing by Offset & Band
- **Completed:** 6773 instances across 20 words (`per_sense_cap=180`, `K=64`, pilot reduction: `none`).
- **Multi-WP skip rate (receiver neighbors):** 14.95%; mean `q`-mass: recv=0.9383, emit_vis=0.8145, emit_msk=0.7958.

![Module 3b CoarseWSD](figures/fig2_m3b_coarsewsd.png)

Word-mean 5-fold balanced logistic probe accuracy across 19 words (word-level bootstrap 95% CI). Majority baseline = **0.5551** [0.4668, 0.6452].

| Feature / Offset | `recv_vis` Acc [95% CI] | `emit_vis` Acc [95% CI] | `emit_msk` Acc [95% CI] |
|---|---|---|---|
| `|d| = 1` | 0.7049 [0.6609, 0.7485] | 0.8445 [0.8147, 0.8710] | 0.8653 [0.8340, 0.8934] |
| `|d| = 2` | 0.5883 [0.5353, 0.6465] | 0.7866 [0.7548, 0.8184] | 0.7937 [0.7624, 0.8276] |
| `|d| = 3` | 0.5555 [0.5031, 0.6126] | 0.7688 [0.7362, 0.8014] | 0.7776 [0.7438, 0.8129] |
| `|d| = 4` | 0.5331 [0.4802, 0.5889] | 0.7389 [0.7064, 0.7714] | 0.7586 [0.7256, 0.7931] |
| `|d| = 5` | 0.5245 [0.4592, 0.5930] | 0.7149 [0.6818, 0.7500] | 0.7350 [0.7008, 0.7719] |
| `|d| = 6` | 0.5053 [0.4471, 0.5738] | 0.7106 [0.6738, 0.7488] | 0.7336 [0.6994, 0.7707] |
| **Near band (`Σ_{|d|<=2}`)** | 0.7252 [0.6853, 0.7668] | 0.8823 [0.8488, 0.9116] | 0.9026 [0.8690, 0.9319] |
| **Far band (`Σ_{|d|>=3}`)** | 0.6314 [0.5812, 0.6830] | 0.8567 [0.8281, 0.8837] | 0.8793 [0.8492, 0.9087] |

Reference representations at `w`'s slot:

| Reference | Word-mean Acc [95% CI] | Balanced Acc [95% CI] | Gain over majority |
|---|---|---|---|
| `ell_all` (full visible) | 0.9451 [0.9213, 0.9650] | 0.9419 [0.9188, 0.9625] | +0.3900 |
| `ell_all − Σ_{|d|<=2} R_w(d)` (near-filtered, far-kept) | 0.9232 [0.8920, 0.9496] | 0.9175 [0.8871, 0.9441] | +0.3681 |
| `ell_all − Σ_{|d|>=3} R_w(d)` (far-filtered, near-kept) | 0.9306 [0.9056, 0.9527] | 0.9219 [0.8953, 0.9460] | +0.3755 |

## Module 3c — Offset-Wise Power-Law Fits `log(KL(d) + ε) ≈ a − b log|d|`

SWORDS median slope `b` and median `R²` (left / right):

| Mode | Cell | Left `b` (med `R²`) | Right `b` (med `R²`) |
|---|---|---|---|
| `recv_vis` | ORIG | 1.838 (0.205) | 1.287 (0.196) |
| `recv_vis` | FORM | 2.925 (0.334) | 1.668 (0.243) |
| `recv_vis` | MEANING | 3.538 (0.399) | 3.001 (0.373) |
| `recv_vis` | PURE_FORM | 3.857 (0.465) | 2.612 (0.297) |
| `emit_vis` | ORIG | 1.830 (0.481) | 1.481 (0.397) |
| `emit_vis` | FORM | 2.125 (0.549) | 1.510 (0.377) |
| `emit_vis` | MEANING | 2.122 (0.556) | 1.755 (0.455) |
| `emit_vis` | PURE_FORM | 2.546 (0.658) | 1.549 (0.412) |
| `emit_msk` | ORIG | 3.953 (0.518) | 3.320 (0.458) |
| `emit_msk` | FORM | 3.744 (0.538) | 2.978 (0.447) |
| `emit_msk` | MEANING | 3.796 (0.563) | 3.306 (0.512) |
| `emit_msk` | PURE_FORM | 4.257 (0.659) | 3.513 (0.525) |

CoarseWSD median slope `b`, median `R²`, and median within-word cross-sense `b` spread:

- `recv_vis`: left `b`=1.304 (`R²`=0.218), right `b`=1.176 (`R²`=0.206), within-word sense `b` spread=1.012.
- `emit_vis`: left `b`=1.690 (`R²`=0.462), right `b`=1.375 (`R²`=0.401), within-word sense `b` spread=0.331.
- `emit_msk`: left `b`=2.883 (`R²`=0.499), right `b`=2.908 (`R²`=0.461), within-word sense `b` spread=0.601.

## Module 4 & 5 — Filtered Word Representations for Downstream NER
- **Compute:** `K=32`, solver=`exact_fp32_batched_gpu_fisher_ridge`, pilot reduction: `none`.
- **Split coverage:** conll_dev: 3250 sents / 51362 toks (skip 16.0%), conll_test: 3453 sents / 46435 toks (skip 17.8%), nrb: 5257 sents / 119146 toks (skip 9.5%), wts: 5192 sents / 132480 toks (skip 8.2%), conll_train: 14041 sents / 203621 toks (skip 16.8%).

- **Ridge λ selection on CoNLL dev (using `(1, 0)`):** chosen **`λ = 1.0`**.
  - Dev grid: λ=0.0001: dev F1=0.8023, Fisher R²(change N)=0.990, R²(total)=0.999, λ=0.01: dev F1=0.8059, Fisher R²(change N)=0.830, R²(total)=0.991, λ=1.0: dev F1=0.8065, Fisher R²(change N)=0.111, R²(total)=0.947.

![Module 5 NER Benchmarks](figures/fig4_m5_ner_benchmarks.png)

![Module 5 Loss Comparison](figures/fig3_m5_loss_comparison.png)

### Benchmark Results (Mean ± Std over 3 Seeds; Paired Sentence Bootstrap 95% CI vs `baseline (0, 0)`)

| Condition | CoNLL Test F1 (Δ vs base [95% CI]) | NRB Macro-F1 (Δ [95% CI]) | NRB 3-way F1 | WTS Macro-F1 (Δ [95% CI]) | WTS 3-way F1 | Best Epochs |
|---|---|---|---|---|---|---|
| baseline (0, 0) | 0.7654 ± 0.0033 (ref) | 0.5551 ± 0.0041 (ref) | 0.5574 | 0.7659 ± 0.0094 (ref) | 0.8024 | [28, 28, 27] |
| ref last hidden h | 0.8205 ± 0.0024 (+0.0548 [+0.0479, +0.0621]) | 0.6962 ± 0.0073 (+0.1411 [+0.1291, +0.1532]) | 0.6946 | 0.8923 ± 0.0144 (+0.1264 [+0.1141, +0.1398]) | 0.8906 | [10, 10, 19] |
| (0.5, 0) | 0.7625 ± 0.0045 (-0.0030 [-0.0077, +0.0018]) | 0.5425 ± 0.0059 (-0.0128 [-0.0183, -0.0072]) | 0.5560 | 0.7303 ± 0.0126 (-0.0357 [-0.0428, -0.0288]) | 0.8097 | [20, 20, 10] |
| (1, 0) | 0.7642 ± 0.0011 (-0.0013 [-0.0031, +0.0007]) | 0.5599 ± 0.0041 (+0.0047 [+0.0025, +0.0070]) | 0.5620 | 0.7670 ± 0.0092 (+0.0010 [-0.0018, +0.0039]) | 0.7993 | [28, 28, 30] |
| (0, 0.5) | 0.7623 ± 0.0046 (-0.0033 [-0.0079, +0.0015]) | 0.5427 ± 0.0056 (-0.0125 [-0.0181, -0.0070]) | 0.5564 | 0.7310 ± 0.0125 (-0.0350 [-0.0422, -0.0281]) | 0.8101 | [20, 20, 10] |
| (0, 1) | 0.7624 ± 0.0045 (-0.0032 [-0.0078, +0.0015]) | 0.5424 ± 0.0058 (-0.0128 [-0.0184, -0.0074]) | 0.5566 | 0.7314 ± 0.0124 (-0.0345 [-0.0416, -0.0275]) | 0.8101 | [20, 20, 10] |
| (0.5, 0.5) | 0.7626 ± 0.0043 (-0.0029 [-0.0076, +0.0018]) | 0.5424 ± 0.0056 (-0.0128 [-0.0184, -0.0073]) | 0.5560 | 0.7308 ± 0.0121 (-0.0352 [-0.0423, -0.0283]) | 0.8099 | [20, 20, 10] |
| (1, 1) | 0.7626 ± 0.0042 (-0.0030 [-0.0075, +0.0018]) | 0.5420 ± 0.0056 (-0.0132 [-0.0188, -0.0077]) | 0.5560 | 0.7304 ± 0.0122 (-0.0356 [-0.0426, -0.0285]) | 0.8098 | [20, 20, 10] |
| ctrl reverse (-F) | 0.7627 ± 0.0047 (-0.0029 [-0.0076, +0.0020]) | 0.5422 ± 0.0052 (-0.0130 [-0.0187, -0.0075]) | 0.5561 | 0.7300 ± 0.0128 (-0.0359 [-0.0430, -0.0290]) | 0.8092 | [20, 20, 10] |
| ctrl random-4 | 0.7627 ± 0.0044 (-0.0028 [-0.0074, +0.0019]) | 0.5426 ± 0.0057 (-0.0126 [-0.0180, -0.0071]) | 0.5561 | 0.7302 ± 0.0119 (-0.0358 [-0.0429, -0.0289]) | 0.8093 | [20, 20, 10] |
| ctrl uniform shrink | 0.7628 ± 0.0043 (-0.0028 [-0.0074, +0.0019]) | 0.5422 ± 0.0056 (-0.0131 [-0.0188, -0.0076]) | 0.5558 | 0.7300 ± 0.0121 (-0.0360 [-0.0432, -0.0291]) | 0.8092 | [20, 20, 10] |

### Loss Curves & Overfitting Diagnostics
- Per-condition loss figures (all 3 seeds overlaid) saved under `experiments/bidirectional_profiles/figures/loss_curves/loss_<condition>.png`; full step/epoch histories in `module5_loss_histories.json`.
- Final train CE loss vs best val CE loss (mean across seeds): `baseline_t`: tr=0.0831 / val=0.1125, `ref_hidden_h`: tr=0.0609 / val=0.0753, `near_0.5`: tr=0.0857 / val=0.1125, `near_1.0`: tr=0.0830 / val=0.1125, `far_0.5`: tr=0.0857 / val=0.1126, `far_1.0`: tr=0.0858 / val=0.1126, `both_0.5`: tr=0.0857 / val=0.1125, `both_1.0`: tr=0.0857 / val=0.1125, `ctrl_reverse`: tr=0.0857 / val=0.1125, `ctrl_random_offsets`: tr=0.0857 / val=0.1125, `ctrl_uniform_shrink`: tr=0.0857 / val=0.1125.

## Artefact Paths
- Forge store root: `/mnt/storage/simonelusetti/lion/forge/xps/1125b87c/87877727`
  - Module 1 SWORDS profiles: `/mnt/storage/simonelusetti/lion/forge/xps/1125b87c/87877727/module1_swords.pt`
  - Module 2 CoarseWSD-20 profiles: `/mnt/storage/simonelusetti/lion/forge/xps/1125b87c/87877727/module2_coarsewsd.pt`
  - Module 3c power-law fits: `/mnt/storage/simonelusetti/lion/forge/xps/1125b87c/87877727/module3c_powerlaw_fits.pt`
  - Module 4 NER splits (`conll_train/dev/test`, `nrb`, `wts`): `/mnt/storage/simonelusetti/lion/forge/xps/1125b87c/87877727/module4_ner/`
- Per-module JSONs & figures in `experiments/bidirectional_profiles/`: `module0_audit.json`, `module1_swords.json`, `module2_coarsewsd.json`, `module3_analyses.json`, `module4_ner_compute.json`, `module5_ner_eval.json`, `module5_loss_histories.json`, `figures/`.
