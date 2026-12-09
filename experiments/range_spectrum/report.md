# Experiment: `range_spectrum`

## Step 0 — Audit & Recomputation Path
- **Model & support `S`:** `bert-base-cased` (`fp16` forward passes, `float64` algebra); support `S` (`|S|=6000`) from `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924/support_and_basis.pt`, softmax over `S` at masked readouts (identical to `semcor_factorial`, `meaning_far_classes`, and `meaning_swords`).
- **Path taken:** **Recomputation** — Exp 1 (`exp1_targets_and_records.pt`) and Exp 2 (`exp2_swords_records.pt`) stored summary/summed metrics rather than per-slot pairwise JS matrices. Recomputed exact per-slot JS matrices, `pi_j`, and `q` on the **exact same `N = 400` SemCor targets** (pilot: 30 targets in 96.8s) and **exact same `N = 978` SWORDS items**, persisting only compact per-slot JS matrices, `pi_j`, `q`, and metadata in Forge.
- **Global per-slot JS thresholds `tau`:** SemCor (5610224 off-diag pairs): `p10 = 2.687635e-05`, `p25 = 2.781485e-04`, `p50 = 1.987183e-03`; SWORDS own: `p10 = 3.442235e-06`, `p25 = 3.673095e-05`, `p50 = 2.896010e-04`.
- **Exact mathematical checks:** nesting violations = **0**; monotonicity violations = **0**; `max |Σ_c s(c) − I_0|` = **`4.441e-16`** (`< 1e-9`).
- **Total runtime:** 29.7 min.

## Verdict (Numerical Only)

| `tau` (SemCor pct) | Value | Not collapsed `c=4` [95% CI] | Not collapsed `c=6` [95% CI] | Not collapsed `c=8` [95% CI] | Long-range share `I_4/I_0` (obs vs null) | SWORDS within-item AUC(`-rho`) [95% CI] |
|---|---|---|---|---|---|---|
| `p10` | `2.69e-05` | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | **1.0000** [1.0000, 1.0000] vs null 1.0000 [1.0000, 1.0000] | **0.5184** [0.5110, 0.5265] (vs 0.5) |
| `p25` | `2.78e-04` | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | **0.9999** [0.9996, 1.0000] vs null 1.0000 [0.9999, 1.0000] | **0.5580** [0.5448, 0.5711] (vs 0.5) |
| `p50` | `1.99e-03` | 0.9981 [0.9950, 1.0000] | 0.9866 [0.9777, 0.9937] | 0.9401 [0.9208, 0.9576] | **0.9802** [0.9714, 0.9879] vs null 0.9949 [0.9910, 0.9977] | **0.5723** [0.5568, 0.5872] (vs 0.5) |

## Step 1 — SemCor Range Classes & Range Spectrum
![q(T_c(w)) vs c](figures/fig1_collapse_q_own.png)

![Range spectrum](figures/fig2_range_spectrum.png)

### 1a. Collapse & Long-Range Share by Slice (`tau = p25`; curves on `c_max >= 8` subset)

| Slice | `N_all / N_(c_max>=8)` | `c_collapse` abs (rel `/c_max`) | Not collapsed `c=4/6/8` | `I_2/I_0` (null) | `I_3/I_0` (null) | `I_4/I_0` (null) | `I_6/I_0` (null) |
|---|---|---|---|---|---|---|---|
| `overall` | 399 / 399 | 16.86 (1.040) | 1.000 / 1.000 / 1.000 | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) |
| `content` | 300 / 300 | 17.09 (1.041) | 1.000 / 1.000 / 1.000 | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) |
| `function` | 99 / 99 | 16.16 (1.038) | 1.000 / 1.000 / 1.000 | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) |
| `j_left` | 379 / 379 | 16.85 (1.040) | 1.000 / 1.000 / 1.000 | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) |
| `j_right` | 375 / 375 | 16.92 (1.041) | 1.000 / 1.000 / 1.000 | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) |

### 1b. Mean `q(T_c(w))`, Number of Classes `|T_c|`, and Spectrum `s(c) / I_0` vs Null (`overall`, `tau = p25`, `c_max >= 8`)

| `c` | `q(T_c(w))` [95% CI] | `|T_c|` mean | Observed `s(c)/I_0` [95% CI] | Shuffle Null `s(c)/I_0` [95% CI] |
|---|---|---|---|---|
| 0 | 0.2773 [0.2480, 0.3080] | 16.94 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| 1 | 0.2773 [0.2478, 0.3065] | 16.94 | 0.0000 [0.0000, 0.0001] | 0.0000 [0.0000, 0.0000] |
| 2 | 0.2773 [0.2485, 0.3090] | 16.93 | 0.0001 [0.0000, 0.0002] | 0.0000 [0.0000, 0.0000] |
| 3 | 0.2774 [0.2483, 0.3076] | 16.92 | 0.0001 [0.0000, 0.0002] | 0.0000 [0.0000, 0.0000] |
| 4 | 0.2774 [0.2485, 0.3080] | 16.91 | 0.0002 [0.0000, 0.0004] | 0.0001 [0.0000, 0.0001] |
| 5 | 0.2774 [0.2463, 0.3077] | 16.87 | 0.0001 [0.0000, 0.0001] | 0.0001 [0.0000, 0.0002] |
| 6 | 0.2774 [0.2485, 0.3075] | 16.86 | 0.0017 [0.0004, 0.0035] | 0.0003 [0.0001, 0.0005] |
| 7 | 0.2776 [0.2488, 0.3078] | 16.81 | 0.0057 [0.0017, 0.0111] | 0.0019 [0.0008, 0.0032] |
| 8 | 0.2820 [0.2507, 0.3141] | 16.63 | 0.0097 [0.0041, 0.0175] | 0.0069 [0.0044, 0.0101] |

## Step 2 — SWORDS Range of Difference `rho(w, s)`
![SWORDS rho distributions](figures/fig3_swords_rho_distributions.png)

### 2a. SWORDS AUC of `-rho` and `-rho / c_max` vs Exp 2 Reference AUCs

| Threshold / Score | Within-item AUC (`>0.5`) [95% CI] | Within-item strict (`>0.5 vs 0`) | Pooled AUC (`>0.5`) [95% CI] | Pooled strict (`>0.5 vs 0`) | Pooled `-rho/c_max` AUC |
|---|---|---|---|---|---|
| `semcor_p10` (`2.69e-05`) | **0.5184** [0.5110, 0.5265] | 0.5232 | 0.4872 [0.4660, 0.5091] | 0.4847 | 0.5324 [0.5177, 0.5475] |
| `semcor_p25` (`2.78e-04`) | **0.5580** [0.5448, 0.5711] | 0.5673 | 0.5095 [0.4892, 0.5307] | 0.5086 | 0.5555 [0.5366, 0.5752] |
| `semcor_p50` (`1.99e-03`) | **0.5723** [0.5568, 0.5872] | 0.5831 | 0.5449 [0.5245, 0.5660] | 0.5481 | 0.5637 [0.5437, 0.5847] |
| `swords_p10` (`3.44e-06`) | **0.5061** [0.5012, 0.5113] | 0.5073 | 0.4849 [0.4633, 0.5065] | 0.4820 | 0.5192 [0.5090, 0.5298] |
| `swords_p25` (`3.67e-05`) | **0.5244** [0.5161, 0.5327] | 0.5283 | 0.4876 [0.4660, 0.5093] | 0.4851 | 0.5368 [0.5215, 0.5518] |
| `swords_p50` (`2.90e-04`) | **0.5566** [0.5433, 0.5697] | 0.5663 | 0.5104 [0.4899, 0.5318] | 0.5093 | 0.5554 [0.5370, 0.5745] |
| *Exp 2 ref: far (abs)* | — | — | 0.6107 [0.5891, 0.6307] | 0.6176 | — |
| *Exp 2 ref: near (<=3)* | — | — | 0.7279 [0.7115, 0.7441] | 0.7614 | — |
| *Exp 2 ref: all* | — | — | 0.7390 [0.7227, 0.7544] | 0.7709 | — |

### 2b. Distributions of `rho` and `rho / c_max` by Category (`semcor_p25` & `swords_p25`)

| Threshold | Category | `rho` item-mean [95% CI] (pooled med) | `rho / c_max` item-mean [95% CI] (pooled med) |
|---|---|---|---|
| `semcor_p25` | acceptable (n=2166) | 29.72 [28.71, 30.78] (28.0) | 0.900 [0.890, 0.911] (0.966) |
| `semcor_p25` | unacceptable (n=29751) | 30.81 [29.91, 31.72] (29.0) | 0.930 [0.924, 0.936] (1.000) |
| `semcor_p25` | synonym (n=3648) | 30.12 [29.15, 31.05] (27.0) | 0.917 [0.909, 0.926] (0.986) |
| `semcor_p25` | antonym (n=101) | 26.08 [23.41, 28.91] (23.0) | 0.811 [0.769, 0.851] (0.861) |
| `semcor_p25` | other (n=42296) | 30.73 [29.90, 31.59] (29.0) | 0.928 [0.922, 0.934] (0.986) |
| `swords_p25` | acceptable (n=2166) | 32.95 [31.88, 34.08] (31.0) | 0.983 [0.980, 0.986] (1.000) |
| `swords_p25` | unacceptable (n=29751) | 33.01 [32.01, 33.98] (32.0) | 0.987 [0.985, 0.988] (1.000) |
| `swords_p25` | synonym (n=3648) | 32.79 [31.72, 33.81] (30.0) | 0.985 [0.982, 0.987] (1.000) |
| `swords_p25` | antonym (n=101) | 31.95 [28.79, 35.08] (31.0) | 0.966 [0.951, 0.978] (1.000) |
| `swords_p25` | other (n=42296) | 33.02 [32.15, 33.98] (32.0) | 0.987 [0.985, 0.988] (1.000) |

## Artefacts
- Forge store: `/mnt/storage/simonelusetti/lion/forge/xps/340acc16/33e904ed/semcor_per_slot_js.pt`, `/mnt/storage/simonelusetti/lion/forge/xps/340acc16/33e904ed/swords_per_slot_js.pt`
- Summary JSON: `experiments/range_spectrum/results.json`
- Figures: `experiments/range_spectrum/figures/fig1_collapse_q_own.png`, `fig2_range_spectrum.png`, `fig3_swords_rho_distributions.png`
