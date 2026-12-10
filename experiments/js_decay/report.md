# Experiment: `js_decay`

## Setup
- **Data:** re-analysis of stored per-slot JS from `range_spectrum` (`400` SemCor targets, `978` SWORDS items; `bert-base-cased`, support `|S|=6000` from `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924`, single-WP slots excluding punctuation & last-before-`[SEP]`, no thresholds/classes). Total runtime: 1.5 min.

## Verdict (Numerical Only)
- **Decay model fits (`N = 399` targets, log-`D_target` space, `|k| = 1..min(20, c_max)`):** power law median `R² = 0.4529`, median slope `b = 1.922` (IQR `1.478–2.366`); exponential median `R² = 0.3869`, median length scale `L = 3.25` (IQR `2.48–4.62`); power law + floor median `R² = 0.5022`, `F` median `2.089e-04` (p75 `1.341e-03`, p90 `3.036e-03`). Floor model beats pure power law by BIC on **10.8%** of targets [7.8%, 14.0%]; BIC winners: {'power_law': 0.672, 'exponential': 0.221, 'power_plus_floor': 0.108}.
- **Numerical noise floor (`fp16` vs strict `fp32`, 20 targets at `j=+1`, `9122` evals):** median `JS_noise = 2.620e-07` (mean `3.830e-07`, p90 `9.093e-07`). In units of median `JS_noise`: fitted floor `F` median = `797.5×` (p75 = `5117.6×`, p90 = `11588.9×`); observed `D_target(|k|=15)` median = `9.874e-04` (**`3769.4×`** floor), `D_target(|k|=20)` median = `4.856e-04` (**`1853.6×`** floor; mean `1.986e-03` = `7582.7×` floor).
- **SWORDS substitute decay AUCs (within-item, 2,000 item-bootstrap 95% CIs):** acceptable vs unacceptable: `AUC(b_ws) = 0.3327` [0.3157, 0.3499], `AUC(-R_ws) = 0.3853` [0.3673, 0.4044] (strict `>0.5 vs 0`: `b_ws = 0.3034`, `-R_ws = 0.3691`); synonym vs other: `b_ws = 0.4968`, `-R_ws = 0.5240`; antonym vs other: `b_ws = 0.4445`, `-R_ws = 0.4311`.

## Part 1 — SemCor Decay Curves & Parametric Fits
![SemCor JS decay](figures/fig1_semcor_js_decay.png)

![Normalised decay](figures/fig2_normalised_decay.png)

### 1a. `D_target` and `D_pair` vs `|k|` (Overall & Edge-Robust, 2,000-Resample Target Bootstrap 95% CI)

| `|k|` | `D_target` median [95% CI] | `D_target` mean | `D_pair` median | Norm `D_target(|k|)/D(1)` med | Edge-robust `D_target` med | `D_target` med / `JS_noise` |
|---|---|---|---|---|---|---|
| 1 | 1.615e-01 [1.508e-01, 1.783e-01] | 1.918e-01 | 1.638e-01 | 1.0000 | 1.615e-01 | 616683.0× |
| 2 | 5.782e-02 [5.003e-02, 6.586e-02] | 8.333e-02 | 5.434e-02 | 0.3803 | 5.782e-02 | 220715.7× |
| 3 | 2.145e-02 [1.730e-02, 2.804e-02] | 4.147e-02 | 2.254e-02 | 0.1567 | 2.145e-02 | 81877.5× |
| 4 | 8.688e-03 [7.103e-03, 1.064e-02] | 2.163e-02 | 8.530e-03 | 0.0569 | 8.688e-03 | 33166.5× |
| 5 | 5.941e-03 [4.886e-03, 7.555e-03] | 1.544e-02 | 5.828e-03 | 0.0435 | 5.651e-03 | 22679.2× |
| 6 | 3.439e-03 [2.817e-03, 4.042e-03] | 1.316e-02 | 3.530e-03 | 0.0248 | 3.011e-03 | 13126.9× |
| 7 | 2.802e-03 [2.243e-03, 3.550e-03] | 1.189e-02 | 2.898e-03 | 0.0193 | 2.323e-03 | 10696.9× |
| 8 | 2.138e-03 [1.673e-03, 2.592e-03] | 8.966e-03 | 2.271e-03 | 0.0165 | 1.732e-03 | 8161.2× |
| 9 | 2.260e-03 [1.773e-03, 2.748e-03] | 7.353e-03 | 2.333e-03 | 0.0151 | 1.872e-03 | 8629.0× |
| 10 | 1.482e-03 [1.206e-03, 2.006e-03] | 6.082e-03 | 1.551e-03 | 0.0122 | 1.347e-03 | 5657.2× |
| 11 | 1.583e-03 [1.254e-03, 1.871e-03] | 5.249e-03 | 1.566e-03 | 0.0106 | 1.284e-03 | 6044.4× |
| 12 | 1.489e-03 [1.109e-03, 1.845e-03] | 5.931e-03 | 1.576e-03 | 0.0094 | 9.270e-04 | 5683.8× |
| 13 | 1.343e-03 [9.977e-04, 1.655e-03] | 6.708e-03 | 1.301e-03 | 0.0092 | 1.107e-03 | 5128.3× |
| 14 | 9.912e-04 [7.591e-04, 1.407e-03] | 4.548e-03 | 1.026e-03 | 0.0062 | 8.791e-04 | 3783.6× |
| 15 | 9.874e-04 [7.199e-04, 1.424e-03] | 4.436e-03 | 1.056e-03 | 0.0068 | 9.172e-04 | 3769.4× |
| 16 | 6.129e-04 [4.693e-04, 9.893e-04] | 5.943e-03 | 6.879e-04 | 0.0042 | 5.541e-04 | 2339.6× |
| 17 | 9.300e-04 [5.874e-04, 1.449e-03] | 6.736e-03 | 9.136e-04 | 0.0087 | 7.076e-04 | 3550.3× |
| 18 | 5.615e-04 [3.430e-04, 8.342e-04] | 6.406e-03 | 6.008e-04 | 0.0034 | 4.582e-04 | 2143.5× |
| 19 | 4.365e-04 [2.830e-04, 8.063e-04] | 4.216e-03 | 4.808e-04 | 0.0029 | 3.378e-04 | 1666.4× |
| 20 | 4.856e-04 [2.828e-04, 7.128e-04] | 1.986e-03 | 6.310e-04 | 0.0030 | 3.898e-04 | 1853.6× |

### 1b. Per-Target Parametric Fits (Content vs Function vs Overall)

| Slice | `N` | Power-law `b` med (IQR) / `R²` | Exp `L` med (IQR) / `R²` | Power+Floor `F` med (p75) / `R²` | Floor beats power (BIC) |
|---|---|---|---|---|---|
| `overall` | 399 | 1.922 (1.48–2.37) / 0.453 | 3.25 (2.48–4.62) / 0.387 | 2.09e-04 (1.34e-03) / 0.502 | 10.8% [7.8%, 14.0%] |
| `content` | 300 | 1.879 (1.41–2.34) / 0.434 | 3.37 (2.55–4.81) / 0.359 | 2.32e-04 (1.61e-03) / 0.478 | 10.3% [6.7%, 14.0%] |
| `function` | 99 | 2.036 (1.55–2.44) / 0.525 | 2.95 (2.29–4.11) / 0.427 | 1.16e-04 (8.01e-04) / 0.561 | 12.1% [6.1%, 18.2%] |

## Part 2 — Numerical Noise Floor (`fp16` vs `fp32` at `j = +1`, `N = 20` Targets)
- Overall (`9122` candidate-slot pairs): median=`2.620e-07`, IQR=`6.356e-08–5.482e-07`, mean=`3.830e-07`, p90=`9.093e-07`.
- By distance `|k|` (median `JS_noise`): `|k|=1`: `2.77e-07`, `|k|=2`: `3.62e-07`, `|k|=4`: `2.24e-07`, `|k|=6`: `9.49e-08`, `|k|=10`: `2.07e-07`, `|k|=15`: `1.39e-07`, `|k|=20`: `4.89e-07`.

## Part 3 — SWORDS Decay by Substitute Type (`N = 978` Items)
![SWORDS decay by type](figures/fig3_swords_decay_by_type.png)

### 3a. Magnitude `D_ws(1)`, Slope `b_ws`, Far/Near Ratio `R_ws`, and Curve Values
*(Note: `3` items have item-mean `D(1) < 1e-4`, causing extreme ratio outliers in arithmetic means; median item-normalised curves and raw means are shown below, with raw arithmetic means retained in `results.json`.)*

| Category | `N_items` | Raw `D_ws(1)` mean [95% CI] | Slope `b_ws` mean [95% CI] | Far/Near `R_ws` med [95% CI] | Norm med `|k|=1 / 2 / 4 / 8 / 15` | Raw mean `|k|=1 / 2 / 4 / 8 / 15` |
|---|---|---|---|---|---|---|
| `acceptable` | 742 | 0.1740 [0.1615, 0.1863] | 1.934 [1.870, 1.995] | 0.0419 [0.0373, 0.0453] | 0.586 / 0.127 / 0.0157 / 0.0041 / 0.0015 | 0.1740 / 0.0658 / 0.0163 / 0.0057 / 0.0021 |
| `unacceptable` | 976 | 0.2924 [0.2816, 0.3031] | 2.186 [2.134, 2.240] | 0.0241 [0.0220, 0.0276] | 1.123 / 0.355 / 0.0280 / 0.0054 / 0.0023 | 0.2924 / 0.1144 / 0.0246 / 0.0058 / 0.0027 |
| `synonym` | 812 | 0.2519 [0.2392, 0.2652] | 2.127 [2.068, 2.187] | 0.0282 [0.0247, 0.0331] | 0.942 / 0.225 / 0.0220 / 0.0040 / 0.0017 | 0.2519 / 0.0979 / 0.0214 / 0.0063 / 0.0023 |
| `antonym` | 83 | 0.1317 [0.1031, 0.1623] | 2.291 [2.114, 2.464] | 0.0421 [0.0182, 0.0559] | 0.379 / 0.124 / 0.0153 / 0.0022 / 0.0008 | 0.1317 / 0.0706 / 0.0136 / 0.0017 / 0.0049 |
| `other` | 978 | 0.2538 [0.2441, 0.2633] | 2.100 [2.047, 2.154] | 0.0300 [0.0269, 0.0336] | 1.000 / 0.335 / 0.0310 / 0.0060 / 0.0024 | 0.2538 / 0.1060 / 0.0249 / 0.0061 / 0.0027 |

### 3b. Within-Item AUCs Using Decay Shape (`b_ws` and `-R_ws`)

| Comparison | `N_items` | Within-item `AUC(b_ws)` [95% CI] | Within-item `AUC(-R_ws)` [95% CI] |
|---|---|---|---|
| Acceptable (`>0.5`) vs Unacceptable (`<=0.5`) | 738 | **0.3327** [0.3157, 0.3499] | **0.3853** [0.3673, 0.4044] |
| Acceptable (`>0.5`) vs Strict `0` | 728 | **0.3034** [0.2852, 0.3226] | **0.3691** [0.3491, 0.3885] |
| WordNet Synonym vs Other | 810 | **0.4968** [0.4829, 0.5116] | **0.5240** [0.5093, 0.5393] |
| WordNet Antonym vs Other | 83 | **0.4445** [0.3742, 0.5148] | **0.4311** [0.3642, 0.5067] |

## Artefacts
- Forge store: `/mnt/storage/simonelusetti/lion/forge/xps/ce808fca/32cc5f1c/js_decay_fits_and_noise.pt`
- Summary JSON: `experiments/js_decay/results.json`
- Figures: `experiments/js_decay/figures/fig1_semcor_js_decay.png`, `fig2_normalised_decay.png`, `fig3_swords_decay_by_type.png`
