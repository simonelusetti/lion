# Coupling Distribution: Weakening vs Frequency

## Module 0 — Data Audit

Audited Forge run `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924` (`sample_meta.pt`, `2,172,948` rows, and `support_and_basis.pt`). **All four modules (1–4) are enabled; zero data were regenerated and zero BERT forward passes were run.**

- **`Δ²` definition (`delta_sq`):** Squared Euclidean norm $\|B^T \Delta\|_2^2$ of the masked, centered focal logit change projected into Run 2's **1024-dim PCA basis $B$** (which captures **99.97%** of full `|S|=6000` energy).
- **Fields in `sample_meta.pt`:** `sent_idx` (int32, 0–18362), `sent_len` (int16, 15–60), `focal_word` (int16, 6–53), `edit_word` (int16, 0–59), `lag_idx` (uint8, 0–11), `type_id` (uint8, 0–119), `orig_tok` (int32), `alt_tok` (int32), `is_punct` (uint8), `fold` (uint8, 0–9), `chunk` (uint8, 0–15), `delta_sq` (float32).
- **Edit grouping (Module 3):** Enabled via `(sent_idx, edit_word, alt_tok)`. Because $K=4$ draws with replacement can sample the same `alt_tok` twice for one `(sent_idx, edit_word)`, we deduplicate `(sent_idx, edit_word, alt_tok, focal_word)` before grouping so each distinct `(edit, focal)` pair enters once.
- **Focal identity (Module 4):** Enabled via `type_id` → `support_and_basis['types']` (120 focal types with `word`, `token_id`, `stratum`, `corpus_count`).
- **Analysis sets:** **Main set** (`1,897,404` samples: excludes orig/alt punctuation, excludes sentence-final edits, keeps focal words with all 12 lags inside — 100% of rows already satisfy interior constraint; `median Δ² = 757.15`, `ε = 7.572e-04`, **`0`** samples within `10×ε`). **Secondary set** (all `2,172,948` samples; `median Δ² = 810.71`, `ε = 8.107e-04`, **`0`** samples within `10×ε`). All CIs use **1,000 sentence-cluster bootstrap resamples**.

---

## Module 1 — Quantile-Offset Curves & Tail Exceedances

For $x = \log(\Delta^2 + \varepsilon)$, we compute $\delta_d(q) = Q_d(q) - Q_{\text{ref}}(q)$ across 27 quantiles from `0.05` to `0.999`. Pure **WEAKENING** predicts flat $\delta_d(q)$; pure **FREQUENCY** predicts strongly negative bulk rising toward `0` in the top tail.

![Module 1 Quantile Offsets](figures/fig1_quantile_offsets.png)

### Quantile Offsets vs `d_ref = ±1` (Main Set / Secondary Set)

| Pair | `δ(0.10)` | `δ(0.50)` (95% CI) | `δ(0.90)` | `δ(0.99)` (95% CI) | `δ(0.999)` (95% CI) | Tail Rise `q50→q99` (Main / Sec) |
|---|---|---|---|---|---|---|
| `-6_vs_-1` | `-2.799` | `-2.632` `[-2.650, -2.614]` | `-2.207` | `-1.634` `[-1.678, -1.592]` | `-1.246` `[-1.314, -1.133]` | `+0.997` / `+1.035` |
| `-5_vs_-1` | `-2.623` | `-2.420` `[-2.440, -2.401]` | `-2.009` | `-1.455` `[-1.498, -1.419]` | `-1.103` `[-1.181, -1.030]` | `+0.965` / `+1.009` |
| `-4_vs_-1` | `-2.385` | `-2.154` `[-2.172, -2.134]` | `-1.764` | `-1.296` `[-1.336, -1.256]` | `-0.975` `[-1.060, -0.919]` | `+0.858` / `+0.897` |
| `-3_vs_-1` | `-1.945` | `-1.706` `[-1.725, -1.690]` | `-1.370` | `-1.014` `[-1.048, -0.977]` | `-0.763` `[-0.842, -0.704]` | `+0.691` / `+0.740` |
| `-2_vs_-1` | `-1.252` | `-1.016` `[-1.033, -1.000]` | `-0.832` | `-0.639` `[-0.669, -0.604]` | `-0.472` `[-0.542, -0.414]` | `+0.378` / `+0.430` |
| `+2_vs_+1` | `-1.265` | `-1.159` `[-1.179, -1.139]` | `-0.950` | `-0.587` `[-0.625, -0.560]` | `-0.398` `[-0.448, -0.364]` | `+0.572` / `+0.528` |
| `+3_vs_+1` | `-1.892` | `-1.791` `[-1.811, -1.773]` | `-1.506` | `-1.023` `[-1.062, -0.986]` | `-0.713` `[-0.782, -0.638]` | `+0.768` / `+0.750` |
| `+4_vs_+1` | `-2.243` | `-2.200` `[-2.221, -2.180]` | `-1.934` | `-1.383` `[-1.419, -1.338]` | `-0.966` `[-1.027, -0.871]` | `+0.817` / `+0.814` |
| `+5_vs_+1` | `-2.435` | `-2.445` `[-2.465, -2.427]` | `-2.169` | `-1.586` `[-1.629, -1.539]` | `-1.063` `[-1.144, -0.986]` | `+0.859` / `+0.892` |
| `+6_vs_+1` | `-2.645` | `-2.661` `[-2.681, -2.641]` | `-2.371` | `-1.724` `[-1.767, -1.683]` | `-1.177` `[-1.266, -1.123]` | `+0.937` / `+0.867` |

### Reference `d_ref = ±2` & Adjacent Far Pairs (Main Set)

| Comparison | `δ(0.50)` | `δ(0.99)` | `δ(0.999)` | Rise `q50→q99` |
|---|---|---|---|---|
| `-6_vs_-2` | `-1.615` | `-0.995` | `-0.774` | `+0.620` |
| `-5_vs_-2` | `-1.404` | `-0.816` | `-0.631` | `+0.587` |
| `-4_vs_-2` | `-1.138` | `-0.658` | `-0.503` | `+0.480` |
| `-3_vs_-2` | `-0.689` | `-0.376` | `-0.291` | `+0.314` |
| `+3_vs_+2` | `-0.632` | `-0.436` | `-0.315` | `+0.196` |
| `+4_vs_+2` | `-1.041` | `-0.796` | `-0.568` | `+0.245` |
| `+5_vs_+2` | `-1.287` | `-0.999` | `-0.665` | `+0.287` |
| `+6_vs_+2` | `-1.503` | `-1.138` | `-0.778` | `+0.365` |
| `-6_vs_-5` | `-0.211` | `-0.179` | `-0.143` | `+0.032` |
| `+6_vs_+5` | `-0.216` | `-0.138` | `-0.113` | `+0.078` |
| `-5_vs_-4` | `-0.266` | `-0.159` | `-0.128` | `+0.107` |
| `+5_vs_+4` | `-0.245` | `-0.203` | `-0.098` | `+0.042` |

### Tail Exceedance Probabilities `P(Δ² > t | d)` (Main Set)

| Threshold | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `p90` (`t=6505`) | 0.0149 | 0.0207 | 0.0299 | 0.0551 | 0.1258 | 0.3647 | 0.3523 | 0.1144 | 0.0504 | 0.0254 | 0.0172 | 0.0125 |
| `p99` (`t=25215`) | 0.0003 | 0.0006 | 0.0007 | 0.0017 | 0.0060 | 0.0444 | 0.0533 | 0.0072 | 0.0019 | 0.0008 | 0.0005 | 0.0002 |
| `p99.9` (`t=46569`) | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 0.0003 | 0.0055 | 0.0052 | 0.0003 | 0.0001 | 0.0000 | 0.0000 | 0.0000 |

---

## Module 2 — Nested Lognormal (Gaussian in `x`) Mixture Models

Shared background $G_0$ (1 Gaussian for $K=2$; 2-Gaussian shared background for $K=3$) plus coupled component $G_1(d) = \mathcal{N}(\mu_1 + s_d, \sigma_1^2)$ with $s_{+1} = 0$ and mixing weight $\pi_d$.

![Module 2 Mixture Models](figures/fig2_mixture_models.png)

| Set & K | Model | Params | 5-Fold Held-Out LL | ΔCV LL vs BOTH | BIC |
|---|---|---|---|---|---|
| Main `K2` | `freq_only` | 16 | `-3,313,765.1` | `-31,351.3` | `6,627,628.6` |
| Main `K2` | `weak_only` | 16 | `-3,289,605.1` | `-7,191.3` | `6,579,294.6` |
| Main `K2` | `both` | 27 | `-3,282,413.8` | `+0.0` | `6,565,040.2` |
| Main `K3` | `freq_only` | 19 | `-3,310,665.9` | `-28,279.3` | `6,621,460.8` |
| Main `K3` | `weak_only` | 19 | `-3,288,188.4` | `-5,801.7` | `6,576,668.4` |
| Main `K3` | `both` | 30 | `-3,282,386.7` | `+0.0` | `6,565,534.8` |
| Secondary `K2` | `freq_only` | 16 | `-3,776,246.9` | `-39,872.9` | `7,552,588.5` |
| Secondary `K2` | `weak_only` | 16 | `-3,745,922.5` | `-9,548.4` | `7,491,917.4` |
| Secondary `K2` | `both` | 27 | `-3,736,374.1` | `+0.0` | `7,472,949.4` |
| Secondary `K3` | `freq_only` | 19 | `-3,771,897.5` | `-35,362.5` | `7,543,918.9` |
| Secondary `K3` | `weak_only` | 19 | `-3,743,829.2` | `-7,294.3` | `7,487,980.7` |
| Secondary `K3` | `both` | 30 | `-3,736,534.9` | `+0.0` | `7,473,401.8` |

### Estimated `π_d` and `s_d` under `BOTH` (Main Set, 95% Cluster Bootstrap CI)

| Parameter | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `K2` `π_d` | 0.017 | 0.123 | 0.344 | 0.627 | 0.850 | 0.981 | 0.961 | 0.758 | 0.489 | 0.251 | 0.038 | 0.108 |
| `K2` `s_d` | -5.45 | -1.27 | -1.35 | -1.19 | -0.78 | +0.04 | +0.00 | -0.83 | -1.14 | -1.36 | -0.97 | -3.84 |
| `K3` `π_d` | 0.038 | 0.190 | 0.401 | 0.662 | 0.864 | 0.983 | 0.965 | 0.781 | 0.535 | 0.314 | 0.108 | 0.000 |
| `K3` `s_d` | -0.83 | -1.30 | -1.36 | -1.21 | -0.78 | +0.05 | +0.00 | -0.84 | -1.17 | -1.37 | -1.17 | -0.00 |

---

## Module 3 — Within-Edit Far Profiles (`|d| ≥ 3`)

Deduplicated on `(sent_idx, edit_word, alt_tok, focal_word)` and grouped by edit `(sent_idx, edit_word, alt_tok)` requiring ≥ 2 distinct far focals.

![Module 3 Within-Edit Concentration](figures/fig3_within_edit.png)

| Set | Edits (≥2 far) | Peak Share Obs (95% CI) | Peak Share Shuffle | Excess | Gini Obs (95% CI) | Gini Shuffle | Excess | Peaks at `±3` (vs Avail `±3`) |
|---|---|---|---|---|---|---|---|---|
| Main | `159,438` (≥3: `26,729`) | `0.6914` `[0.6898, 0.6930]` | `0.7652 ± 0.0003` | `-0.0737` | `0.2292` `[0.2275, 0.2308]` | `0.3045 ± 0.0003` | `-0.0753` | `34.8%` (avail `26.1%`) |
| Secondary | `183,189` (≥3: `30,801`) | `0.6900` `[0.6884, 0.6915]` | `0.7635 ± 0.0003` | `-0.0735` | `0.2279` `[0.2263, 0.2294]` | `0.3030 ± 0.0003` | `-0.0751` | `34.8%` (avail `26.0%`) |

---

## Module 4 — What Predicts a Large Far Response (`|d| ≥ 3`)

Sentence co-occurrence PMI computed over `210,544` WikiText-103 sentences (add-1 smoothed). Regressing far $x$ on `(a) d`, `(b) d + focal class / focal token`, and `(c) + PMI(orig, focal)`:

![Module 4 Far Predictors](figures/fig4_far_predictors.png)

| Model | Main `R²` (95% CI) | Main 5-Fold CV `R²` | Secondary `R²` | Secondary CV `R²` |
|---|---|---|---|---|
| (a) Lag `d` alone | `0.0498` `[0.0485, 0.0512]` | `0.0498` | `0.0479` | `0.0479` |
| (b1) `d` + freq-bin × stratum | `0.0773` `[0.0753, 0.0792]` | `0.0771` | `0.0775` | `0.0773` |
| (b2) `d` + focal token ID (120 types) | `0.0910` `[0.0888, 0.0932]` | `0.0894` | `0.0908` | `0.0894` |
| (c1) `(b1)` + PMI(orig, focal) | `0.1122` `[0.1098, 0.1145]` | `0.1120` | `0.1021` | `0.1019` |
| (c2) `(b2)` + PMI(orig, focal) | `0.1266` `[0.1241, 0.1291]` | `0.1251` | `0.1161` | `0.1147` |
| (c3) `(b2)` + PMI + PPMI + cooc>0 | `0.1266` `[0.1241, 0.1291]` | `0.1251` | `0.1165` | `0.1151` |
| PMI alone | `0.0229` `[0.0218, 0.0241]` | `0.0229` | `0.0157` | `0.0157` |

Incremental $\Delta R^2$ (Main): focal token over `d` = `+0.0411`; PMI over `(d + focal token)` = `+0.0356` (Pearson $r(\text{PMI}, x) = +0.1514$).

---

## Verdict Table

| Question | Finding | Deciding Numbers (Main Set) |
|---|---|---|
| **Dominant mechanism** | **mixed (WEAKENING + FREQUENCY; WEAKENING larger in bulk)** | See rows below |
| **Module 1: Quantile shape (`|d|≥4` vs `±1`)** | `δ(q)` median `-2.419`, `q99` `-1.513`, `q999` `-1.088` | Tail rise `q50→q99 = +0.906`, `q50→q999 = +1.330` (flat = weakening, rise toward 0 = frequency) |
| **Module 2: Nested CV LL (`K=2` / `K=3`)** | `BOTH` > `WEAK-ONLY` vs `FREQ-ONLY` | `K2`: FREQ `-3,313,765`, WEAK `-3,289,605`, BOTH `-3,282,414`; `K3`: FREQ `-3,310,666`, WEAK `-3,288,188`, BOTH `-3,282,387` |
| **Module 2: `π_d` & `s_d` trends (`K=2 BOTH`)** | `π_d` near→far: `0.971 → 0.147`; `s_d` far: `-2.374` | Both mixing weight and location shift move with `|d|` |
| **Module 3: Within-edit concentration** | Peak share `0.6914` vs shuffle `0.7652` (`-0.0737`) | Gini `0.2292` vs shuffle `0.3045` (`-0.0753`); `34.8%` peaks at `±3` (avail `26.1%`) |
| **Module 4: Far predictors** | `d`: `0.0498` → `+focal`: `0.0910` → `+PMI`: `0.1266` | Pair PMI adds `ΔR² = +0.0356` (`r = +0.1514`) |
| **Main vs Secondary agreement** | **Yes — main and secondary sets agree on quantile shape, nested-model ranking, and within-edit concentration** | Sec far `q50→q99` rise `+0.919`; Sec peak share excess `-0.0735` |

One JSON per module saved in `experiments/coupling_distribution/module{0,1,2,3,4}_*.json`.
