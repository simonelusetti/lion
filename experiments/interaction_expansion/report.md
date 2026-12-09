# Interaction Expansion (Möbius / Harsanyi Decomposition of Off-Focal Log-Probabilities)

## Setup & Notes

- **Model & precision:** `bert-base-cased` (eval mode, `fp16` forward passes; float64 Fisher inner products & Möbius inversion). Exact Möbius identity error `max |Σ_S φ_S − ℓ_all| = 3.55e-15`.
- **Shared support & focal slot handling:** Reused `|S| = 6,000` from `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924/support_and_basis.pt`. For each focal word $w$, $w$'s own logit is dropped (`-inf`) before renormalizing over $S \setminus \{w\}$; when $w \in S$, its coordinate in $\ell$ is set to `0` after centering over $S \setminus \{w\}$ (contributing 0 to both Fisher and Euclidean norms).
- **Whole-word masking caveat:** Removing a word replaces all of its WordPiece tokens with `[MASK]`, preserving its subword count and therefore leaking word length as part of the masking operator.
- **Sample:** `1,000` distinct-sentence WikiText-103 focal positions (15–40 words; `{'content': 333, 'proper': 333, 'function': 334}`), `±4` window ($2^8 = 256$ subsets/focal), mean `ℓ_∅` mask rate `8 / L = 0.302` (range `0.200`–`0.533`).
- **Persisted Forge artefacts (`/mnt/storage/simonelusetti/lion/forge/xps/b6496201/b94e591f`):**
  - `/mnt/storage/simonelusetti/lion/forge/xps/b6496201/b94e591f/phi_order1_and_2.pt` (`p_all`, `delta_W`, `phi_1`, `phi_2`, `loo` for all 1,000 focals)
  - `/mnt/storage/simonelusetti/lion/forge/xps/b6496201/b94e591f/per_focal_summaries.pt` (float64 per-focal T2/T3 arrays)
- **Total wall time:** `112.9s` (`1.9 min`).

---

## Module T1 — Masking vs Marginalising

On `300` single-wordpiece `(focal, word)` pairs (top-64 + original covers mean `0.9552` of BERT's MLM probability mass $q$) and `150` `(focal, j, k)` pairs (64 sequential samples):

![T1 and T2](figures/fig1_t1_t2.png)

| Comparison | Fisher Cosine (mean / med) | Fisher Rel Err (mean / med) | Euclid Cosine (mean) | Euclid Rel Err (mean) |
|---|---|---|---|---|
| Singles (`LOO_mask` vs `LOO_marg`, `n=300`) | `0.238` / `0.327` | `83.179` / `10.106` | `0.304` | `41.689` |
| Pairs (`I_jk_mask` vs `I_jk_marg`, `n=150`) | `0.026` / `-0.024` | `38.196` / `11.703` | `0.036` | `26.833` |

KL comparison on singles: mean `KL(p_all || p_mask) = 0.2436` vs `KL(p_all || p_marg) = 0.0306` (ratio `7.97×`, Pearson `r = 0.339`).

---

## Module T2 — Low-Order Sufficiency (Main Go / No-Go)

Truncation error $R_k = \|\Delta_W - \sum_{1\le|S|\le k} \varphi_S\|_F^2 / \|\Delta_W\|_F^2$ and normalized per-order energy $\sum_{|S|=k}\|\varphi_S\|_F^2 / \|\Delta_W\|_F^2$ across all 1,000 focals (`±4` window):

| Order `k` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` |
|---|---|---|---|---|---|---|---|---|
| Overall Fisher `R_k` (mean) | 4.5271 | 14.5330 | 29.7913 | 34.8118 | 22.3855 | 6.7419 | 0.7908 | 0.0000 |
| Overall Fisher `R_k` (median) | 2.3015 | 6.4964 | 12.0796 | 12.8174 | 6.8197 | 1.8931 | 0.2699 | 0.0000 |
| Overall Euclid `R_k` (mean) | 1.9832 | 6.3648 | 12.7444 | 14.6163 | 9.1874 | 2.7264 | 0.3161 | 0.0000 |
| Norm per-order energy (Fisher) | 2.7391 | 4.9277 | 6.5788 | 6.6493 | 5.3436 | 3.4846 | 1.7078 | 0.7908 |
| Function stratum Fisher `R_k` | 4.3546 | 14.6043 | 28.5418 | 34.9915 | 21.9630 | 6.0130 | 0.6056 | 0.0000 |
| Content stratum Fisher `R_k` | 5.7618 | 17.7489 | 39.7867 | 45.6705 | 29.5693 | 9.4114 | 1.0045 | 0.0000 |
| Proper stratum Fisher `R_k` | 3.4656 | 11.2455 | 21.0491 | 23.7729 | 15.6255 | 4.8035 | 0.7628 | 0.0000 |
| Low mask-rate tercile `R_k` | 4.0555 | 11.7853 | 24.2653 | 27.1629 | 13.5102 | 2.7287 | 0.3074 | 0.0000 |
| Mid mask-rate tercile `R_k` | 4.4533 | 15.8409 | 32.9657 | 38.7450 | 26.9249 | 7.7192 | 0.7829 | 0.0000 |
| High mask-rate tercile `R_k` | 5.1244 | 16.0561 | 32.2421 | 38.7231 | 26.9513 | 10.0167 | 1.3265 | 0.0000 |

---

## Module T3 — Own-Term Share vs Interaction Residual in `LOO_d`

Slopes against $|d|$ (Fisher, 500 sentence bootstrap resamples): $\alpha_d$ slope = **`-0.0746`** `[-0.0891, -0.0590]`; interaction residual slope = **`-0.0773`** `[-0.0944, -0.0612]`.

![T3 Interactions](figures/fig2_t3_interactions.png)

| Lag `d` | `α_d` Fisher (95% CI) | Resid Fisher (95% CI) | `α_d` Euclid | Resid Euclid |
|---|---|---|---|---|
| `-4` | `0.063` `[0.030, 0.097]` | `1.328` `[1.287, 1.368]` | `0.069` | `1.253` |
| `-3` | `0.106` `[0.046, 0.175]` | `1.712` `[1.642, 1.781]` | `0.097` | `1.556` |
| `-2` | `0.115` `[0.054, 0.182]` | `1.806` `[1.740, 1.876]` | `0.133` | `1.639` |
| `-1` | `0.319` `[0.266, 0.375]` | `1.556` `[1.496, 1.624]` | `0.339` | `1.375` |
| `+1` | `0.274` `[0.225, 0.316]` | `1.515` `[1.462, 1.572]` | `0.343` | `1.333` |
| `+2` | `0.127` `[0.069, 0.185]` | `1.767` `[1.700, 1.825]` | `0.124` | `1.612` |
| `+3` | `0.039` `[-0.017, 0.085]` | `1.660` `[1.605, 1.721]` | `0.087` | `1.534` |
| `+4` | `0.065` `[0.030, 0.100]` | `1.295` `[1.250, 1.343]` | `0.065` | `1.214` |

Pairwise `φ_{d,d'}`: across all 28 pairs in $W$, mean fraction of focals with negative $\langle \varphi_{d,d'}, \varphi_d + \varphi_{d'} \rangle_F$ (redundancy) is **`77.8%`**. Top 8 normalized pairwise interactions:

| Pair `(d, d')` | Mean `||φ_{d,d'}||_F` | Ratio to mean single norm | Frac Redundant (`<0`, Fisher) |
|---|---|---|---|
| `(+2,+3)` | `0.452` | `0.858` | `88.6%` |
| `(-2,-1)` | `0.589` | `0.839` | `87.8%` |
| `(-4,-3)` | `0.367` | `0.835` | `89.5%` |
| `(-3,-2)` | `0.451` | `0.825` | `89.9%` |
| `(+1,+2)` | `0.580` | `0.821` | `86.4%` |
| `(+3,+4)` | `0.332` | `0.802` | `87.8%` |
| `(-1,+1)` | `0.604` | `0.747` | `79.3%` |
| `(-3,-1)` | `0.473` | `0.739` | `81.4%` |

---

## Module T4 — Stability of `φ_d` Across Window Size (`±4` vs `±6`, `n=100`)

Comparing `φ_d` (`|d| ≤ 4`) from the `±4` window against the `±6` window (4,096 subsets/focal): overall Fisher cosine = **`0.548`** (Euclid `0.557`), norm ratio `||φ_6||_F / ||φ_4||_F` mean = **`1.297`** (median `1.058`). In the `±6` window, Fisher truncation errors are **`R_1 = 6.3048`**, **`R_2 = 44.6341`** (Euclid: `R_1 = 3.3183`, `R_2 = 25.6809`).

![T4 and T5](figures/fig3_t4_t5.png)

| Lag `d` | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 |
|---|---|---|---|---|---|---|---|---|
| Fisher cos (±4 vs ±6) | 0.427 | 0.501 | 0.591 | 0.732 | 0.652 | 0.549 | 0.504 | 0.429 |
| Norm ratio `||φ_6||/||φ_4||` (med) | 1.347 | 1.094 | 1.084 | 0.982 | 1.002 | 0.954 | 1.127 | 1.161 |

---

## Module T5 — What Near and Far `φ_d` Move (Form vs Different-Lemma Shifts)

Linearized probability shifts $\delta p(v) = p_{\text{all}}(v)(\varphi_d(v) - \mathbb{E}_{p_{\text{all}}}[\varphi_d])$ partitioned into `(a) form_variant`, `(b) diff_lemma_same_pos`, `(c) diff_lemma_diff_pos`, `(d) unknown` (WordNet POS + morphy + UK/US map + `##` subwords):

### Content Focals (`n=333`): Positive Shift `+δp` / Negative Shift `-δp` Shares (%)

| Lag `d` | Form (`+` / `-`) | Diff-Lemma Same-POS (`+` / `-`) | Diff-Lemma Diff-POS (`+` / `-`) | Unknown (`+` / `-`) | Rand-Other Form (`+`) |
|---|---|---|---|---|---|
| **`p_all` baseline** | `19.7%` | `72.3%` | `2.1%` | `5.9%` | — |
| `-4` | `12.6%` / `22.9%` | `78.8%` / `66.4%` | `3.2%` / `2.8%` | `5.5%` / `7.8%` | `0.7%` |
| `-3` | `16.0%` / `22.2%` | `74.1%` / `68.5%` | `3.5%` / `2.6%` | `6.5%` / `6.7%` | `0.7%` |
| `-2` | `15.5%` / `20.8%` | `76.1%` / `68.2%` | `2.7%` / `3.4%` | `5.7%` / `7.5%` | `0.8%` |
| `-1` | `12.2%` / `24.1%` | `78.2%` / `65.5%` | `3.2%` / `3.1%` | `6.4%` / `7.3%` | `0.7%` |
| `+1` | `16.2%` / `21.7%` | `74.7%` / `68.1%` | `2.9%` / `3.4%` | `6.3%` / `6.9%` | `1.0%` |
| `+2` | `15.8%` / `20.1%` | `74.3%` / `70.1%` | `2.3%` / `3.2%` | `7.5%` / `6.5%` | `0.9%` |
| `+3` | `18.0%` / `20.5%` | `72.9%` / `69.4%` | `2.9%` / `3.0%` | `6.3%` / `7.1%` | `0.7%` |
| `+4` | `15.1%` / `21.6%` | `75.4%` / `68.2%` | `2.8%` / `3.4%` | `6.7%` / `6.8%` | `1.1%` |

---

## Verdict

| Module | Status | Deciding Numbers |
|---|---|---|
| **T1: Masking usable** | **FAIL** | Singles Fisher cos `0.238`, rel err `83.179` (`q_top64=0.955`); Pairs Fisher cos `0.026`, rel err `38.196`. |
| **T2: Low order suffices (go/no-go)** | **FAIL** | `±4` Fisher `R_1 = 4.5271`, **`R_2 = 14.5330`** (median `6.4964`; Euclid `R_2 = 6.3648`); `±6` Fisher `R_2 = 44.6341`. |
| **T3: Interaction share rises with `|d|`** | **FAIL** | `α_d` slope vs `|d|`: `-0.0746` `[-0.0891, -0.0590]`; residual slope: `-0.0773` `[-0.0944, -0.0612]`. |
| **T4: `φ_d` stable (`±4` vs `±6`)** | **FAIL** | Overall Fisher cos `0.548`, median norm ratio `1.058` (mean `1.297`). |
| **T5: Near/far category shift (content)** | **UNCLEAR** | Form share `|d|=1 → |d|=4`: `14.2% → 13.8%`; Diff-lemma share: `79.4% → 80.1%` (p_all form baseline `19.7%`). |

**Overall Verdict: NOT PRODUCTIVE**

One JSON per module saved in `experiments/interaction_expansion/moduleT{1,2,3,4,5}_*.json`.
