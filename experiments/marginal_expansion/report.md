# Marginalised Context-Removal Expansion (`marginal_expansion`)

## Setup & Removal Operator Coverage
- **Model & precision:** `bert-base-cased`, `fp16` forward passes, `float64` probability/log-prob algebra; shared support $|S| = 6000$ from `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924`.
- **Focal sample:** 1000 focals ({'content': 333, 'proper': 333, 'function': 334}), exact same seed & sentence filter as `interaction_expansion`.
- **Readouts reported everywhere:** PRIMARY **off-focal** (focal visible, own logit dropped) and SECONDARY **masked-focal** (focal slot `[MASK]`, all context words filled).
- **Window-word skipping:** 763/11673 in-bounds window slots skipped as multi-WordPiece (6.54%); 327 out-of-bounds slots (at `|d| in {5, 6}`). All candidates restricted to single-WordPiece non-special tokens.
- **Proposal mass covered (`q`):** singles top-64+orig mean=0.9608 (median=0.9986); pairs 16×16 mean=0.8225 (median=0.9161); triples 8×8×8 mean=0.6383 (median=0.6843).
- **Total runtime:** 40.67 min.

## Verdict Table (Both Readouts)

| Module | Off-focal (Primary) | Off-focal Deciding Numbers | Masked-focal (Secondary) | Masked-focal Deciding Numbers |
|---|---|---|---|---|
| **M1** Converged & above noise (`cos(64,128) >= 0.9`) | **Unclear** | cos(64,128)=0.9990, split-half=0.4358 | **Unclear** | cos(64,128)=0.9948, split-half=0.4562 |
| **M2** Order-2 suffices (**go/no-go**, `R_2 <= 0.2`) | **Pass** | R1=0.5110, R2=0.1457 (med 0.0200) | **Unclear** | R1=0.5879, R2=0.2043 (med 0.0300) |
| **M3** Interaction structure (descriptive) | *See M3* | near×near rel=2.207, far×far=0.973 | *See M3* | near×near rel=3.264, far×far=1.140 |
| **M4** `U_d` stable (`cos >= 0.8`) | **Unclear** | cos=0.7141 (med 0.9616) | **Unclear** | cos=0.7987 (med 0.9793) |
| **M5** Near/far form→lemma shift (content `+dp`) | **Unclear** | form 0.185→0.182, diff-lem 0.747→0.751 | **Pass** | form 0.380→0.333, diff-lem 0.575→0.619 |

**Better-behaved readout:** **masked-focal** (composite M1 convergence + M4 stability − M2 residual: off-focal 1.567 vs masked-focal 1.589).

## M1 — Convergence & Noise Floor
![M1 convergence and KL](figures/fig1_m1_convergence_kl.png)

| Readout | K=16 cos (norm rat / Eucl cos) | K=32 cos (norm rat / Eucl cos) | K=64 cos (norm rat / Eucl cos) | Split-half cos (norm rat) |
|---|---|---|---|---|
| Off-focal | 0.9899 (0.979 / 0.951) | 0.9958 (0.988 / 0.972) | 0.9990 (0.995 / 0.988) | 0.4358 (1.583) |
| Masked-focal | 0.9697 (0.950 / 0.923) | 0.9841 (0.970 / 0.951) | 0.9948 (0.987 / 0.979) | 0.4562 (2.239) |

Per-`|d|` K=64 vs K=128 Fisher cosine and split-half cosine:

| `|d|` | Off K=64 cos | Off split-half | Msk K=64 cos | Msk split-half |
|---|---|---|---|---|
| 1 | 0.9991 | 0.4747 | 0.9935 | 0.4862 |
| 2 | 0.9994 | 0.3925 | 0.9908 | 0.4460 |
| 3 | 0.9982 | 0.4832 | 0.9938 | 0.4908 |
| 4 | 0.9991 | 0.4456 | 0.9939 | 0.4566 |
| 5 | 0.9991 | 0.4325 | 0.9991 | 0.4470 |
| 6 | 0.9993 | 0.3853 | 0.9981 | 0.4099 |

Unique information `KL(p_all || p_{-d})` (nats) by signed lag and stratum:

| Lag | Off mean (med / p90) | Msk mean (med / p90) |
|---|---|---|
| `-6` | 0.0125 (0.0002 / 0.0208) | 0.0104 (0.0000 / 0.0087) |
| `-5` | 0.0169 (0.0002 / 0.0249) | 0.0150 (0.0000 / 0.0093) |
| `-4` | 0.0171 (0.0005 / 0.0385) | 0.0164 (0.0001 / 0.0197) |
| `-3` | 0.0283 (0.0009 / 0.0551) | 0.0330 (0.0001 / 0.0415) |
| `-2` | 0.0382 (0.0007 / 0.0656) | 0.0501 (0.0003 / 0.0571) |
| `-1` | 0.0860 (0.0026 / 0.2097) | 0.1523 (0.0019 / 0.2391) |
| `+1` | 0.0917 (0.0033 / 0.2077) | 0.1216 (0.0019 / 0.2444) |
| `+2` | 0.0410 (0.0005 / 0.0760) | 0.0456 (0.0002 / 0.0580) |
| `+3` | 0.0183 (0.0006 / 0.0508) | 0.0192 (0.0001 / 0.0210) |
| `+4` | 0.0146 (0.0003 / 0.0274) | 0.0114 (0.0000 / 0.0157) |
| `+5` | 0.0183 (0.0002 / 0.0234) | 0.0191 (0.0000 / 0.0099) |
| `+6` | 0.0119 (0.0001 / 0.0161) | 0.0055 (0.0000 / 0.0060) |

By stratum (mean / median nats): function: off 0.0495/0.0012, msk 0.0407/0.0002, content: off 0.0288/0.0004, msk 0.0457/0.0002, proper: off 0.0226/0.0002, msk 0.0422/0.0000.

## M2 — Order-2 Sufficiency (Go/No-Go)
![M2 sufficiency](figures/fig2_m2_sufficiency.png)

Evaluated on 200 triples (100 within `±3`, 100 spanning near & far):

| Readout | Slice | Order-1 `R_F` mean (med) | Order-2 `R_F` mean (med) | 3rd-order `||r||_F / ||D||_F` mean (med) | Order-1 `R_E` mean | Order-2 `R_E` mean |
|---|---|---|---|---|---|---|
| Off-focal | Within ±3 | 0.5306 (0.3320) | 0.1414 (0.0225) | 0.2418 (0.1501) | 0.7614 | 0.4123 |
| Off-focal | Near & Far | 0.4913 (0.1787) | 0.1501 (0.0182) | 0.2311 (0.1348) | 0.8183 | 0.4602 |
| Off-focal | **Overall** | 0.5110 (0.2374) | 0.1457 (0.0200) | 0.2364 (0.1415) | 0.7899 | 0.4363 |
| Masked-focal | Within ±3 | 0.5836 (0.3251) | 0.1447 (0.0230) | 0.2528 (0.1516) | 1.6582 | 1.5235 |
| Masked-focal | Near & Far | 0.5923 (0.2017) | 0.2640 (0.0331) | 0.3212 (0.1819) | 9.9480 | 8.5899 |
| Masked-focal | **Overall** | 0.5879 (0.2358) | 0.2043 (0.0300) | 0.2870 (0.1732) | 5.8031 | 5.0567 |

## M3 — Pairwise Interactions vs Distance
![M3 interactions](figures/fig3_m3_interactions.png)

Computed across 300 focals × all 66 lag pairs (`±1..±6`). Block summary (`near = |d|<=2`, `far = |d|>=4`):

| Block | Off rel-size `||I||_F/(||U_d||_F+||U_d'||_F)` | Off redundancy frac | Msk rel-size | Msk redundancy frac |
|---|---|---|---|---|
| Near × Near | 2.2072 | 0.5721 | 3.2635 | 0.6172 |
| Near × Far | 0.3286 | 0.6378 | 0.3512 | 0.6708 |
| Far × Far | 0.9728 | 0.6145 | 1.1397 | 0.6120 |

By distance gap `|d - d'|`:

| Gap | Off rel-size | Off redundancy | Msk rel-size | Msk redundancy |
|---|---|---|---|---|
| 1 | 3.4707 | 0.5364 | 4.6435 | 0.5365 |
| 2 | 0.8083 | 0.5861 | 0.8133 | 0.6032 |
| 3 | 0.4169 | 0.6115 | 0.4233 | 0.6592 |
| 4 | 0.2510 | 0.6261 | 0.2711 | 0.6592 |
| 5 | 0.2525 | 0.6443 | 0.2669 | 0.6830 |
| 6 | 0.2700 | 0.6155 | 0.2399 | 0.6756 |
| 7 | 0.2354 | 0.6604 | 0.2407 | 0.6834 |
| 8 | 0.2310 | 0.6345 | 0.2457 | 0.6437 |
| 9 | 0.2367 | 0.6120 | 0.2866 | 0.6268 |
| 10 | 0.2550 | 0.6283 | 0.3127 | 0.6347 |
| 11 | 0.2016 | 0.6463 | 0.2203 | 0.6633 |
| 12 | 0.2172 | 0.6828 | 0.2342 | 0.6567 |

## M4 — Stability of `U_d` Under a Single Far-Word Replacement
![M4 and M5](figures/fig4_m4_m5.png)

Tested on 200 focals (`|d| <= 3`, replacing one single-WP word at `|d| >= 5`, opposite side preferred):

| Readout | Overall Fisher cos mean (med) | Overall norm ratio mean (med) | Overall Euclidean cos |
|---|---|---|---|
| Off-focal | 0.7141 (0.9616) | 1.3254 (1.0047) | 0.7916 |
| Masked-focal | 0.7987 (0.9793) | 1.1430 (0.9952) | 0.8683 |

Per near lag (Fisher cosine mean): `-3`: off 0.713 / msk 0.732, `-2`: off 0.690 / msk 0.752, `-1`: off 0.764 / msk 0.901, `+1`: off 0.749 / msk 0.912, `+2`: off 0.685 / msk 0.772, `+3`: off 0.685 / msk 0.724.

## M5 — What `U_d` Moves (Linearized Shifts `dp` by Category)

Content-focal positive-shift (`+dp`) and negative-shift (`-dp`) shares across signed lags (with `p_all` baseline and random-other-focal `+dp` baseline):

### Off-focal (content focals, n=333)
`p_all` baseline: form=0.197, diff-lem/same-POS=0.723, diff-lem/diff-POS=0.021, unknown=0.059.

| Lag | `+dp` Form | `+dp` SamePOS | `+dp` DiffPOS | `-dp` Form | `-dp` SamePOS | Rand-other `+dp` Form |
|---|---|---|---|---|---|---|
| `-6` | 0.160 | 0.737 | 0.029 | 0.189 | 0.718 | 0.009 |
| `-5` | 0.170 | 0.715 | 0.033 | 0.193 | 0.719 | 0.009 |
| `-4` | 0.203 | 0.705 | 0.026 | 0.177 | 0.730 | 0.008 |
| `-3` | 0.187 | 0.715 | 0.028 | 0.169 | 0.747 | 0.013 |
| `-2` | 0.184 | 0.723 | 0.032 | 0.180 | 0.707 | 0.007 |
| `-1` | 0.172 | 0.722 | 0.032 | 0.195 | 0.712 | 0.008 |
| `+1` | 0.194 | 0.712 | 0.027 | 0.170 | 0.739 | 0.010 |
| `+2` | 0.191 | 0.708 | 0.032 | 0.201 | 0.705 | 0.006 |
| `+3` | 0.215 | 0.695 | 0.023 | 0.158 | 0.750 | 0.009 |
| `+4` | 0.217 | 0.688 | 0.033 | 0.159 | 0.745 | 0.010 |
| `+5` | 0.167 | 0.745 | 0.029 | 0.184 | 0.726 | 0.004 |
| `+6` | 0.176 | 0.738 | 0.028 | 0.151 | 0.752 | 0.006 |

### Masked-focal (content focals, n=333)
`p_all` baseline: form=0.528, diff-lem/same-POS=0.414, diff-lem/diff-POS=0.018, unknown=0.040.

| Lag | `+dp` Form | `+dp` SamePOS | `+dp` DiffPOS | `-dp` Form | `-dp` SamePOS | Rand-other `+dp` Form |
|---|---|---|---|---|---|---|
| `-6` | 0.342 | 0.580 | 0.027 | 0.267 | 0.641 | 0.005 |
| `-5` | 0.314 | 0.598 | 0.031 | 0.276 | 0.631 | 0.006 |
| `-4` | 0.339 | 0.576 | 0.031 | 0.228 | 0.680 | 0.002 |
| `-3` | 0.360 | 0.567 | 0.025 | 0.205 | 0.708 | 0.004 |
| `-2` | 0.380 | 0.543 | 0.031 | 0.209 | 0.687 | 0.006 |
| `-1` | 0.365 | 0.558 | 0.025 | 0.216 | 0.682 | 0.008 |
| `+1` | 0.401 | 0.534 | 0.024 | 0.188 | 0.695 | 0.003 |
| `+2` | 0.375 | 0.562 | 0.023 | 0.238 | 0.678 | 0.002 |
| `+3` | 0.344 | 0.584 | 0.024 | 0.226 | 0.677 | 0.007 |
| `+4` | 0.326 | 0.603 | 0.027 | 0.265 | 0.648 | 0.006 |
| `+5` | 0.343 | 0.581 | 0.033 | 0.227 | 0.666 | 0.005 |
| `+6` | 0.331 | 0.610 | 0.018 | 0.246 | 0.669 | 0.009 |

Overall (`all strata`) near (`|d|<=2`) vs far (`|d|>=4`) `+dp` form-variant share: off-focal: near=0.155 vs far=0.158, masked-focal: near=0.404 vs far=0.367.

## Persisted Artefacts (Forge Store)
- Forge run directory: `/mnt/storage/simonelusetti/lion/forge/xps/688f84b2/f7af44f4`
  - `/mnt/storage/simonelusetti/lion/forge/xps/688f84b2/f7af44f4/U_singles.pt` — `p_all`, `ell_all`, and `U_d` (`K=64+orig`, all 1,000 focals × 12 lags × both readouts, fp16).
  - `/mnt/storage/simonelusetti/lion/forge/xps/688f84b2/f7af44f4/I_pairs_300.pt` — pairwise interactions `I_dd'` (300 focals × 66 pairs × both readouts, fp16).
  - `/mnt/storage/simonelusetti/lion/forge/xps/688f84b2/f7af44f4/triples_200.pt` — triple `D(abc)` and order-2 residuals `D(abc) - pred2` (200 triples × both readouts, fp16).
- Per-module JSON summaries saved in `experiments/marginal_expansion/` (`moduleM1_convergence.json` … `moduleM5_categories.json`).
