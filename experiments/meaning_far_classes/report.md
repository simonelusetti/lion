# Experiment 1: `meaning_far_classes`

## Setup & Common Conventions
- **Model & precision:** `bert-base-cased`, `fp16` forward passes, `float64` algebra.
- **Support `S` (identical to `semcor_factorial`):** 6,000 token IDs from `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924/support_and_basis.pt`; MLM decoder `(E_S, b_S)` sliced to `S`, softmax over all 6,000 tokens at the masked readout position.
- **Slot exclusions (across 470289 scanned SemCor tokens):** multi-WP=40867 (8.7%), punctuation=31223 (6.6%), last-before-SEP=16268 (3.5%).
- **Sample & runtime:** `N = 400` targets (300 content, 100 function), `K = 32` (remaining after `q < 0.005` drop: mean=14.02, median=11.0, IQR=3.0–24.2). Pilot: 30 targets in 151.1s (5.04s/target); actual runtime = 35.3 min.
- **Verification checks:** single-linkage nesting violations = **0**; share monotonicity violations = **0**; 20-target additive identity max error = **`1.776e-15`** (threshold `< 1e-9`).

## Verdict (Numerical)
### Part 1a: `farL vs farR` and `farOdd vs farEven` ARI vs Size-Matched Null (Overall / Content / Function)

| Parametrisation | `m` | Overall `farL-farR` [95% CI] (null mean / p95) | Overall `odd-even` [95% CI] | Content `farL-farR` | Function `farL-farR` |
|---|---|---|---|---|---|
| `absolute` | 2 | 0.1643 [0.1200, 0.2135] (-0.0014 / 0.4636) | 0.2070 [0.1590, 0.2610] | 0.1436 [0.0994, 0.1933] | 0.2585 [0.1213, 0.4053] |
| `absolute` | 3 | 0.2064 [0.1677, 0.2460] (0.0500 / 0.3791) | 0.2705 [0.2293, 0.3140] | 0.2026 [0.1594, 0.2429] | 0.2240 [0.1144, 0.3422] |
| `absolute` | 4 | 0.2911 [0.2482, 0.3343] (0.1099 / 0.3721) | 0.3495 [0.3079, 0.3942] | 0.2676 [0.2245, 0.3102] | 0.3981 [0.2795, 0.5199] |
| `absolute` | 6 | 0.3697 [0.3267, 0.4135] (0.2156 / 0.3628) | 0.4178 [0.3770, 0.4605] | 0.3231 [0.2785, 0.3673] | 0.5820 [0.4605, 0.6896] |
| `relative` | 2 | 0.1546 [0.1096, 0.2011] (-0.0006 / 0.4390) | 0.2091 [0.1616, 0.2589] | 0.1216 [0.0787, 0.1687] | 0.3047 [0.1645, 0.4550] |
| `relative` | 3 | 0.2150 [0.1757, 0.2541] (0.0503 / 0.3870) | 0.2853 [0.2451, 0.3274] | 0.2002 [0.1565, 0.2441] | 0.2825 [0.1727, 0.4043] |
| `relative` | 4 | 0.2751 [0.2323, 0.3196] (0.1088 / 0.3706) | 0.3606 [0.3191, 0.4033] | 0.2544 [0.2120, 0.2983] | 0.3693 [0.2547, 0.4850] |
| `relative` | 6 | 0.3678 [0.3242, 0.4121] (0.2151 / 0.3701) | 0.4055 [0.3654, 0.4472] | 0.3198 [0.2767, 0.3653] | 0.5863 [0.4646, 0.6977] |
| `farthest` | 2 | 0.1467 [0.1018, 0.1934] (-0.0002 / 0.4561) | 0.1752 [0.1284, 0.2227] | 0.1213 [0.0768, 0.1681] | 0.2624 [0.1175, 0.4004] |
| `farthest` | 3 | 0.1784 [0.1437, 0.2160] (0.0517 / 0.3620) | 0.2129 [0.1764, 0.2517] | 0.1492 [0.1114, 0.1856] | 0.3114 [0.2006, 0.4211] |
| `farthest` | 4 | 0.2507 [0.2115, 0.2957] (0.1082 / 0.3654) | 0.2929 [0.2525, 0.3384] | 0.2163 [0.1760, 0.2583] | 0.4074 [0.2919, 0.5272] |
| `farthest` | 6 | 0.3455 [0.3011, 0.3887] (0.2151 / 0.3651) | 0.3791 [0.3386, 0.4227] | 0.2916 [0.2488, 0.3350] | 0.5911 [0.4687, 0.7013] |

Reference `nearL vs nearR` and cross `far vs near` ARIs (Overall, `absolute` cutoff):

| `m` | `nearL-nearR` [95% CI] (null) | `farL-nearR` [95% CI] | `farR-nearL` [95% CI] |
|---|---|---|---|
| 2 | 0.1092 [0.0666, 0.1525] (-0.0006) | 0.0621 [0.0269, 0.1019] | 0.1337 [0.0905, 0.1781] |
| 3 | 0.1828 [0.1435, 0.2231] (0.0489) | 0.1565 [0.1178, 0.1962] | 0.2125 [0.1740, 0.2532] |
| 4 | 0.1999 [0.1590, 0.2400] (0.1091) | 0.2121 [0.1737, 0.2547] | 0.2452 [0.2030, 0.2876] |
| 6 | 0.3219 [0.2783, 0.3673] (0.2131) | 0.3092 [0.2659, 0.3565] | 0.3374 [0.2927, 0.3826] |

![Part 1a ARI](figures/fig1_part1a_ari.png)

### Part 1b: Meaning Share `I_T / I` vs Cutoff `c = 3..8` & Plateau Check (`Δ < 0.05` over 3 consecutive `c`)
![Part 1b Share](figures/fig2_part1b_share_vs_c.png)

| Group | `τ` mult | `c=3` | `c=4` | `c=5` | `c=6` | `c=7` | `c=8` | Relative (`ρ=0.2`) | Farthest (`f=4`) | Plateau (`<0.05` / 3 consec.) |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 0.5× | 0.589 | 0.343 | 0.232 | 0.160 | 0.115 | 0.088 | 0.189 | 0.113 | NO |
| overall | 1.0× | 0.097 | 0.055 | 0.034 | 0.027 | 0.021 | 0.016 | 0.029 | 0.020 | YES (4–6, Δ=0.0272) |
| overall | 2.0× | 0.022 | 0.015 | 0.012 | 0.011 | 0.007 | 0.006 | 0.008 | 0.006 | YES (3–5, Δ=0.0104) |
| content | 0.5× | 0.555 | 0.310 | 0.204 | 0.137 | 0.101 | 0.078 | 0.157 | 0.092 | NO |
| content | 1.0× | 0.093 | 0.054 | 0.034 | 0.027 | 0.020 | 0.015 | 0.028 | 0.021 | YES (4–6, Δ=0.0273) |
| content | 2.0× | 0.022 | 0.016 | 0.012 | 0.010 | 0.007 | 0.006 | 0.009 | 0.006 | YES (3–5, Δ=0.0099) |
| function | 0.5× | 0.694 | 0.443 | 0.316 | 0.231 | 0.159 | 0.116 | 0.286 | 0.176 | NO |
| function | 1.0× | 0.109 | 0.057 | 0.034 | 0.029 | 0.026 | 0.021 | 0.031 | 0.018 | YES (4–6, Δ=0.0271) |
| function | 2.0× | 0.024 | 0.012 | 0.012 | 0.012 | 0.008 | 0.005 | 0.006 | 0.005 | YES (3–5, Δ=0.0118) |

## Artefacts
- Forge store: `/mnt/storage/simonelusetti/lion/forge/xps/e4963a02/d4682c93/exp1_targets_and_records.pt`
- Summary JSON: `experiments/meaning_far_classes/results.json`
- Figures: `experiments/meaning_far_classes/figures/fig1_part1a_ari.png`, `fig2_part1b_share_vs_c.png`
