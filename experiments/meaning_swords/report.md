# Experiment 2: `meaning_swords`

## Setup & Data Retention
- **Model & support `S`:** `bert-base-cased` (`fp16` passes, `float64` algebra); support `S` (`|S|=6000`) from `/home/simonelusetti/lion/results/forge/xps/2f4377de/dd6db924/support_and_basis.pt`, softmax over `S` at masked readouts (identical to `semcor_factorial`).
- **SWORDS retention:** 978/1132 targets (86.4%) and 31917/68683 substitutes (46.5%) retained after single-WP & `>=2` far-slots-per-side filter. Context word length: min=15, p25=37, med=53, p75=73, max=123.
- **Slot exclusions (across 57025 tokens):** multi-WP=3253, punctuation=9535, last-before-SEP=1072.
- **Sample & runtime:** `N = 978` items evaluated (`K = 32` + SWORDS substitutes + orig; mean remaining cands=48.1, med=45.0). Pilot: 30 items in 19.1s; actual runtime = 11.1 min.

## Verdict: AUC, Spearman & Antonym Far-Class Rates
![SWORDS AUC and antonyms](figures/fig1_swords_auc_and_antonyms.png)

### Substitutability Scoring (Item-Bootstrap 95% CIs, 2,000 Resamples; SWORDS Acceptability Threshold `score > 0.5`)

| Score | AUC (`score > 0.5`) [95% CI] | AUC strict (`>0.5` vs `0`) [95% CI] | Spearman `ρ` [95% CI] |
|---|---|---|---|
| `far (abs)` | **0.6107** [0.5891, 0.6307] | 0.6176 [0.5935, 0.6397] | 0.0861 [0.0611, 0.1109] |
| `far (rel)` | **0.5704** [0.5470, 0.5917] | 0.5764 [0.5502, 0.6004] | 0.0601 [0.0325, 0.0857] |
| `far (fth)` | **0.5605** [0.5382, 0.5821] | 0.5661 [0.5407, 0.5898] | 0.0521 [0.0248, 0.0788] |
| `near (<=3)` | **0.7279** [0.7115, 0.7441] | 0.7614 [0.7446, 0.7778] | 0.2752 [0.2553, 0.2942] |
| `all` | **0.7390** [0.7227, 0.7544] | 0.7709 [0.7545, 0.7869] | 0.2767 [0.2569, 0.2959] |
| `mlm` | **0.8070** [0.7925, 0.8206] | 0.8458 [0.8312, 0.8591] | 0.3676 [0.3486, 0.3863] |
| `hid cos` | **0.7845** [0.7662, 0.7999] | 0.8172 [0.7971, 0.8336] | 0.3232 [0.2981, 0.3467] |

### Rate of Substitutes & Lexical Relations Falling in Target's Far Class (`absolute c=4`)

| `m` | Acceptable sub [95% CI] | Unacceptable sub [95% CI] | WordNet Antonym [95% CI] (n) | WordNet Synonym [95% CI] (n) | Random/Other [95% CI] (n) |
|---|---|---|---|---|---|
| 2 | 0.896 [0.874, 0.914] | 0.887 [0.869, 0.904] | **0.871** [0.800, 0.934] (101) | 0.900 [0.878, 0.920] (3648) | 0.883 [0.868, 0.897] (42296) |
| 3 | 0.821 [0.793, 0.847] | 0.788 [0.764, 0.812] | **0.802** [0.711, 0.889] (101) | 0.816 [0.786, 0.845] (3648) | 0.787 [0.767, 0.805] (42296) |
| 4 | 0.750 [0.719, 0.779] | 0.704 [0.676, 0.731] | **0.703** [0.600, 0.806] (101) | 0.743 [0.710, 0.774] (3648) | 0.691 [0.670, 0.713] (42296) |
| 6 | 0.611 [0.577, 0.644] | 0.547 [0.515, 0.578] | **0.634** [0.526, 0.742] (101) | 0.584 [0.545, 0.622] (3648) | 0.526 [0.502, 0.550] (42296) |

Far-class rates under `relative (ρ=0.2)` and `farthest (f=4)` at `m=3`: `relative` acc=0.798 / unacc=0.814 / ant=0.851 / syn=0.829, `farthest` acc=0.829 / unacc=0.810 / ant=0.832 / syn=0.822.

## Artefacts
- Forge store: `/mnt/storage/simonelusetti/lion/forge/xps/8224da70/1652f814/exp2_swords_records.pt`
- Summary JSON: `experiments/meaning_swords/results.json`
- Figure: `experiments/meaning_swords/figures/fig1_swords_auc_and_antonyms.png`
