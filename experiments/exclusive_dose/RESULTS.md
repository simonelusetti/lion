# Augmentation dose at fixed training budget

Same 94,420 pooled augmented focal examples and 131,767 original Few-NERD sentences. Only the sampling mix changes. Three seeds, frozen block12 + the same MLP, raw native-dev token macro-F1 checkpoint selection. Baseline and 2.84% results are reused; 10% and 20% are newly trained on CPU.

| Augmented dose | Few-NERD | CoNLL | WNUT | WikiANN |
|---|---:|---:|---:|---:|
| 2.84pct | -0.332 ± 0.038 * | -0.660 ± 0.701 | +1.069 ± 0.609 * | -0.090 ± 0.727 |
| 10pct | -0.653 ± 0.014 * | +0.199 ± 1.103 | -0.677 ± 0.510 | +0.697 ± 0.523 |
| 20pct | -1.395 ± 0.043 * | -0.076 ± 0.537 | -0.440 ± 0.578 | +0.953 ± 0.621 |

Δspan F1 in percentage points, mean ± paired seed SE. * means absolute mean exceeds one paired seed SD; it is not a significance test.

| Arm | Steps | Total labelled-token presentations | Original presentations | Augmented presentations |
|---|---:|---:|---:|---:|
| ALL_10pct | 20,590 | 32,275,620 | 29,048,058 | 3,227,562 |
| ALL_20pct | 20,590 | 32,275,620 | 25,820,496 | 6,455,124 |

Repeated augmented presentations do not add lexical diversity. Higher dose replaces original presentations within the fixed budget. Pseudo-labels are unchanged and are not independently verified. All original labels and the original-token ordering are preserved; fewer original tokens are presented at higher dose.

Files: report/contrasts.csv includes paired differences from both baseline and the existing 2.84% arm, plus precision and recall. test/seqeval_per_seed.csv and test/paired_summary.csv contain new-arm metrics; train/budgets.csv records exact exposures for every seed; protocol.json and config.yaml identify inputs and settings.
