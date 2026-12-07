# Individual augmentation cells versus baseline and entity swaps

Each of seven augmentation arms uses **16,824 focal/replaced-word labels**, added to the same full Few-NERD original train (131,767 sentences, 3,227,562 gold words). Three paired seeds, fixed total labelled-token/optimizer budgets, native-dev token macro-F1 checkpoint selection, raw tests. No generation or encoder passes; the earlier full-original baseline is reused.

## Span-F1 change from baseline

Percentage points, mean ± paired seed SE. These are six **separate** cell-specific classifiers and a separate MENTION classifier, not a decomposition of the earlier pooled student.

| Augmentation arm | Few-NERD native | CoNLL shared | WNUT shared | WikiANN shared |
|---|---:|---:|---:|---:|
| Word changed, context original; same label | -0.007 ± 0.044 | -0.273 ± 0.429 | -0.837 ± 0.585 | -0.371 ± 0.764 |
| Word changed, context original; flipped label | -0.134 ± 0.069 | +0.327 ± 0.233 | +1.017 ± 0.883 | +0.235 ± 0.532 |
| Word original, context changed; same label | -0.046 ± 0.019 | -0.514 ± 0.270 | +0.213 ± 0.538 | -0.336 ± 0.721 |
| Word original, context changed; flipped label | -0.033 ± 0.029 | -1.153 ± 0.211 | -0.154 ± 0.716 | -0.721 ± 0.639 |
| Word changed, context changed; same label | -0.124 ± 0.067 | -0.502 ± 0.251 | +0.997 ± 0.343 | -0.811 ± 0.880 |
| Word changed, context changed; flipped label | -0.107 ± 0.026 | +0.118 ± 0.476 | +0.157 ± 0.995 | +0.272 ± 0.813 |
| Same-type entity-mention replacement | -0.091 ± 0.061 | -0.094 ± 0.193 | -0.571 ± 0.089 | +0.072 ± 0.609 |

## Exact comparison

Matched size is the smallest available cell (16,824), so augmentation represents **0.519%** of labelled pool/exposure. Every arm shares the same maximum optimizer steps and total labelled-token presentations. Augmented arms mix original and focal-label examples in proportion to their pool sizes; baseline uses originals only. Selected epochs may differ because checkpoint selection is identical, not forced to the same epoch.

The source is the **earlier six-cell partial corpus**, including both-changed cases. The ongoing complete-only XOR CPU corpus is separate. Same/flip means the opposite-half scorer's confident top class (≥0.5) compared with source gold. MENTION inherits same-type entity labels. Neither label source is verified gold in generated sentences.

Same N per arm; seeded source-first random passes within each cell/pool. No class/teacher-confidence/test-based reweighting. Different cells retain different source and label distributions.

| Arm | Available labels | Selected labels | Source sentences | O labels |
|---|---:|---:|---:|---:|
| word_same | 67800 | 16824 | 16824 | 13451 |
| word_flip | 20515 | 16824 | 16824 | 6506 |
| context_same | 84716 | 16824 | 16824 | 13652 |
| context_flip | 16824 | 16824 | 16824 | 5199 |
| both_same | 84376 | 16824 | 16824 | 13607 |
| both_flip | 56189 | 16824 | 16824 | 4650 |
| MENTION | 330420 | 16824 | 16824 | 0 |

Equal counts do not match source anchors, label composition or label accuracy. This measures usefulness at equal **small dose**; it does not establish a causal contribution to the previous 330,420-example pooled result. Cell rankings are descriptive, not a test-selected configuration for another evaluation.

Recipe: frozen bert-base-cased block12 mean-WordPiece input, MLP 768→256→9, dropout .1, AdamW lr .001 / weight decay .01, 10 scheduled epochs, batch64 sentences, clip1. Seeds 0/1/2, same initial readout weights/common dropout/original ordering. Baseline from crossfit_comparison; original labels preserved; augmented losses only at labelled focal/replaced positions.

Evaluation: existing span-F1/BIO/shared PER/ORG/LOC/O mapping on raw Few-NERD native and CoNLL/WNUT/WikiANN transfer tests. No augmented test inputs, no test-based checkpoint/arm selection.

Files: report/F1_differences.csv (requested deltas); test/paired_summary.csv (absolute F1/P/R, seed SD and paired SE); test/seqeval_per_seed.csv; report/cells_vs_mention.csv; prepare/sizes.csv (source/label composition), prepare/indices.pt (exact selected pool indices); train/budgets.csv and dev_selection.csv; config.yaml.
