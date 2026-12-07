# Classification with complete four-cell XOR augmentation

Uses **only the new complete corpus** at `/home/simonelusetti/lion/results/exclusive_cells`: 23,605 source anchors, exactly four variants each. No old six-cell/both-changed or partial augmentation enters the cell arms. All students have the same full original Few-NERD training set: 131,767 sentences / 3,227,562 gold words. Three paired seeds; old full-original baseline is reused exactly, new heads are trained for the requested arms.

## Span-F1 change from original-only baseline

Percentage points, mean ± paired seed SE. Native Few-NERD and raw shared-label transfer tests.

| Training arm | Augmented labels | Few-NERD | CoNLL | WNUT | WikiANN |
|---|---:|---:|---:|---:|---:|
| Original dataset only | 0 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| All four new cells | 94,420 | -0.332 ± 0.038 | -0.660 ± 0.701 | +1.069 ± 0.609 | -0.090 ± 0.727 |
| Different word, same context; same label | 23,605 | -0.154 ± 0.076 | +0.007 ± 0.416 | -3.129 ± 0.700 | +1.139 ± 0.291 |
| Different word, same context; flipped label | 23,605 | -0.178 ± 0.062 | +0.382 ± 0.640 | -0.903 ± 0.555 | +0.154 ± 0.671 |
| Same word, different context; same label | 23,605 | -0.076 ± 0.054 | +0.268 ± 0.656 | -0.489 ± 1.190 | +0.404 ± 0.224 |
| Same word, different context; flipped label | 23,605 | -0.126 ± 0.041 | -0.580 ± 0.596 | -0.554 ± 0.736 | +0.564 ± 0.428 |
| Same new inputs, uniform-random labels | 94,420 | -0.502 ± 0.100 | -1.658 ± 0.677 | -6.898 ± 0.882 | -0.350 ± 0.827 |
| Same-type entity-mention replacement | 94,420 | -0.420 ± 0.035 | -0.471 ± 0.846 | -0.134 ± 0.581 | +0.371 ± 1.095 |

## Direct pooled controls

| Test | ALL − uniform-random labels | ALL − MENTION |
|---|---:|---:|
| fewnerd | +0.170 ± 0.095 | +0.087 ± 0.037 |
| conll2003 | +0.998 ± 0.716 | -0.189 ± 0.346 |
| wnut | +7.967 ± 1.159 | +1.203 ± 0.127 |
| wikiann | +0.260 ± 0.101 | -0.460 ± 0.376 |

## Experimental setup

Only the newly exported complete XOR groups for ALL, individual cells and random control. No both-changed variants and no partial groups. No global dedup that would break one-of-each-cell grouping. Original full train common to all arms.

ALL/RANDOM_LABEL/MENTION are size matched at 4G; individual cells use all G examples each. Their dose is a quarter of ALL. Four cell arms share exactly the same G source anchors. Mention source/label composition can differ.

One iid uniform integer from 0..8 per augmented focal, seed 20261205, fixed and reused across training seeds/epochs. Not weighted by population; chance matches allowed. Original gold labels untouched.
Actual random-label agreement with saved pseudo-labels: 11.09%; with source gold: 11.11%. Uniform random labels include O and all eight entity types; they are not forced to be wrong.

Reuse same-type different-string gold entity swaps generated from full train. No scorer filtering. Source-diverse fixed-seed subset with same 4G label count as ALL; frozen features reused.

Equal maximum optimizer steps and total labelled-token presentations, proportional original/augmentation mixing; originals have fewer presentations than baseline in augmented arms. Raw native-dev token macro-F1 selects checkpoints separately, same criterion for all.

Recipe: frozen bert-base-cased block12, mean WordPiece pooling, MLP 768→256→9 with ReLU/dropout .1; AdamW lr .001, weight decay .01, clip1; ten scheduled epochs, batch64 original sentences, seeds0/1/2. Initial heads/common dropout/original stream are paired. Augmented loss covers focal/replaced positions only. Originals keep original labels. ALL and RANDOM_LABEL share exactly the same ordered input/features, pool size and data exposure.

Checkpoint criterion: raw native-dev token macro-F1 for every head, never test F1. Raw native Few-NERD and existing CoNLL/WNUT/WikiANN shared O/PER/ORG/LOC span evaluation/BIO conversion are unchanged. Test inputs are not augmented. All comparisons are reported, with no test-based arm selection.

Four individual cells now use the same source-anchor population; their label distributions differ by construction. MENTION source coverage and labels are not forced to match. Selecting only complete groups also selects a subset of training anchors, so this is not representative random augmentation of every training word. Scorer-assigned labels are not independently verified true changes.

| Arm | Source sentences | Augmented label fraction |
|---|---:|---:|
| ALL | 23605 | 2.842% |
| word_same | 23605 | 0.726% |
| word_flip | 23605 | 0.726% |
| context_same | 23605 | 0.726% |
| context_flip | 23605 | 0.726% |
| RANDOM_LABEL | 23605 | 2.842% |
| MENTION | 94420 | 2.842% |

Absolute span-F1/precision/recall, seed SD and paired baseline differences: test/paired_summary.csv. Per-seed scores: test/seqeval_per_seed.csv. Requested deltas: report/F1_differences.csv; direct controls: report/paired_controls.csv. Exact pool snapshot and randomization: prepare/protocol.json, ALL.pt, RANDOM_LABEL.pt, indices.pt, sizes.csv. Label counts in sizes.csv. Actual optimizer/original/augmentation exposure: train/budgets.csv; selected epochs: train/dev_selection.csv. Full resolved config: config.yaml.
