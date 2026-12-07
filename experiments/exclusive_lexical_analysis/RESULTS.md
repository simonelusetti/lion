# Lexical exposure in the complete-cell classification comparison

Reuses the Tuesday 1 December morning classification snapshot (15,923 complete anchors), not the growing generation corpus. All three seeds and four raw tests; no new generation, training or model forwards.

| Arm | Augmented labels | New labelled focal types | New context-only types |
|---|---:|---:|---:|
| ALL | 63,692 | 66 | 363 |
| word_same | 15,923 | 31 | 0 |
| word_flip | 15,923 | 42 | 0 |
| context_same | 15,923 | 0 | 232 |
| context_flip | 15,923 | 0 | 249 |
| RANDOM_LABEL | 63,692 | 66 | 363 |
| MENTION | 63,692 | 0 | 0 |

New means absent from all full-original training sentences, not merely absent from the source sentence. Context-only words have no direct augmented loss. Individual cells have a quarter of the ALL/MENTION/random-label dose.

| Test | Arm | Previously unseen test words | Tokens | Δaccuracy, pp | Δnon-O token F1, pp |
|---|---|---|---:|---:|---:|
| fewnerd | ALL | unseen_absent_from_augmentation | 27,090 | +0.225 ± 0.080 | +0.237 ± 0.107 |
| fewnerd | ALL | unseen_context_only | 49 * | -1.361 ± 3.600 | -4.776 ± 9.176 |
| fewnerd | ALL | unseen_labelled_focal | 10 * | +3.333 ± 3.333 | +0.794 ± 5.513 |
| fewnerd | word_same | unseen_absent_from_augmentation | 27,145 | +0.223 ± 0.098 | +0.282 ± 0.163 |
| fewnerd | word_same | unseen_context_only | 0 * | — | — |
| fewnerd | word_same | unseen_labelled_focal | 4 * | +8.333 ± 8.333 | +6.667 ± 6.667 |
| fewnerd | word_flip | unseen_absent_from_augmentation | 27,140 | +0.156 ± 0.090 | +0.103 ± 0.018 |
| fewnerd | word_flip | unseen_context_only | 0 * | — | — |
| fewnerd | word_flip | unseen_labelled_focal | 9 * | +0.000 ± 6.415 | -1.587 ± 17.888 |
| fewnerd | context_same | unseen_absent_from_augmentation | 27,119 | +0.080 ± 0.070 | +0.104 ± 0.140 |
| fewnerd | context_same | unseen_context_only | 30 * | +1.111 ± 2.940 | -1.590 ± 5.353 |
| fewnerd | context_same | unseen_labelled_focal | 0 * | — | — |
| fewnerd | context_flip | unseen_absent_from_augmentation | 27,110 | +0.171 ± 0.084 | +0.184 ± 0.108 |
| fewnerd | context_flip | unseen_context_only | 39 * | +0.855 ± 0.855 | +0.609 ± 1.749 |
| fewnerd | context_flip | unseen_labelled_focal | 0 * | — | — |
| fewnerd | RANDOM_LABEL | unseen_absent_from_augmentation | 27,090 | +0.122 ± 0.084 | +0.027 ± 0.095 |
| fewnerd | RANDOM_LABEL | unseen_context_only | 49 * | -0.680 ± 1.800 | -5.685 ± 2.224 |
| fewnerd | RANDOM_LABEL | unseen_labelled_focal | 10 * | +0.000 ± 0.000 | +0.000 ± 4.811 |
| fewnerd | MENTION | unseen_absent_from_augmentation | 27,149 | +0.222 ± 0.095 | +0.304 ± 0.089 |
| fewnerd | MENTION | unseen_context_only | 0 * | — | — |
| fewnerd | MENTION | unseen_labelled_focal | 0 * | — | — |
| conll2003 | ALL | unseen_absent_from_augmentation | 4,557 | +0.344 ± 0.102 | +0.609 ± 0.400 |
| conll2003 | ALL | unseen_context_only | 5 * | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | ALL | unseen_labelled_focal | 430 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | word_same | unseen_absent_from_augmentation | 4,562 | +0.044 ± 0.241 | +0.115 ± 0.583 |
| conll2003 | word_same | unseen_context_only | 0 * | — | — |
| conll2003 | word_same | unseen_labelled_focal | 430 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | word_flip | unseen_absent_from_augmentation | 4,571 | +0.314 ± 0.256 | +0.735 ± 0.482 |
| conll2003 | word_flip | unseen_context_only | 0 * | — | — |
| conll2003 | word_flip | unseen_labelled_focal | 421 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | context_same | unseen_absent_from_augmentation | 4,559 | -0.080 ± 0.297 | -0.041 ± 0.636 |
| conll2003 | context_same | unseen_context_only | 433 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | context_same | unseen_labelled_focal | 0 * | — | — |
| conll2003 | context_flip | unseen_absent_from_augmentation | 4,558 | -0.271 ± 0.041 | -0.148 ± 0.351 |
| conll2003 | context_flip | unseen_context_only | 434 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | context_flip | unseen_labelled_focal | 0 * | — | — |
| conll2003 | RANDOM_LABEL | unseen_absent_from_augmentation | 4,557 | -0.527 ± 0.221 | -0.196 ± 0.190 |
| conll2003 | RANDOM_LABEL | unseen_context_only | 5 * | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | RANDOM_LABEL | unseen_labelled_focal | 430 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| conll2003 | MENTION | unseen_absent_from_augmentation | 4,992 | +0.514 ± 0.074 | +0.775 ± 0.373 |
| conll2003 | MENTION | unseen_context_only | 0 * | — | — |
| conll2003 | MENTION | unseen_labelled_focal | 0 * | — | — |
| wnut | ALL | unseen_absent_from_augmentation | 2,208 | -0.423 ± 0.189 | +0.826 ± 0.720 |
| wnut | ALL | unseen_context_only | 48 * | +0.694 ± 0.694 | +0.000 ± 0.000 |
| wnut | ALL | unseen_labelled_focal | 282 | +0.236 ± 0.236 | +0.000 ± 0.000 |
| wnut | word_same | unseen_absent_from_augmentation | 2,354 | -0.481 ± 0.566 | -0.946 ± 1.132 |
| wnut | word_same | unseen_context_only | 0 * | — | — |
| wnut | word_same | unseen_labelled_focal | 184 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| wnut | word_flip | unseen_absent_from_augmentation | 2,258 | -0.207 ± 0.192 | -0.469 ± 1.601 |
| wnut | word_flip | unseen_context_only | 0 * | — | — |
| wnut | word_flip | unseen_labelled_focal | 280 | -0.119 ± 0.119 | +0.000 ± 0.000 |
| wnut | context_same | unseen_absent_from_augmentation | 2,230 | +0.209 ± 0.054 | +0.346 ± 1.151 |
| wnut | context_same | unseen_context_only | 308 | +0.216 ± 0.216 | +0.000 ± 0.000 |
| wnut | context_same | unseen_labelled_focal | 0 * | — | — |
| wnut | context_flip | unseen_absent_from_augmentation | 2,221 | -0.285 ± 0.065 | -2.891 ± 1.416 |
| wnut | context_flip | unseen_context_only | 317 | +0.315 ± 0.315 | +0.000 ± 0.000 |
| wnut | context_flip | unseen_labelled_focal | 0 * | — | — |
| wnut | RANDOM_LABEL | unseen_absent_from_augmentation | 2,208 | -0.468 ± 0.124 | -7.788 ± 1.128 |
| wnut | RANDOM_LABEL | unseen_context_only | 48 * | +0.694 ± 0.694 | +0.000 ± 0.000 |
| wnut | RANDOM_LABEL | unseen_labelled_focal | 282 | -2.364 ± 0.515 | +0.000 ± 0.000 |
| wnut | MENTION | unseen_absent_from_augmentation | 2,538 | -0.223 ± 0.151 | +0.870 ± 0.651 |
| wnut | MENTION | unseen_context_only | 0 * | — | — |
| wnut | MENTION | unseen_labelled_focal | 0 * | — | — |
| wikiann | ALL | unseen_absent_from_augmentation | 7,990 | +0.455 ± 1.161 | +0.576 ± 1.313 |
| wikiann | ALL | unseen_context_only | 20 * | +8.333 ± 1.667 | +23.776 ± 4.496 |
| wikiann | ALL | unseen_labelled_focal | 26 * | +0.000 ± 0.000 | +0.000 ± 0.000 |
| wikiann | word_same | unseen_absent_from_augmentation | 8,010 | +0.025 ± 0.423 | -0.006 ± 0.459 |
| wikiann | word_same | unseen_context_only | 0 * | — | — |
| wikiann | word_same | unseen_labelled_focal | 26 * | +0.000 ± 0.000 | +0.000 ± 0.000 |
| wikiann | word_flip | unseen_absent_from_augmentation | 8,010 | -0.183 ± 0.753 | -0.187 ± 0.898 |
| wikiann | word_flip | unseen_context_only | 0 * | — | — |
| wikiann | word_flip | unseen_labelled_focal | 26 * | +0.000 ± 0.000 | +0.000 ± 0.000 |
| wikiann | context_same | unseen_absent_from_augmentation | 8,020 | -0.603 ± 0.766 | -0.607 ± 0.777 |
| wikiann | context_same | unseen_context_only | 16 * | +0.000 ± 0.000 | +0.000 ± 0.000 |
| wikiann | context_same | unseen_labelled_focal | 0 * | — | — |
| wikiann | context_flip | unseen_absent_from_augmentation | 8,018 | -0.561 ± 0.899 | -0.594 ± 0.969 |
| wikiann | context_flip | unseen_context_only | 18 * | +0.000 ± 3.208 | -3.333 ± 6.939 |
| wikiann | context_flip | unseen_labelled_focal | 0 * | — | — |
| wikiann | RANDOM_LABEL | unseen_absent_from_augmentation | 7,990 | -1.335 ± 1.270 | -1.499 ± 1.472 |
| wikiann | RANDOM_LABEL | unseen_context_only | 20 * | -1.667 ± 6.009 | -5.128 ± 16.317 |
| wikiann | RANDOM_LABEL | unseen_labelled_focal | 26 * | +0.000 ± 0.000 | +0.000 ± 0.000 |
| wikiann | MENTION | unseen_absent_from_augmentation | 8,036 | +0.444 ± 1.204 | +0.470 ± 1.457 |
| wikiann | MENTION | unseen_context_only | 0 * | — | — |
| wikiann | MENTION | unseen_labelled_focal | 0 * | — | — |

Mean ± paired seed SE; * fewer than 50 tokens. Empty slices are unmeasurable. These are associations; new vocabulary exposure alone does not establish why a classifier changed. Token F1 differs from span F1.

summary.csv also gives unseen/rare (1–7 original occurrences)/frequent-unambiguous/frequent-ambiguous slices. per_seed.csv retains counts, token metrics and exact net additional correct predictions. test_lexical_overlap.csv gives entity-token and type coverage. word_examples.csv lists the largest descriptive word-level gains/losses (at least five test occurrences). pool_focal_words.csv records labelled focal forms; pool_stats.csv includes new-context counts and unknown-token caveats.

Runtime: 28.7 seconds. Reused test logits and token metadata; reconstructed pool vocabulary from saved IDs. 12 training WordPiece sequences map to multiple raw spellings; exact surfaces at these positions are not recoverable uniquely (method.json). No missing prediction cache was replaced by a model forward pass.
