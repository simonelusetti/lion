# Word identity, ambiguity and augmentation gains

Computed CPU analysis from cached observations in 35.9 seconds (excluding this report formatting). No generation, training, model forward pass, new annotation or GPU. Both runs use the same 2400 originals; each arm is paired only with its own run baseline (five seeds matched, three seeds size_grid). No arm, checkpoint or original evaluation metric is changed.

**Status labels:** all new tables below are **computed** from **reused** cached features/logits/pools and raw/token metadata. Original span evaluations are **reused unchanged** in reused_span_results_*.csv. Token accuracy/non-O micro-F1 below are the requested category diagnostics, not span F1. SE is across student seeds, not an uncertainty interval over test sentences.

## A. Word-type statistics (computed)

Case-sensitive surface forms; native nine-label counts for Few-NERD and existing shared four-label counts for transfer. O counts. The robust definition counts a label only if it represents at least 10% of that word’s training occurrences.

| Dataset / label space | Unseen tokens | Unambiguous tokens, raw | Ambiguous tokens, raw | Ambiguous tokens, 10% rule |
|---|---:|---:|---:|---:|
| training / native | 0.00% | 48.85% | 51.15% | 10.75% |
| training / shared | 0.00% | 59.68% | 40.32% | 8.41% |
| fewnerd / native | 17.01% | 34.42% | 48.57% | 8.62% |
| conll2003 / shared | 26.52% | 43.08% | 30.40% | 5.72% |
| wnut / shared | 28.45% | 47.36% | 24.19% | 3.35% |
| wikiann / shared | 25.26% | 28.86% | 45.89% | 11.34% |

In native training, 9.46% of types are raw-ambiguous but account for 51.15% of tokens. Thus most types have one observed label, but frequent ambiguous types carry substantial token mass. The 10% rule reduces ambiguous token mass to 10.75%. Training gold-entity token ambiguity is 48.19% raw and 36.82% robust. All type/token counts, shares and gold-entity restrictions for training and every test set are in word_statistics.csv.

## A. Feature variance and within-word labels (computed from reused block12)

| Sample | Word-ID permutation | Tokens / types | Between trace | Within trace | Total trace | ICC |
|---|---|---:|---:|---:|---:|---:|
| all | False | 27353 / 4873 | 65.751 | 50.364 | 116.115 | 0.5663 |
| all | True | 27353 / 4873 | 20.698 | 95.417 | 116.115 | 0.1783 |
| gold_entity_tokens | False | 7077 / 2025 | 71.572 | 38.551 | 110.123 | 0.6499 |
| gold_entity_tokens | True | 7077 / 2025 | 31.706 | 78.418 | 110.123 | 0.2879 |

Sampling: words with >=2 original occurrences; at most 50 occurrences per word, uniformly without replacement, seed0. Entity row filters gold-entity tokens from this same sample. Components use the common n−1 covariance denominator and satisfy total=between+within to numerical precision. ICC means between/total here, not a fitted random-effects parameter. The nonzero shuffled control reflects finite-sample group means and must not be interpreted as zero expected explained variance.

| Ambiguity definition | Tokens / types | Within variance explained by label | LOO centroid accuracy | LOO majority accuracy | Centroid advantage | Gold label lacks LOO support |
|---|---:|---:|---:|---:|---:|---:|
| raw | 9614 / 1375 | 26.60% | 63.02% | 61.03% | +2.00 pp | 2154 |
| labels_at_least_10pct | 6430 / 1262 | 39.93% | 48.93% | 45.09% | +3.84 pp | 2016 |

The label decomposition is descriptive on the capped sample; it is not held-out variance explained. LOO removes the observation from its own-label centroid and excludes missing candidate labels. Singleton gold-label cases cannot be classified correctly with that label centroid; supported-only accuracy is also saved. This indicates some within-word label signal, while the incremental centroid advantage over a word-majority control is modest.

## B. MENTION and identity-related gains (computed)

Cells are exact Shapley contributions to the total non-O token-micro-F1 change, in percentage points. Contributions sum to the total; they are not category-specific F1 scores.

| Target | Total Δtoken-F1 | Unseen contribution | Seen-unambiguous contribution | Seen-ambiguous contribution | Unseen share of total |
|---|---:|---:|---:|---:|---:|
| fewnerd | -0.045 | +0.010 ± 0.040 | -0.024 ± 0.022 | -0.031 ± 0.031 | -22.1% |
| conll2003 | +0.533 | +0.405 ± 0.337 | -0.001 ± 0.078 | +0.130 ± 0.070 | 75.9% |
| wnut | +1.121 | +0.636 ± 0.369 | +0.276 ± 0.206 | +0.210 ± 0.199 | 56.7% |
| wikiann | +0.904 | +0.343 ± 0.216 | +0.215 ± 0.105 | +0.347 ± 0.216 | 37.9% |

MENTION: unseen is the largest positive contributor on CoNLL (about 76%) and WNUT (57%); WikiANN is split almost equally between unseen and raw-ambiguous words (about 38% each). With robust ambiguity, unseen is the largest WikiANN category but still only 38% of the total. Native Few-NERD has no positive total token-F1 gain. Training mention donors introduce no new focal word types relative to these originals, so unseen-test gains cannot be attributed to direct exposure to those unseen focal identities.

Rare-word extension (rare=1–5 training occurrences; computed Δcategory token-F1, pp):

| Target | Unseen | Seen rare | Seen frequent |
|---|---:|---:|---:|
| fewnerd | +0.023 ± 0.092 | -0.025 ± 0.113 | -0.157 ± 0.075 |
| conll2003 | +0.732 ± 0.604 | +0.479 ± 0.448 | -0.025 ± 0.273 |
| wnut | +1.307 ± 0.690 | +1.369 ± 0.877 | +0.381 ± 0.934 |
| wikiann | +0.760 ± 0.477 | +0.935 ± 0.548 | +1.076 ± 0.636 |

## B. All arms: total token-F1 change and largest contributor (computed)

Each cell is total Δtoken-F1 in pp, followed by the category with largest absolute Shapley contribution. A negative total can therefore name a category driving a loss. Full per-category token accuracy/F1 and paired mean/SD/SE are in summary.csv and per_seed.csv, for both raw and robust definitions. Shares may be negative or exceed 100% when category effects oppose; near-zero totals are flagged, not suppressed.

| Run / arm | Few-NERD native | CoNLL | WNUT | WikiANN |
|---|---:|---:|---:|---:|
| matched / uniform_FLIP | +0.018 (unseen) | -0.180 (ambig) | +0.145 (unseen) | -0.139 (ambig) |
| matched / uniform_AGREED | -0.151 (ambig) | -0.520 (unambig) | -1.019 (ambig) | -0.618 (ambig) |
| matched / uniform_ALL | -0.114 (ambig) | -0.192 (unambig) | +0.028 (unseen) | -0.252 (unseen) |
| matched / sentence70_FLIP | -0.097 (ambig) | -0.002 (unseen) | -0.237 (ambig) | -0.476 (ambig) |
| matched / sentence70_AGREED | -0.181 (ambig) | -0.495 (ambig) | -0.572 (ambig) | -0.623 (ambig) |
| matched / sentence70_ALL | -0.119 (ambig) | +0.020 (unseen) | +0.775 (unseen) | +0.242 (ambig) |
| matched / local70_FLIP | +0.114 (ambig) | +0.045 (unseen) | +1.076 (unseen) | -0.190 (unseen) |
| matched / local70_AGREED | +0.004 (unambig) | +0.149 (unseen) | +1.131 (unseen) | -0.078 (ambig) |
| matched / local70_ALL | -0.029 (ambig) | +0.376 (unseen) | +0.758 (unseen) | +0.493 (ambig) |
| matched / MENTION | -0.045 (ambig) | +0.533 (unseen) | +1.121 (unseen) | +0.904 (ambig) |
| matched / uniform_FLIP_full | +0.357 (unseen) | +0.903 (unseen) | +2.994 (unseen) | +0.300 (unseen) |
| matched / sentence70_FLIP_full | +0.326 (unseen) | +0.369 (unseen) | +2.444 (unseen) | +0.089 (unseen) |
| matched / local70_FLIP_full | +0.254 (ambig) | +0.546 (unseen) | +1.673 (unseen) | -0.003 (unseen) |
| size_grid / uniform | +0.362 (unseen) | +0.519 (unseen) | +3.863 (unseen) | +0.036 (unseen) |
| size_grid / lambda0.001 | +0.771 (unseen) | +0.927 (unseen) | +4.675 (unseen) | +0.493 (unseen) |
| size_grid / lambda0.01 | +0.614 (unseen) | +0.264 (unseen) | +4.231 (unseen) | +0.416 (unseen) |
| size_grid / lambda0.1 | +0.232 (unseen) | -0.451 (ambig) | +4.184 (unseen) | -0.733 (ambig) |
| size_grid / greedy | +0.726 (unseen) | +0.281 (unseen) | +4.306 (unseen) | -0.227 (ambig) |
| size_grid / nearby20 | -0.003 (unseen) | -0.102 (unseen) | +1.061 (unseen) | +0.075 (unseen) |
| size_grid / nearby50 | -0.014 (unseen) | +0.485 (unseen) | +1.732 (unseen) | -0.064 (ambig) |
| size_grid / nearby70 | +0.164 (ambig) | +0.655 (unseen) | +2.233 (unseen) | +0.578 (unseen) |
| size_grid / sentence20 | +0.012 (unseen) | -0.218 (unseen) | +1.440 (unseen) | +0.166 (unseen) |
| size_grid / sentence50 | -0.090 (unambig) | +0.753 (unseen) | +1.801 (unseen) | +0.708 (unseen) |
| size_grid / sentence70 | +0.182 (unseen) | +0.297 (unseen) | +3.417 (unseen) | +0.203 (unseen) |

Across the 20 FLIP/AGREED/steered configurations (all historical arms were flip-filtered), unseen is the largest positive contributor in all positive-gain CoNLL cells (13/13), WNUT cells (17/17) and WikiANN cells (10/10). For Few-NERD it is 11/14 raw, versus ambiguous 3/14; robust is 10/14 versus 4/14. These are counts across related configurations, not independent trials or significance tests.

## C. Targeted versus untargeted ambiguous words (computed)

All pool entries were encountered before the selected checkpoints in both runs; exposure was exactly reconstructed. Coverage is case-sensitive focal-word coverage, not sentence/context similarity. Departure means at least one encountered assigned label differs from the word’s training-majority label in the evaluation label space.

Examples on WNUT, raw ambiguity; cells are Δtoken accuracy mean ± seed SE in pp.

| Run / arm | Uncovered ambiguous | Covered ambiguous | Covered, no majority departure | Covered, majority departure |
|---|---:|---:|---:|---:|
| matched / uniform_FLIP_full | -0.833 ± 0.260 | +0.087 ± 0.019 | -0.128 ± 0.040 | +0.212 ± 0.037 |
| matched / local70_FLIP_full | +0.242 ± 0.323 | +0.045 ± 0.028 | -0.008 ± 0.023 | +0.094 ± 0.041 |
| size_grid / lambda0.001 | -0.340 ± 0.900 | +0.102 ± 0.026 | +0.000 ± 0.037 | +0.142 ± 0.051 |
| size_grid / lambda0.01 | +0.000 ± 0.377 | +0.061 ± 0.037 | +0.077 ± 0.069 | +0.053 ± 0.040 |
| size_grid / greedy | -0.327 ± 0.327 | +0.036 ± 0.037 | +0.000 ± 0.055 | +0.044 ± 0.044 |

Coverage contrasts are observational and confounded by word frequency and composition. In large pools most ambiguous test tokens are covered: e.g. uniform full-FLIP covers 5515/5659 ambiguous WNUT tokens, leaving only 144 uncovered. Counts are saved for every slice, and small uncovered groups should not be interpreted as controlled counterfactuals. Both definitions and every arm/target appear in the C rows of summary.csv.

## Requested hypothesis verdicts

- **MENTION gains concentrated in unseen: partial support.** Unseen dominates CoNLL and WNUT transfer gains; WikiANN is mixed and Few-NERD does not improve. Rare-seen gains occur too, but frequent-seen gains are not uniformly absent.
- **FLIP/steered gains concentrated in seen-ambiguous: not supported as the main explanation.** Most positive total token-F1 gains are driven by unseen words, including transfer. There is a narrower contextual signal: on native Few-NERD, ambiguous-token accuracy gains exceed unambiguous gains for 18/20 configurations raw (17/20 robust), and some covered-departure slices improve. This does not make ambiguous words the main source of the aggregate gains.
- **Neither gains much on seen-unambiguous: not uniformly true.** For example, WNUT seen-unambiguous token-F1 improves by about 1.32 pp with MENTION and 5.64 pp with historical lambda0.001; accuracy shifts are much smaller because O dominates this slice. The 10% definition expands this category further. No arbitrary threshold for “much” is used as a formal test.
- **ICC high: substantial, but not near one.** Between-word trace explains 56.6% overall and 65.0% on entity tokens, above shuffled controls of 17.8% and 28.8%. The remaining 43.4%/35.0% is within-word variance. This does not establish that predictions ignore context or that all between-word variance is lexical identity causally.

## Deviations and missing caches

- Missing feature/logit caches: **none**. No encoder or classifier forward pass was needed; layers6/9 were not computed, as instructed.
- Native test surface metadata was reconstructed by tokenizer alignment against cached raw tokens, with exact gold-order checks. Transfer word forms were reused from existing token caches. This is metadata recovery, not feature re-encoding.
- Shared token predictions follow existing evaluate(): sum native class probabilities into shared labels, then argmax. They need not match native-argmax-then-map span decisions; original span metrics were reused unchanged and are not decomposed here.
- Nonlinear F1 attribution uses exact three-category Shapley replacement of baseline confusion-count contributions. This is an explicit analysis convention, not a modification of F1 or a causal attribution.
- Rare (1–5) versus frequent (>=6) is an additional prespecified diagnostic of the stated identity hypothesis; all requested raw/10% categories remain separate.
- Computed descriptive components and nearest-centroid LOO do not involve fitting any new student. Seed SEs do not capture corpus-sampling uncertainty or the uncertainty in the training ambiguity definition.

Files: word_statistics.csv; variance.csv; within_word_labels.csv; per_seed.csv; summary.csv; coverage_exposure.csv; reused_span_results_matched.csv; reused_span_results_size_grid.csv; method.json; config.yaml. All sources and numerical conventions are recorded in method.json.
