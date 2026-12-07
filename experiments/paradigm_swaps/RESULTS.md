# Paradigm swaps

Four prespecified contrasts; all differences are left minus right, percentage points, mean ± paired seed SE (five seeds). Test sets and checkpoints are fixed. Values below computed from new heads and reused unchanged baseline/MENTION logits.

| Contrast | Few-NERD | CoNLL | WNUT | WikiANN |
|---|---:|---:|---:|---:|
| B vs A (PARADIGM_SPAN − MENTION) | -0.640 ± 0.060 | -0.832 ± 0.146 | -0.147 ± 0.431 | -0.364 ± 0.285 |
| C vs B (PARADIGM_SPAN_STRICT − PARADIGM_SPAN) | +0.549 ± 0.068 | +0.877 ± 0.254 | +0.967 ± 0.299 | +0.320 ± 0.216 |
| D vs E (PARADIGM_TOKEN − LWTR_TOKEN) | +0.001 ± 0.083 | -0.509 ± 0.170 | -0.181 ± 0.495 | -0.119 ± 0.262 |
| D vs A (PARADIGM_TOKEN − MENTION) | -0.133 ± 0.045 | -1.365 ± 0.358 | +0.165 ± 0.203 | -0.542 ± 0.082 |

Every negative cell quantifies where the first arm underperforms its comparator. These are conditional model-performance comparisons, not validation of the assumed gold-label preservation.

| Pool | Augmented labels | New word types | Label-risk proxy | MLM mean piece PLL change |
|---|---:|---:|---:|---:|
| PARADIGM_SPAN | 1932 | 376 | 55.23% | -0.226 |
| PARADIGM_SPAN_STRICT | 1932 | 739 | 0.00% | -0.146 |
| PARADIGM_TOKEN | 1932 | 318 | 19.88% | -0.012 |
| LWTR_TOKEN | 1932 | 0 | 8.18% | -0.544 |
| MENTION | 1932 | 0 | 22.83% | -0.333 |

All pool statistics above are computed on the exact selected 1932 labels. The risk proxy counts seen focal words whose training-majority native label differs from the assigned label; unseen words are counted separately. Positive PLL change means higher MLM pseudo-log-likelihood. Neither proxy is used to select checkpoints or filter pools (apart from the explicitly specified STRICT lexicon rule).

## Where each contrast lands

| Contrast | Dataset | Largest positive token-F1 difference, raw types | Most negative token-F1 difference, raw types |
|---|---|---|---|
| B vs A | fewnerd | unseen: -0.243 ± 0.064 | frequent_unambiguous: -2.653 ± 0.527 |
| B vs A | conll2003 | rare_1_7: -0.356 ± 0.095 | frequent_unambiguous: -16.575 ± 1.633 |
| B vs A | wnut | rare_1_7: +0.604 ± 0.683 | frequent_unambiguous: -0.345 ± 0.223 |
| B vs A | wikiann | frequent_unambiguous: +0.554 ± 0.155 | frequent_ambiguous: -0.436 ± 0.223 |
| C vs B | fewnerd | frequent_unambiguous: +2.565 ± 0.477 | unseen: +0.168 ± 0.095 |
| C vs B | conll2003 | frequent_unambiguous: +13.414 ± 1.232 | unseen: +0.630 ± 0.323 |
| C vs B | wnut | unseen: +1.084 ± 0.275 | frequent_unambiguous: +0.283 ± 0.233 |
| C vs B | wikiann | frequent_ambiguous: +0.271 ± 0.597 | frequent_unambiguous: -0.483 ± 0.239 |
| D vs E | fewnerd | unseen: +0.041 ± 0.076 | frequent_unambiguous: -0.194 ± 0.190 |
| D vs E | conll2003 | frequent_ambiguous: -0.078 ± 0.200 | frequent_unambiguous: -2.975 ± 1.845 |
| D vs E | wnut | frequent_ambiguous: +0.955 ± 0.932 | rare_1_7: -1.839 ± 0.313 |
| D vs E | wikiann | frequent_unambiguous: -0.041 ± 0.181 | frequent_ambiguous: -0.133 ± 0.412 |
| D vs A | fewnerd | frequent_unambiguous: +0.038 ± 0.214 | rare_1_7: -0.102 ± 0.021 |
| D vs A | conll2003 | frequent_ambiguous: -0.756 ± 0.236 | frequent_unambiguous: -2.644 ± 1.227 |
| D vs A | wnut | frequent_ambiguous: +0.622 ± 0.736 | rare_1_7: -1.676 ± 0.617 |
| D vs A | wikiann | frequent_unambiguous: -0.248 ± 0.262 | frequent_ambiguous: -1.063 ± 0.291 |

B vs A: new-type counts 376 vs 0; risk 55.23% vs 22.83%. These pool descriptors accompany the above gains; four fixed contrasts cannot establish that novelty or risk caused them.
C vs B: new-type counts 739 vs 376; risk 0.00% vs 55.23%. These pool descriptors accompany the above gains; four fixed contrasts cannot establish that novelty or risk caused them.
D vs E: new-type counts 318 vs 0; risk 19.88% vs 8.18%. These pool descriptors accompany the above gains; four fixed contrasts cannot establish that novelty or risk caused them.
D vs A: new-type counts 318 vs 0; risk 19.88% vs 22.83%. These pool descriptors accompany the above gains; four fixed contrasts cannot establish that novelty or risk caused them.

## Reuse and deviations

- Same 2400 originals and all original labels; four new heads only. Baseline and MENTION test logits/results reused unchanged. Same five seeds, initial MLP weights, shared dropout convention, original stream, optimizer steps, total labelled-token budgets and raw native-dev token macro-F1 checkpoint selection. Existing Steps and schedule code are used directly. Exact per-seed counts in train/budgets.csv; historical baseline/MENTION rows in reused_budgets.csv.
- Span anchors recovered from the historical MENTION pool, including repeated anchor draws. Historical MENTION used source-correctness eligibility; this is inherited only by the required same-mention B/C anchors. No scorer is loaded or called, and D/E have no source filter. B/C initially traverse identical recovered anchors; rejected proposals advance, and additional anchors are drawn from that list until the size is reached. Thus rejection can change the final accepted anchor composition.
- The old MLM routine was parallel, not sequential. Added minimal exact left-to-right conditional fill, one non-continuation/special-free whole WordPiece per word slot; future slots masked, prior sampled slots visible. Temperature 1, full restricted vocabulary, no top-k/p. This limits MLM fillers to single-piece words; entries must round-trip as one WordPiece (so unused/normalization-inconsistent vocabulary strings cannot alter the sampled input on re-encoding). Punctuation is retained. This is slightly stricter than the prior counting analysis’s non-continuation/non-special vocabulary. LWTR donors can have multiple pieces and come from same-label token occurrences.
- Native training uses existing coarse IO labels, merging consecutive same-type words; BIO is re-derived by the established evaluation code. Augmentation labels cover replaced positions only; overshoot is sampled down to exactly 1932 focal labels. Some nonselected replaced positions can remain context, as in MENTION. No new mention list is learned, but span arms necessarily use gold source-mention boundaries.
- Pools are generated once with a fixed seed and reused across all training seeds. Identity draws are rejected as specified for paradigm arms; LWTR also rejects identity for a matched actual-swap comparison. PARADIGM_TOKEN proposes occurrence-uniform anchors; identity rejections draw fresh anchors until 1932 accepted swaps. LWTR uses that exact accepted anchor set and redraws identity donors there. Thus the shared final anchor set is conditioned on MLM swap acceptance, rather than being uniform after rejection. An initial implementation retried identity MLM fills at the same anchor and stalled; it was interrupted and generation rerun with this fresh-anchor rule.
- PLL is full-vocabulary leave-one-WordPiece-out log-probability, mean over ordinary pieces then over labelled pool items; identical input sequences are evaluated once. Source/augmented PLLs are paired. It is a naturalness proxy, not an acceptance filter.
- Test encoding is entirely reused. Token transfer predictions sum native softmax probabilities into shared classes before argmax; span metrics use existing native-argmax/BIO/shared mapping. Raw and ≥10% ambiguity slices use the corresponding native/shared training word counts. Slices below 50 tokens are flagged. Pair accuracy reuses the held-out distinct-sentence, different-label cohort and existing exact word-macro code.
- Every performance/contrast/PLL/pool statistic is computed; baseline and MENTION predictions, original/test/validation features, training conventions and natural-pair cohort are reused. No external notes modified. No missing required input.

Files: stats/pool_statistics.csv; stats/label_distribution.csv; stats/examples.csv (30 seeded labelled examples per arm); test/paired_summary.csv; slices/per_seed.csv and summary.csv; pairs/per_seed.csv and summary.csv; report/contrasts_per_seed.csv and contrasts_summary.csv; train/budgets.csv; config.yaml.

Actual total wall-clock time (computed): 192.71 minutes. Stage timings: each stage/runtime.json.
