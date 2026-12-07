# One-regime augmentation comparison

Fixed 2400 originals (60321 gold words); A/G BERT-base-cased, reused ELECTRA B; exact independent_judge natural focal sample and predictions reused. CPU-only. New shared 40000 source-correct word-occurrence anchors × five attempts per design. Matched augmentation size N=1932. Seeds 0/1/2/3/4; raw native-dev token macro-F1 checkpoint selection, no test-based selection.

Majority labels use exactly the 2400 originals, case-sensitive, fixed label-order ties. refined_departure is the requested majority→A grouping; label_only_departure holds natural rows fixed; label_only_original reproduces the old high-confidence-only reference. Generated returns to majority are retained with unsupported-group w=1. Certificates concern the A=B=assigned subset, not every ALL/FLIP training item. For MENTION that subset can be smaller than A=B.

Natural units are one focal per sentence. Multiple attempts/anchors and outputs share source sentences; sentence counts and repeats are reported. Token-count CP mass calculations are nominal when this dependence is not justified; no unconditional 95% claim is made. No false independence of A/B errors is assumed.

| Historical arm | Accepted | A–B agreement | Refined lower δ=0 | Old-label lower δ=0 | Unsupported agreed mass |
|---|---:|---:|---:|---:|---:|
| greedy | 19526 | 47.28% | 26.84% | 95.76% | 21.93% |
| lambda0.001 | 20087 | 49.01% | 26.84% | 95.95% | 22.50% |
| lambda0.01 | 20254 | 53.69% | 26.64% | 96.34% | 22.76% |
| lambda0.1 | 15097 | 69.98% | 25.35% | 97.30% | 25.25% |
| nearby20 | 284 | 53.17% | 2.13% | 89.76% | 52.32% |
| nearby50 | 1374 | 66.59% | 6.23% | 91.97% | 51.37% |
| nearby70 | 2587 | 71.70% | 9.50% | 93.00% | 50.57% |
| sentence20 | 411 | 63.50% | 3.70% | 88.18% | 36.78% |
| sentence50 | 2221 | 71.00% | 9.23% | 93.73% | 48.13% |
| sentence70 | 6676 | 78.80% | 19.75% | 97.50% | 35.37% |
| uniform | 13370 | 73.67% | 24.42% | 97.43% | 26.55% |

| Student | Pool size | Few-NERD native ΔF1 | CoNLL ΔF1 | WNUT ΔF1 | WikiANN ΔF1 |
|---|---:|---:|---:|---:|---:|
| uniform_ALL | 1932 | -0.218 ± 0.113 | -0.659 ± 0.797 | +0.708 ± 0.478 | -0.215 ± 0.636 |
| uniform_FLIP | 1932 | -0.011 ± 0.042 | -0.604 ± 0.700 | +1.118 ± 0.412 | -0.230 ± 0.527 |
| uniform_AGREED | 1932 | -0.255 ± 0.106 | -1.013 ± 0.806 | -0.096 ± 0.797 | -0.762 ± 0.641 |
| uniform_FLIP_full | 13609 | +0.469 ± 0.109 | +0.700 ± 0.186 | +3.618 ± 0.527 | -0.147 ± 0.275 |
| sentence70_ALL | 1932 | -0.162 ± 0.130 | -0.241 ± 0.630 | +0.888 ± 0.545 | -0.026 ± 0.550 |
| sentence70_FLIP | 1932 | -0.196 ± 0.123 | -0.458 ± 0.713 | +0.226 ± 0.664 | -0.658 ± 0.619 |
| sentence70_AGREED | 1932 | -0.234 ± 0.123 | -1.024 ± 0.733 | -0.088 ± 0.942 | -0.766 ± 0.610 |
| sentence70_FLIP_full | 6863 | +0.463 ± 0.169 | +0.222 ± 0.160 | +3.075 ± 0.589 | -0.317 ± 0.340 |
| local70_ALL | 1932 | -0.010 ± 0.052 | +0.084 ± 0.592 | +1.194 ± 0.274 | +0.284 ± 0.475 |
| local70_FLIP | 1932 | +0.111 ± 0.148 | -0.139 ± 0.685 | +0.991 ± 0.275 | -0.147 ± 0.581 |
| local70_AGREED | 1932 | +0.010 ± 0.133 | +0.011 ± 0.696 | +1.326 ± 0.589 | -0.128 ± 0.591 |
| local70_FLIP_full | 2729 | +0.373 ± 0.087 | +0.560 ± 0.485 | +1.421 ± 0.486 | -0.153 ± 0.454 |
| MENTION | 1932 | -0.021 ± 0.020 | +0.512 ± 0.451 | +1.091 ± 0.385 | +0.563 ± 0.362 |

Cells are paired mean ± seed SE in percentage points. Absolute F1/P/R, seed SDs and paired SD/SE: ../test/paired_summary.csv; per-label F1/P/R: ../test/per_label_per_seed.csv and per_label_summary.csv. Historical size-grid seqeval results were computed from cached test logits, with existing three seeds (not represented as five). Natural-pair outcomes include per-occurrence accuracy on participating occurrences and exact pair-weighted both-labels-correct rates, preserving the original held-out occurrence construction.

## Reuse and deviations

- Historical accepted token IDs and focal features were all present; no historical regeneration or scorer retraining. Recovery counts/mismatches: ../historical_pools/reuse.json. Historical pools retain their original source-correct post-filter and attempts; only accepted outputs are reused in Part 1.
- Part 2 cannot reuse historical generation: the old anchor set contains incorrect-source anchors, and ALL must now exclude those before any generation. Three new designs therefore share a new eligible occurrence-uniform anchor stream. Existing generation functions are reused; uniform uses final-only A scoring and unchanged finite-pool sampling.
- B checkpoint and all natural A/B calibration predictions/focal identities are reused; only new/generated accepted and selected ALL/MENTION inputs receive fresh B inference.
- Mention replacement uses one same-type training-mention donor per constructed sentence, retaining identical-string draws; coarse IO same-type consecutive spans follow the existing convention. Exactly N replaced-token focal features are selected without replacement. This adapts the [Dai & Adel (2020)](https://aclanthology.org/2020.coling-main.343/) mention operation to the specified focal-loss budget, not their full Bernoulli/multi-mention grid.
- Existing students cannot replace new five-seed heads because the source eligibility, matched pools and MENTION/full-FLIP cells differ. Their test logits are reused for old per-label metrics and ambiguous pairs; no encoder/test-set re-encoding is needed.
- Nominal CP coverage and group-support limitations are explicit in certificate method.json files. Pointwise 95% per pool/scheme is not simultaneous selection over all schemes/pools. Matched ALL/FLIP/AGREED have identical maximum original-gold and augmented token counts; full-FLIP cells have natural-sized mixtures. Selected checkpoint epochs can differ, per unchanged recipe.
- Full config, seeds, source eligibility, majority pool and calibration reuse are saved; no external notes were edited.

Tables: historical_comparison.csv; matched_comparison.csv; ambiguous_pairs.csv. Full group counts, agreement, flip composition and slack breakdowns are in ../historical_certificates and ../new_certificates.
