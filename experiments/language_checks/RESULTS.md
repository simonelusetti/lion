H_A: MIXED — 3/4 test sets meet all three primary paradigm criteria.
H_B: PASS — tail-to-head endpoint rule: accuracy_gain: 19/24 arms, token_f1_gain: 18/24 arms.
H_C: PASS — rising trends=True, frequent-ambiguous gain condition=True, MENTION unseen/rare band condition=True.

# Language checks

Every new statistic and fit below is **computed**; student logits/features, scorer-A predictions where available, word metadata and prior Shapley contributions are **reused**. The only new model forward passes are frozen BERT MLM calls for Part A. No augmentation generation, student training, new annotations or GPU. The hypothesis rules are saved in config before execution; these are descriptive checks, not p-values.

## A. Paradigm

At most 8000 natural focal tokens per target, fixed seed0, without replacement; frequency × raw/robust ambiguity stratification. Sample frequencies therefore are not self-weighting population rates. Each focal span is replaced by one MASK. Whole-word candidates are tokens not starting ##, excluding tokenizer specials; punctuation is retained. Vocabulary entries absent from original training have no vote. Their mass is reported rather than assigned a label. Native and shared-space majority labels follow variance_decomposition conventions.

| Target | Full paradigm accuracy | Word identity accuracy | Top50 accuracy | Cached A accuracy / available n | Vote mass full / top50 |
|---|---:|---:|---:|---:|---:|
| fewnerd | 78.27% | 78.36% | 78.40% | 90.82% / 7274 | 89.97% / 85.05% |
| conll2003 | 84.85% | 85.99% | 85.12% | unavailable / 0 | 87.04% / 79.50% |
| wnut | 95.16% | 95.43% | 95.09% | unavailable / 0 | 84.88% / 76.53% |
| wikiann | 61.21% | 63.40% | 61.52% | unavailable / 0 | 88.92% / 81.10% |

A-only columns use the subset with actual cached A predictions; do not interpret unavailable rows as zeros or student baselines as A. No-vote top50 cases abstain: accuracy counts them wrong, entity micro-F1 counts entity false negatives and does not invent a positive class. Coverage is relative to the whole-word-restricted MLM distribution; full-vocabulary masses are also saved. The primary full-vocabulary paradigm and top50 results remain separate.

| Target / ambiguity | Unseen Δaccuracy | Frequent-unambiguous gap | Closest at 32+? | Ambiguous share: sample / paradigm errors | All criteria? |
|---|---:|---:|---|---:|---|
| fewnerd / raw | +15.572 pp | 0.563 pp | False | 53.34% / 73.76% | False |
| fewnerd / labels_at_least_10pct | +15.572 pp | 0.468 pp | True | 33.32% / 62.83% | True |
| conll2003 / raw | +11.702 pp | 0.169 pp | True | 49.39% / 73.51% | True |
| conll2003 / labels_at_least_10pct | +11.702 pp | 0.000 pp | True | 29.75% / 67.82% | True |
| wnut / raw | +0.145 pp | 0.105 pp | True | 28.10% / 39.53% | True |
| wnut / labels_at_least_10pct | +0.145 pp | 0.191 pp | False | 9.80% / 35.40% | False |
| wikiann / raw | +25.641 pp | 0.373 pp | True | 53.09% / 66.52% | True |
| wikiann / labels_at_least_10pct | +25.641 pp | 0.093 pp | True | 33.40% / 51.79% | True |

The unseen criterion uses accuracy; the frequent-unambiguous criterion compares the absolute paradigm/identity accuracy gap with other seen-unambiguous frequency bins. Error overrepresentation compares ambiguous shares in all paradigm errors versus the whole sampled set. Primary decisions use raw ambiguity; the 10% version is displayed separately. Per-bin/non-O F1 results: ../paradigm/metrics.csv. Complete failure 2×2 counts and ambiguous fractions: failure_cells.csv; label confusions: confusions.csv; up to 20 seeded sentence examples per cell/target: failure_examples.csv.

## B. Tail coverage and gains

| Target | Observed unseen-token rate | Test singleton rate | Good–Turing N1/N (in-domain only) |
|---|---:|---:|---:|
| fewnerd | 17.005% | 6.272% | 16.029% |
| conll2003 | 26.517% | 6.534% | not in-domain |
| wnut | 28.452% | 7.117% | not in-domain |
| wikiann | 25.257% | 5.896% | not in-domain |

Good–Turing is the empirical singleton-type count divided by 60321 training tokens, not a domain-shift correction. Per-bin gains reuse exactly the original matched/size-grid logits, each against its own baseline; all arms, both all-token and gold-entity-token restrictions are retained with paired mean/seed SE. Gold-entity-only precision/F1 excludes O-gold tokens by definition and must not be interpreted as overall entity precision.

| Endpoint metric | Arms with larger 0–1 than 32+ gain on >2 targets | Strict majority of arms? |
|---|---:|---|
| accuracy_gain | 19 / 24 | True |
| token_f1_gain | 18 / 24 | True |

95/96 all-token arm/target token-F1 curves have at least one observed adjacent-bin increase. Endpoint concentration and smoothly decreasing gains are different claims. Unweighted decreasing isotonic/PAVA fits pool violations and report residuals; they do not assert that the noisy observed curves are monotone. Closed-bin representatives are midpoints; 32+ uses that target’s observed mean training frequency. No fitted hyperparameter or checkpoint is selected from these descriptive curves.

Per-seed and summary data: ../tail/per_seed.csv and summary.csv. Fits/violations: fits.csv; fitted values and residuals: fit_residuals.csv. Prior unseen Shapley contributions are reused unchanged from variance_decomposition, joined to computed unseen rates in unseen_contributions.csv. Four-target Pearson/Spearman values in unseen_domain_associations.csv are descriptive only; no significance claims.

## C. Ambiguity by frequency

| Space / definition | Metric | Frequency Spearman | Nondecreasing observed bins? |
|---|---|---:|---|
| native / raw | ambiguous_share | +0.943 | False |
| native / raw | mean_label_entropy_nats | +0.657 | False |
| native / raw | mean_within_word_squared_distance | +1.000 | True |
| native / labels_at_least_10pct | ambiguous_share | +0.200 | False |
| native / labels_at_least_10pct | mean_label_entropy_nats | +0.200 | False |
| native / labels_at_least_10pct | mean_within_word_squared_distance | +1.000 | True |
| shared / raw | ambiguous_share | +0.943 | False |
| shared / raw | mean_label_entropy_nats | +0.429 | False |
| shared / raw | mean_within_word_squared_distance | +1.000 | True |
| shared / labels_at_least_10pct | ambiguous_share | +0.200 | False |
| shared / labels_at_least_10pct | mean_label_entropy_nats | +0.257 | False |
| shared / labels_at_least_10pct | mean_within_word_squared_distance | +1.000 | True |

Training statistics are type-weighted in six nonempty training frequency bands. Unseen is undefined as a training-word-type bin, not assigned zero entropy or dispersion. Entropy uses native labels (shared-space sensitivity also provided); robust entropy drops <10% labels and renormalizes. Dispersion is the mean per-word squared distance to its own cached block12 centroid using ALL original occurrences, then averaged across eligible types (frequency>=2), not the prior capped sample. A singleton dispersion is unestimated. These are proxies/descriptors, not WordNet senses or proof of semantic mechanisms.

| Ambiguity definition | Gain metric | Frequent ambiguous gain exceeds frequent unambiguous | Majority? |
|---|---|---:|---|
| raw | accuracy_gain | 22 / 40 | True |
| raw | token_f1_gain | 27 / 40 | True |
| labels_at_least_10pct | accuracy_gain | 21 / 40 | True |
| labels_at_least_10pct | token_f1_gain | 36 / 40 | True |

Frequent means 8+. Comparisons use matched FLIP/full-FLIP plus historical uniform/lambda0.001/lambda0.01/greedy; all other arm/band tables are retained too. These counts are across related configurations and domains, not independent experiments. Per-seed paired contrasts and SEs: hypothesis_C_contrasts.csv.

| MENTION target | Largest token-F1 gain band | Largest accuracy gain band |
|---|---|---|
| fewnerd | unseen (+0.023 pp) | unseen (-0.004 pp) |
| conll2003 | unseen (+0.732 pp) | unseen (+0.374 pp) |
| wnut | rare_1_7 (+1.340 pp) | rare_1_7 (+0.035 pp) |
| wikiann | frequent_8plus (+1.135 pp) | rare_1_7 (+0.948 pp) |

Optional WordNet: {"available_offline": false, "reason": "No offline WordNet resource found; no download attempted."}. No network access or download was attempted.

## Deviations / unavailable checks

- Actual scorer-A test predictions are cached only for the original filtered native natural-pair occurrences. Other sampled native tokens and all transfer A baselines are marked unavailable. Full-data student checkpoints were checked and are not identical to A; no proxy substitution or additional scorer/head inference was performed.
- All requested student test logits and original block12 features were available. Metadata/tokenizer alignment is not an encoder pass. No additional feature layers were computed.
- Scores are computed on a saved stratified 8000-token-or-smaller sample per target in A; no unreported weighting turns that into a random-population accuracy estimate. B/C use the full cached test populations.
- The decreasing fit is isotonic/PAVA rather than the optional example rational function. It is a descriptive shape-constrained fit, not student training. Endpoint decisions and strict monotonicity flags are separately reported.
- Majority/ambiguity are recomputed in each evaluation label space as in variance_decomposition; the native lexicon remains the common source. Whole-word vocabulary means not-## and not-special, without punctuation or plausibility filtering.
- Top50 no-vote examples abstain rather than invent a label. Empty statistical slices are unavailable. Example cells with fewer than 20 entries contain all available entries.
- H_A is adjudicated per dataset and combined as MIXED when domains disagree. H_B uses literal strict majorities of arms and targets, with both gain metrics checked. H_C positive rank trends, majority frequent-ambiguous gain contrasts, and MENTION token-F1 band concentration must all pass for PASS; mixed components yield MIXED. These are explicit operational/descriptive checks, not causal or significance tests.

Primary source definitions, seeds and runtime configs: config.yaml in run/stage folders. All newly computed tables include computed/reused status; cached contributions and A predictions are labelled reused. Labels of generated examples are not analyzed as known gold here.
