# Inward/outward causal-subspace pilot on Few-NERD

Fixed 2,400-sentence NER regime, five seeds, all 12 encoder layers for estimation and causal verification. 16,384 label-free estimation focals; 512 disjoint held-out recipient/donor sentence pairs. Full raw native/OOD tests.

Final-layer outward gradient max absolute value: **0**, exact-zero check: **True**.

Exploratory gate passed in **6/192 layer/rank pairs**. Passing requires positive outward effects and an advantage exceeding both 10% of control scale and 1.96 paired row SE against PCA and random controls, for both full outward and overhang. This is not a familywise significance claim.

## Causal verification at k=r=64

| Layer | Overhang rank | Outward ΔNLL | Overhang ΔNLL | Overhang inward-KL shift | Gate |
|---|---:|---:|---:|---:|---|
| 1 | 64 | 1.0954 ± 0.0982 | 0.9138 ± 0.0905 | 0.6748 ± 0.1112 | fail |
| 2 | 64 | 0.5086 ± 0.0691 | 0.3871 ± 0.0604 | 0.7505 ± 0.0958 | fail |
| 3 | 64 | 0.3135 ± 0.0577 | 0.2198 ± 0.0501 | 0.7358 ± 0.0789 | fail |
| 4 | 64 | 0.2356 ± 0.0496 | 0.1374 ± 0.0405 | 0.6858 ± 0.0736 | fail |
| 5 | 64 | 0.1610 ± 0.0433 | 0.0888 ± 0.0336 | 0.6576 ± 0.0703 | fail |
| 6 | 63 | 0.0766 ± 0.0266 | 0.0394 ± 0.0180 | 0.6084 ± 0.0582 | fail |
| 7 | 61 | 0.0313 ± 0.0165 | 0.0134 ± 0.0108 | 0.4661 ± 0.0541 | fail |
| 8 | 60 | 0.0290 ± 0.0120 | 0.0112 ± 0.0084 | 0.4987 ± 0.0532 | fail |
| 9 | 61 | 0.0309 ± 0.0106 | 0.0192 ± 0.0076 | 0.6049 ± 0.0596 | fail |
| 10 | 60 | 0.0181 ± 0.0073 | 0.0147 ± 0.0063 | 1.1185 ± 0.1312 | fail |
| 11 | 61 | 0.0049 ± 0.0068 | 0.0062 ± 0.0037 | 1.1575 ± 0.1362 | fail |
| 12 | 0 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | fail |

All rank pairs, controls, inward shifts and row SEs: causal/effects.csv; exact paired gate comparisons: causal/gates.json. Repeated masks and random bases are averaged within a recipient/donor pair. A failed gate does not support an outward-specific interpretation of NER changes.

## NER comparisons

Δspan F1 in points, mean ± paired seed SE against the raw baseline at the same layer. All arms use the same head recipe, training sentences, steps and native-dev token macro-F1 checkpoint criterion.

| Layer | Arm | Few-NERD | CoNLL | WNUT | WikiANN |
|---|---|---:|---:|---:|---:|
| 3 | inward_lexical_kept | -6.345 ± 0.297 | -4.053 ± 0.604 | -4.286 ± 0.806 | -4.388 ± 0.477 |
| 3 | outward_erased | -4.502 ± 0.266 | -6.299 ± 0.479 | -8.314 ± 0.586 | -4.867 ± 0.392 |
| 3 | overhang_erased | -2.475 ± 0.123 | -3.955 ± 0.587 | -2.950 ± 0.577 | -2.715 ± 0.226 |
| 3 | pca_erased | -4.939 ± 0.324 | -7.217 ± 0.787 | -7.788 ± 0.552 | -5.535 ± 0.546 |
| 3 | random_erased | -0.469 ± 0.032 | -0.664 ± 0.652 | -0.019 ± 0.145 | -0.357 ± 0.148 |
| 6 | inward_lexical_kept | -4.715 ± 0.222 | -0.787 ± 0.517 | -0.017 ± 0.698 | -1.206 ± 0.573 |
| 6 | outward_erased | -6.382 ± 0.318 | -6.444 ± 0.547 | -12.586 ± 0.434 | -5.579 ± 0.262 |
| 6 | overhang_erased | -2.879 ± 0.101 | -4.161 ± 0.213 | -4.405 ± 0.382 | -3.915 ± 0.345 |
| 6 | pca_erased | -8.843 ± 0.468 | -9.614 ± 0.921 | -11.321 ± 0.538 | -8.615 ± 0.701 |
| 6 | random_erased | -0.382 ± 0.043 | +0.118 ± 0.224 | -0.885 ± 0.275 | -0.114 ± 0.100 |
| 9 | inward_lexical_kept | -5.387 ± 0.116 | -1.688 ± 0.176 | -0.991 ± 0.688 | -0.136 ± 0.377 |
| 9 | outward_erased | -7.672 ± 0.327 | -6.936 ± 0.510 | -10.693 ± 0.638 | -5.821 ± 0.364 |
| 9 | overhang_erased | -3.022 ± 0.099 | -5.104 ± 0.505 | -5.987 ± 1.085 | -4.192 ± 0.631 |
| 9 | pca_erased | -11.065 ± 0.409 | -12.205 ± 0.539 | -12.780 ± 1.100 | -10.448 ± 0.637 |
| 9 | random_erased | -0.469 ± 0.095 | +0.304 ± 0.184 | -1.079 ± 0.814 | +0.713 ± 0.252 |
| 10 | inward_lexical_kept | -5.139 ± 0.152 | -2.620 ± 0.472 | -1.016 ± 0.559 | +0.406 ± 0.310 |
| 10 | outward_erased | -8.967 ± 0.504 | -8.921 ± 1.277 | -11.668 ± 0.804 | -7.181 ± 0.645 |
| 10 | overhang_erased | -3.251 ± 0.174 | -4.617 ± 1.064 | -3.366 ± 1.056 | -4.220 ± 0.742 |
| 10 | pca_erased | -11.164 ± 0.771 | -12.719 ± 1.406 | -11.571 ± 1.088 | -10.601 ± 1.151 |
| 10 | random_erased | -0.356 ± 0.198 | -0.358 ± 0.886 | -0.255 ± 0.523 | -0.056 ± 0.497 |
| 11 | inward_lexical_kept | -5.590 ± 0.170 | -3.636 ± 0.280 | +0.156 ± 0.233 | -0.343 ± 0.145 |
| 11 | outward_erased | -10.008 ± 0.364 | -8.772 ± 0.535 | -12.216 ± 0.760 | -8.376 ± 0.445 |
| 11 | overhang_erased | -3.441 ± 0.176 | -4.592 ± 0.412 | -3.273 ± 0.579 | -3.176 ± 0.497 |
| 11 | pca_erased | -12.639 ± 0.781 | -14.251 ± 0.653 | -11.420 ± 0.968 | -11.812 ± 0.636 |
| 11 | random_erased | -0.273 ± 0.074 | +0.724 ± 0.181 | +1.248 ± 0.722 | +0.330 ± 0.242 |
| 12 | inward_lexical_kept | -8.301 ± 0.155 | -4.931 ± 0.621 | -1.063 ± 0.785 | -6.171 ± 0.301 |
| 12 | outward_erased | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| 12 | overhang_erased | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| 12 | pca_erased | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| 12 | random_erased | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| 12 | raw_plus_masked | +3.404 ± 0.112 | -2.874 ± 0.708 | -0.108 ± 0.645 | +0.081 ± 0.359 |

Absolute F1/precision/recall, paired comparisons against PCA/random controls and all seeds: ner_projections/per_seed.csv and summary.csv. Peak baseline layer selected on native-dev span F1: 10. Diagnostic middle layer: 10.

## Receiver/broadcaster diagnostics

Descriptive stratified test sample, one focal per sentence. AUROC predicts baseline NER error using negative broadcast strength, positive inward deficit or masked entropy. No population-weighting claim.

| Dataset | Layer | Score | Mean AUROC | Mean Spearman with error |
|---|---:|---|---:|---:|
| conll2003 | 10 | broadcast | 0.4365 | 0.0804 |
| conll2003 | 10 | inward_deficit | 0.5575 | 0.0729 |
| conll2003 | 10 | masked_entropy | 0.5038 | 0.0048 |
| conll2003 | 12 | broadcast | 0.5000 | undefined |
| conll2003 | 12 | inward_deficit | 0.5070 | 0.0091 |
| conll2003 | 12 | masked_entropy | 0.5154 | 0.0196 |
| fewnerd | 10 | broadcast | 0.5130 | -0.0151 |
| fewnerd | 10 | inward_deficit | 0.5260 | 0.0307 |
| fewnerd | 10 | masked_entropy | 0.4558 | -0.0519 |
| fewnerd | 12 | broadcast | 0.5000 | undefined |
| fewnerd | 12 | inward_deficit | 0.4870 | -0.0163 |
| fewnerd | 12 | masked_entropy | 0.4617 | -0.0472 |
| wikiann | 10 | broadcast | 0.4893 | 0.0168 |
| wikiann | 10 | inward_deficit | 0.5272 | 0.0425 |
| wikiann | 10 | masked_entropy | 0.4523 | -0.0747 |
| wikiann | 12 | broadcast | 0.5000 | undefined |
| wikiann | 12 | inward_deficit | 0.4611 | -0.0596 |
| wikiann | 12 | masked_entropy | 0.4729 | -0.0416 |
| wnut | 10 | broadcast | 0.4353 | 0.0502 |
| wnut | 10 | inward_deficit | 0.5815 | 0.0629 |
| wnut | 10 | masked_entropy | 0.5747 | 0.0579 |
| wnut | 12 | broadcast | 0.5000 | undefined |
| wnut | 12 | inward_deficit | 0.5206 | 0.0166 |
| wnut | 12 | masked_entropy | 0.5717 | 0.0576 |

Per-token scores, unseen/rare/frequent entity correlations and quartile error rates with row SEs: diagnostics/. Bins below 50 rows are flagged. The final-layer broadcast score is constant by design.

## Implementation choices and limits

- Fixed 2,400-sentence regime was explicitly selected for this initial run. All fitted means, covariances and lenses use separate unlabeled native-training sentences. Exact input strings are disjoint from NER fit/dev/tests; IDs are in prepare/splits.json.
- Single-piece focal words for lenses and causal swaps; every labelled word for NER, with mean WordPiece pooling. Non-focal MLM masks are independent 15% WordPiece masks, with no forced nonempty mask. Lens target and layer12 boundary mask every focal piece; the lens targets the first piece.
- Full-vocabulary KL uses BERT’s frozen MLM LayerNorm and decoder including its bias. Both centered and raw affine translators are fitted; held-out KL is on untouched recipient sentences, not the lens-selection holdout. Conditional-mean centering does not prove complete removal of lexical information.
- Variance-matched outward eigenvectors are estimated in covariance-whitened coordinates, mapped back with the total-covariance square root, then orthonormalized separately at each rank. Covariance-weighted inward directions receive the analogous context-covariance mapping. Raw gradient bases remain separate.
- Covariance entropies use eigenvalues; lens-operator entropies use singular values. Overhang keeps residual singular values >0.5. Zero outward rank at layer12 gives an empty basis, not an arbitrary eigenspace.
- Three random subspace draws are averaged within each causal row. NER uses the first fixed random basis, matched to actual overhang rank. Nominal projection ranks are k=r=64. Identity projections at the boundary reuse the raw baseline.
- Counterfactual projected mixtures are not guaranteed on-manifold. Also, the premise that unmasked-token pretraining gradients are exclusively outward is false for original BERT: 10% of selected MLM targets remain unchanged ([BERT paper](https://aclanthology.org/N19-1423/)). These qualifications affect interpretation, not the defined measurements.
- The layer12 raw+masked reference has 1536 input dimensions and the same 256-unit hidden head recipe; it is a separate boundary reference, not an equal-parameter projection arm.
- Resolved configurations, stage runtimes, lens checkpoints, bases, covariance statistics, raw causal observations, raw NER features and selected heads are saved alongside the tables. No historical information-audit framework is reactivated.

Completed stage runtime sum before reporting: 2.43 hours. Figures: report/effective_ranks.png, inward_kl.png, overlap.png.
