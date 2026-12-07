# Probability-matrix inversion of frozen BERT

Joint point-estimate geometric domination of every cheap control: **0/35 variant/layer settings**. This criterion requires lower SemCor Rlex AND higher SWORDS AUROC AND higher SCWS rho than MASK, both interpolations, Drop0.3 and Random-Matched at the SAME layer. All individual outcomes are retained, including failures; this is exploratory, without multiplicity correction.

Inv-MaskPrior target-column KL reduction from MASK: **78.2%**; held-out-column reduction: **-59.3%**. Simplex has worse, unmatched target fidelity under the same loss weights. A free/Simplex semantic difference therefore cannot by itself isolate an off-manifold/adversarial advantage.

Runtime forecast: nominal2.09h; final forecast2.09h; cap factor1.000. Caps were unchanged. All five variants retain40 optimizer steps. Actual stage times are listed at the end.

Layer8 cross-benchmark comparison (fixed layer, not a selected winner):

| arm | L8_Rlex | SWORDS_AUROC | SCWS_rho | NRB_MLP_F1 | WTS_MLP_F1 | NRB_Raw_error_repaired | WTS_Raw_correct_broken |
|---|---|---|---|---|---|---|---|
| Raw | 0.1630 | 0.8848 | 0.6875 | 0.6661 | 0.9829 | 0.0000 | 0.0000 |
| MASK | -0.3912 | 0.5000 | 0.3575 | 0.6153 | 0.5347 | 0.4046 | 0.5753 |
| Interp-0.5 | -0.2941 | 0.6406 | 0.4225 | 0.7233 | 0.7432 | 0.4793 | 0.3512 |
| Drop-0.3 | 0.1594 | 0.8739 | 0.6804 | 0.7202 | 0.9754 | 0.2370 | 0.0136 |
| Random-Matched | 0.6090 | 0.5023 | 0.0312 | 0.5078 | 0.5210 | 0.4156 | 0.5399 |
| Inv-MaskPrior | -0.5000 | 0.4909 | 0.0145 | 0.6080 | 0.6539 | 0.4056 | 0.4406 |
| Inv-Unigram | 4.8010 | 0.5173 | 0.0699 | 0.5823 | 0.5645 | 0.4221 | 0.5254 |
| Inv-OtherOnly | -0.1135 | 0.5772 | 0.0383 | 0.4236 | 0.5187 | 0.2782 | 0.5713 |
| Inv-Simplex | -0.3682 | 0.5950 | 0.3644 | 0.6689 | 0.6534 | 0.4483 | 0.4599 |
| Inv-FromRaw | -0.2998 | 0.5882 | 0.3356 | 0.6004 | 0.7549 | 0.4210 | 0.3208 |

## Data, independence and representation convention

{"unique_focal_inputs": 4374, "SemCor_lemmas": 120, "SemCor_native_occurrences": 1247, "SemCor_pairs": {"SL": 2784, "PS": 2838, "SYN": 1245, "CL": 1247}, "SWORDS_targets": 150, "SWORDS_pairs": 550, "SCWS_pairs": 400, "SCWS_same_word": 241, "NRB": 400, "WTS": 400, "CoarseWSD_words": ["apple", "arm", "bank", "bass", "bow", "chair", "club", "crane", "deck", "digit"], "CoarseWSD_occurrences": 600, "heldout_column_audit": 200, "cap_factor": 1.0, "exact_sentence_overlap_with_classifier_fit_or_checkpoint_validation": 0, "deduplication": "exact nonpadding input IDs plus focal WordPiece position; shared source bank already uses that convention"}

Nominal source selection: {"SemCor_lemmas": 120, "SemCor_native_occurrences": 1247, "SWORDS_targets": 150, "SWORDS_pairs": 550, "SCWS_pairs": 400, "SCWS_same_word_pairs": 241, "NRB": 400, "WTS": 400, "CoarseWSD_words": ["apple", "arm", "bank", "bass", "bow", "chair", "club", "crane", "deck", "digit"], "CoarseWSD_occurrences": 600, "calibration": 64, "nominal_total_sources": 4374, "NRB_single_piece_available": 3040, "WTS_single_piece_available": 3499, "missing_requested_coarse_words": ["mouse", "plant"], "SWORDS_count_note": "150 targets x at most(2 good+2 bad) yields at most600 direct pairs, not1500+."}.

All focal words are single WordPieces, excluding special/UNK targets. Exact input+focal duplicates are inverted once across benchmarks. Benchmark/calibration sentences are excluded from full CoNLL train AND native dev inputs before selection. Calibration:20 SemCor,20 SWORDS and24 NRB, with distinct sentence inputs and disjoint SWORDS target families; no benchmark score chooses a hyperparameter. CoarseWSD classifiers use pooled sampled native train/test occurrences for5-fold CV, one occurrence per exact sentence per noun. Lexical probes use a separate70/30 exact-sentence split.

Cached NRB/WTS word metadata repair: {"repaired_word_lists": {"nrb": 5245, "wts": 5189}, "source": "original NRB/WTS CoNLL release files", "cached_input_ID_changes": 0, "previous_artifacts_changed": false}. The earlier saved input IDs/features remain intact. Word lists/alignments were reconstructed in this directory from the original release files; no previous artifact was modified.

Layer0 means the embedding-module output AFTER position/type addition and LayerNorm. The optimized e_i and all trust/nearest-token distances are in the PRE-LayerNorm word-embedding-table coordinates. All BERT parameters are frozen; Adam updates only one768-vector or simplex logits per example. Other words, positions and sequence lengths never change. Float32 throughout, TF32 off, SDPA attention, allocator capped at6GiB. Each target j is masked independently. The other loss is forward KL(original||modified); self loss is reverse KL(current||ignorant target). All vocabulary30522 entries are retained; no top-K approximation enters either KL.

q0 uses CoNLL train WordPieces without added sentence boundaries, Laplace1 smoothing over all30522 IDs. Targets J prefer far content words then far ordinary words; when fewer than2 far content positions exist, nearby ordinary words can fill the cap4. Exact word lengths, far-target counts and MASK KLs are saved. SWORDS frame-identical inputs receive identical J positions irrespective of the focal word.

## Stage0 calibration

Feasible means >=60% reduction in mean other-column KL from MASK and >=80% reduction in mean literal-word probability from Raw, with finite outputs. Choose minimum final other KL among feasible configurations; if none, choose a finite self-suppressing fallback and flag that criterion failure. No semantic label, human rating or downstream score is used. A single LR backoff is allowed only if the initial requested configuration is nonfinite or worsens other KL. OtherOnly/Simplex/FromRaw share the selected MaskPrior trust/self settings, with self weight exactly0 for OtherOnly. Simplex-ExclSelf is Stage0-only.

| arm | lambda_self | gamma | lr | MASK_other | final_other | other_reduction | self_probability_ratio_to_Raw | self_echo_rate | mean_step_norm | max_step_norm | finite | feasible_60pct_restore_80pct_self_suppression |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Inv-MaskPrior | 0.0500 | 0.0000 | 0.0800 | 0.1293 | 0.0190 | 0.8532 | 0.1953 | 0.1719 | 10.6995 | 11.5277 | True | True |
| Inv-MaskPrior | 0.0500 | 0.0100 | 0.0800 | 0.1293 | 0.0132 | 0.8978 | 0.2357 | 0.2188 | 3.7840 | 8.6195 | True | False |
| Inv-MaskPrior | 0.0500 | 0.1000 | 0.0800 | 0.1293 | 0.0163 | 0.8740 | 0.2455 | 0.2188 | 1.3800 | 5.5016 | True | False |
| Inv-MaskPrior | 0.2000 | 0.0000 | 0.0800 | 0.1293 | 0.0282 | 0.7822 | 0.1843 | 0.1719 | 10.6334 | 11.9482 | True | True |
| Inv-MaskPrior | 0.2000 | 0.0100 | 0.0800 | 0.1293 | 0.0247 | 0.8090 | 0.2119 | 0.1719 | 6.3223 | 9.6125 | True | False |
| Inv-MaskPrior | 0.2000 | 0.1000 | 0.0800 | 0.1293 | 0.0210 | 0.8377 | 0.2326 | 0.2188 | 1.9071 | 7.6485 | True | False |
| Inv-MaskPrior | 1.0000 | 0.0000 | 0.0800 | 0.1293 | 0.0823 | 0.3632 | 0.1844 | 0.1562 | 10.5714 | 11.4813 | True | False |
| Inv-MaskPrior | 1.0000 | 0.0100 | 0.0800 | 0.1293 | 0.0831 | 0.3575 | 0.1880 | 0.1562 | 8.8088 | 10.7564 | True | False |
| Inv-MaskPrior | 1.0000 | 0.1000 | 0.0800 | 0.1293 | 0.0674 | 0.4785 | 0.2117 | 0.1875 | 4.4762 | 8.4300 | True | False |
| Inv-Unigram | 0.0500 | 0.0000 | 0.0800 | 0.1293 | 0.0229 | 0.8226 | 0.0004 | 0.0000 | 10.8035 | 12.0295 | True | True |
| Inv-Unigram | 0.0500 | 0.0100 | 0.0800 | 0.1293 | 0.0180 | 0.8607 | 0.0004 | 0.0000 | 3.8065 | 7.3898 | True | True |
| Inv-Unigram | 0.0500 | 0.1000 | 0.0800 | 0.1293 | 0.0161 | 0.8758 | 0.0020 | 0.0000 | 1.1777 | 3.7943 | True | True |
| Inv-Unigram | 0.2000 | 0.0000 | 0.0800 | 0.1293 | 0.0705 | 0.4549 | 0.0011 | 0.0000 | 10.7821 | 11.9464 | True | False |
| Inv-Unigram | 0.2000 | 0.0100 | 0.0800 | 0.1293 | 0.0523 | 0.5953 | 0.0013 | 0.0000 | 6.3149 | 9.4650 | True | False |
| Inv-Unigram | 0.2000 | 0.1000 | 0.0800 | 0.1293 | 0.0484 | 0.6255 | 0.0002 | 0.0000 | 2.0995 | 5.7780 | True | True |
| Inv-Unigram | 1.0000 | 0.0000 | 0.0800 | 0.1293 | 0.1262 | 0.0240 | 0.0005 | 0.0000 | 10.6766 | 12.2108 | True | False |
| Inv-Unigram | 1.0000 | 0.0100 | 0.0800 | 0.1293 | 0.1247 | 0.0357 | 0.0002 | 0.0000 | 9.2229 | 10.6937 | True | False |
| Inv-Unigram | 1.0000 | 0.1000 | 0.0800 | 0.1293 | 0.1104 | 0.1461 | 0.0001 | 0.0000 | 4.8947 | 8.9552 | True | False |
| Inv-OtherOnly | 0.0000 | 0.0000 | 0.0800 | 0.1293 | 0.0096 | 0.9261 | 0.1032 | 0.1094 | 10.9933 | 11.9904 | True | True |
| Inv-Simplex | 0.0500 | 0.0000 | 0.0800 | 0.1293 | 0.0987 | 0.2368 | 0.2651 | 0.2500 | 0.6802 | 1.3183 | True | False |
| Simplex-ExclSelf | 0.0500 | 0.0000 | 0.0800 | 0.1293 | 0.0988 | 0.2358 | 0.2650 | 0.2500 | 0.6794 | 1.3180 | True | False |
| Inv-FromRaw | 0.0500 | 0.0000 | 0.0800 | 0.1293 | 0.0125 | 0.9031 | 0.2578 | 0.2344 | 11.1534 | 12.8614 | True | False |

Effective selected parameters: {"Inv-MaskPrior": {"self": 0.05, "trust": 0.0, "lr": 0.08, "lr_end": 0.008, "criteria_met": true, "selection_rule": "min final other KL among finite >=60% restoration and >=80% self suppression; if none, finite self-suppressing fallback, explicitly flagged"}, "Inv-Unigram": {"self": 0.05, "trust": 0.1, "lr": 0.08, "lr_end": 0.008, "criteria_met": true, "selection_rule": "min final other KL among finite >=60% restoration and >=80% self suppression; if none, finite self-suppressing fallback, explicitly flagged"}, "Inv-OtherOnly": {"self": 0.0, "trust": 0.0, "lr": 0.08, "lr_end": 0.008, "selection_rule": "min final other KL among finite >=60% restoration and >=80% self suppression; if none, finite self-suppressing fallback, explicitly flagged", "focused_criteria_met": true}, "Inv-Simplex": {"self": 0.05, "trust": 0.0, "lr": 0.08, "lr_end": 0.008, "selection_rule": "min final other KL among finite >=60% restoration and >=80% self suppression; if none, finite self-suppressing fallback, explicitly flagged", "focused_criteria_met": false}, "Simplex-ExclSelf": {"self": 0.05, "trust": 0.0, "lr": 0.08, "lr_end": 0.008, "selection_rule": "min final other KL among finite >=60% restoration and >=80% self suppression; if none, finite self-suppressing fallback, explicitly flagged", "focused_criteria_met": false}, "Inv-FromRaw": {"self": 0.05, "trust": 0.0, "lr": 0.08, "lr_end": 0.008, "selection_rule": "min final other KL among finite >=60% restoration and >=80% self suppression; if none, finite self-suppressing fallback, explicitly flagged", "focused_criteria_met": false}}.

Simplex candidates are MASK + top512 context-mask posterior tokens +128 Euclidean nearest word embeddings, with duplicate IDs removed. Full Simplex permits the original token; ExclSelf removes its ID. Softmax weights form an exact convex combination. Initialization assigns0.9 mass to MASK and0.1 uniformly to the remainder, so gradients can move from a finite softmax state; this differs from the exact MASK vertex used by the free input vector. A convex hull is not the discrete token manifold or proof of linguistic validity.

## Table1: internal physics and held-out columns

Physics is per unique focal input, averaged once per row. Held-out j columns never enter the optimizer; the same audit inputs/columns are used for every arm. Self target differs for Unigram, so its self KL is not directly interchangeable with the MASK-target KL. Actual initialization is separately saved: FromRaw starts at other KL0, while the common comparison reference remains MASK.

| arm | L_other_MASK_reference | L_other_initial_actual | L_other | target_other_reduction | heldout_MASK_KL | heldout_final_KL | heldout_other_reduction | self_probability | self_echo | self_entropy | self_KL_to_target | distance_to_MASK | distance_to_Raw | cosine_to_Raw | nearest_embedding_distance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw | 0.1345 | 0.0000 | 0.0000 | 1.0000 | 0.2240 | 0.0000 | 1.0000 | 0.7790 | 0.8555 | 1.1413 | 4.2455 | 1.9136 | 0.0000 | 1.0000 | 0.0000 |
| MASK | 0.1345 | 0.1345 | 0.1345 | 0.0000 | 0.2240 | 0.2240 | 0.0000 | 0.1565 | 0.2126 | 3.0104 | 0.0000 | 0.0000 | 1.9136 | 0.0560 | 0.0000 |
| Interp-0.5 | 0.1345 | 0.0913 | 0.0913 | 0.3212 | 0.2240 | 0.1074 | 0.5206 | 0.2047 | 0.2725 | 2.8794 | 0.1461 | 0.9568 | 0.9568 | 0.6434 | 0.9565 |
| Interp-0.25 | 0.1345 | 0.1266 | 0.1266 | 0.0591 | 0.2240 | 0.1953 | 0.1278 | 0.1636 | 0.2202 | 2.9708 | 0.0164 | 0.4784 | 1.4352 | 0.3043 | 0.4784 |
| Drop-0.3 | 0.1345 | 0.0116 | 0.0116 | 0.9138 | 0.2240 | 0.0091 | 0.9592 | 0.7440 | 0.8356 | 1.3643 | 3.9780 | 2.0745 | 0.7997 | 0.8363 | 0.7997 |
| Random-Matched | 0.1345 | 0.2086 | 0.2086 | -0.5507 | 0.2240 | 0.5505 | -1.4578 | 0.0034 | 0.0064 | 5.4889 | 7.0130 | 10.6914 | 10.8620 | 0.0084 | 10.6769 |
| Inv-MaskPrior | 0.1345 | 0.1345 | 0.0293 | 0.7819 | 0.2240 | 0.3567 | -0.5927 | 0.1273 | 0.1614 | 3.1657 | 1.8385 | 10.6914 | 10.8405 | 0.0341 | 10.6612 |
| Inv-Unigram | 0.1345 | 0.1345 | 0.0257 | 0.8091 | 0.2240 | 0.4065 | -0.8148 | 0.0054 | 0.0066 | 6.3928 | 1.2010 | 1.3712 | 2.3659 | 0.0576 | 1.3710 |
| Inv-OtherOnly | 0.1345 | 0.1345 | 0.0188 | 0.8604 | 0.2240 | 0.4230 | -0.8884 | 0.0583 | 0.0869 | 3.6719 | 6.7270 | 11.0760 | 11.1924 | 0.0389 | 11.0369 |
| Inv-Simplex | 0.1345 | 0.1336 | 0.1051 | 0.2184 | 0.2240 | 0.1664 | 0.2573 | 0.1584 | 0.2135 | 2.9885 | 0.0233 | 0.7411 | 1.3718 | 0.2936 | 0.5776 |
| Inv-FromRaw | 0.1345 | 0.0000 | 0.0183 | 0.8638 | 0.2240 | 0.2519 | -0.1248 | 0.1723 | 0.2044 | 2.7326 | 0.9456 | 11.0975 | 10.8744 | 0.1536 | 10.8256 |

Mask-start versus Raw-start convergence (high cosine is not proof of a unique/intrinsic fixed point):

| layer | mean_cosine | cosine_row_SE | mean_L2 |
|---|---|---|---|
| 0.0000 | 0.1001 | 0.0016 | 31.5182 |
| 2.0000 | 0.2522 | 0.0020 | 25.1544 |
| 4.0000 | 0.3351 | 0.0026 | 23.2584 |
| 6.0000 | 0.4201 | 0.0032 | 22.5198 |
| 8.0000 | 0.4856 | 0.0037 | 20.5337 |
| 10.0000 | 0.5569 | 0.0041 | 19.5785 |
| 12.0000 | 0.5959 | 0.0040 | 11.1502 |

Residual identity probes predict original UNCased WordPiece IDs, not case-sensitive orthography. Both models train on70% sentence groups; test-only IDs cannot be predicted and their mass is reported separately. Linear C=1; probe MLP has a fixed40-epoch budget and no test-based checkpoint selection. Lower identity accuracy alone is not evidence that meaning survived.

| layer | arm | head | accuracy | seen_word_ID_accuracy | test_unseen_ID_share | train_ID_types |
|---|---|---|---|---|---|---|
| 0.0000 | Raw | linear | 0.9113 | 1.0000 | 0.0887 | 268.0000 |
| 0.0000 | MASK | linear | 0.0134 | 0.0147 | 0.0887 | 268.0000 |
| 0.0000 | Interp-0.5 | linear | 0.9086 | 0.9971 | 0.0887 | 268.0000 |
| 0.0000 | Interp-0.25 | linear | 0.8441 | 0.9263 | 0.0887 | 268.0000 |
| 0.0000 | Drop-0.3 | linear | 0.9113 | 1.0000 | 0.0887 | 268.0000 |
| 0.0000 | Random-Matched | linear | 0.0081 | 0.0088 | 0.0887 | 268.0000 |
| 0.0000 | Inv-MaskPrior | linear | 0.0511 | 0.0560 | 0.0887 | 268.0000 |
| 0.0000 | Inv-Unigram | linear | 0.0081 | 0.0088 | 0.0887 | 268.0000 |
| 0.0000 | Inv-OtherOnly | linear | 0.0430 | 0.0472 | 0.0887 | 268.0000 |
| 0.0000 | Inv-Simplex | linear | 0.0995 | 0.1091 | 0.0887 | 268.0000 |
| 0.0000 | Inv-FromRaw | linear | 0.2903 | 0.3186 | 0.0887 | 268.0000 |
| 0.0000 | Raw | MLP | 0.9113 | 1.0000 | 0.0887 | 268.0000 |
| 0.0000 | MASK | MLP | 0.0108 | 0.0118 | 0.0887 | 268.0000 |
| 0.0000 | Interp-0.5 | MLP | 0.9032 | 0.9912 | 0.0887 | 268.0000 |
| 0.0000 | Interp-0.25 | MLP | 0.7043 | 0.7729 | 0.0887 | 268.0000 |
| 0.0000 | Drop-0.3 | MLP | 0.9113 | 1.0000 | 0.0887 | 268.0000 |
| 0.0000 | Random-Matched | MLP | 0.0054 | 0.0059 | 0.0887 | 268.0000 |
| 0.0000 | Inv-MaskPrior | MLP | 0.0323 | 0.0354 | 0.0887 | 268.0000 |
| 0.0000 | Inv-Unigram | MLP | 0.0027 | 0.0029 | 0.0887 | 268.0000 |
| 0.0000 | Inv-OtherOnly | MLP | 0.0430 | 0.0472 | 0.0887 | 268.0000 |
| 0.0000 | Inv-Simplex | MLP | 0.0565 | 0.0619 | 0.0887 | 268.0000 |
| 0.0000 | Inv-FromRaw | MLP | 0.1801 | 0.1976 | 0.0887 | 268.0000 |
| 6.0000 | Raw | linear | 0.7930 | 0.8702 | 0.0887 | 268.0000 |
| 6.0000 | MASK | linear | 0.2124 | 0.2330 | 0.0887 | 268.0000 |
| 6.0000 | Interp-0.5 | linear | 0.4731 | 0.5192 | 0.0887 | 268.0000 |
| 6.0000 | Interp-0.25 | linear | 0.2285 | 0.2507 | 0.0887 | 268.0000 |
| 6.0000 | Drop-0.3 | linear | 0.7930 | 0.8702 | 0.0887 | 268.0000 |
| 6.0000 | Random-Matched | linear | 0.0188 | 0.0206 | 0.0887 | 268.0000 |
| 6.0000 | Inv-MaskPrior | linear | 0.1102 | 0.1209 | 0.0887 | 268.0000 |
| 6.0000 | Inv-Unigram | linear | 0.0323 | 0.0354 | 0.0887 | 268.0000 |
| 6.0000 | Inv-OtherOnly | linear | 0.1075 | 0.1180 | 0.0887 | 268.0000 |
| 6.0000 | Inv-Simplex | linear | 0.2177 | 0.2389 | 0.0887 | 268.0000 |
| 6.0000 | Inv-FromRaw | linear | 0.3038 | 0.3333 | 0.0887 | 268.0000 |
| 6.0000 | FisherTopK_k256 | linear | 0.8038 | 0.8820 | 0.0887 | 268.0000 |
| 6.0000 | Raw | MLP | 0.8253 | 0.9056 | 0.0887 | 268.0000 |
| 6.0000 | MASK | MLP | 0.2177 | 0.2389 | 0.0887 | 268.0000 |
| 6.0000 | Interp-0.5 | MLP | 0.4032 | 0.4425 | 0.0887 | 268.0000 |
| 6.0000 | Interp-0.25 | MLP | 0.2366 | 0.2596 | 0.0887 | 268.0000 |
| 6.0000 | Drop-0.3 | MLP | 0.8253 | 0.9056 | 0.0887 | 268.0000 |
| 6.0000 | Random-Matched | MLP | 0.0242 | 0.0265 | 0.0887 | 268.0000 |
| 6.0000 | Inv-MaskPrior | MLP | 0.0968 | 0.1062 | 0.0887 | 268.0000 |
| 6.0000 | Inv-Unigram | MLP | 0.0269 | 0.0295 | 0.0887 | 268.0000 |
| 6.0000 | Inv-OtherOnly | MLP | 0.0941 | 0.1032 | 0.0887 | 268.0000 |
| 6.0000 | Inv-Simplex | MLP | 0.2312 | 0.2537 | 0.0887 | 268.0000 |
| 6.0000 | Inv-FromRaw | MLP | 0.2769 | 0.3038 | 0.0887 | 268.0000 |
| 6.0000 | FisherTopK_k256 | MLP | 0.8091 | 0.8879 | 0.0887 | 268.0000 |
| 10.0000 | Raw | linear | 0.7285 | 0.7994 | 0.0887 | 268.0000 |
| 10.0000 | MASK | linear | 0.3172 | 0.3481 | 0.0887 | 268.0000 |
| 10.0000 | Interp-0.5 | linear | 0.3871 | 0.4248 | 0.0887 | 268.0000 |
| 10.0000 | Interp-0.25 | linear | 0.3253 | 0.3569 | 0.0887 | 268.0000 |
| 10.0000 | Drop-0.3 | linear | 0.7285 | 0.7994 | 0.0887 | 268.0000 |
| 10.0000 | Random-Matched | linear | 0.0134 | 0.0147 | 0.0887 | 268.0000 |
| 10.0000 | Inv-MaskPrior | linear | 0.2070 | 0.2271 | 0.0887 | 268.0000 |
| 10.0000 | Inv-Unigram | linear | 0.0403 | 0.0442 | 0.0887 | 268.0000 |
| 10.0000 | Inv-OtherOnly | linear | 0.1398 | 0.1534 | 0.0887 | 268.0000 |
| 10.0000 | Inv-Simplex | linear | 0.3226 | 0.3540 | 0.0887 | 268.0000 |
| 10.0000 | Inv-FromRaw | linear | 0.3387 | 0.3717 | 0.0887 | 268.0000 |
| 10.0000 | FisherTopK_k256 | linear | 0.7312 | 0.8024 | 0.0887 | 268.0000 |
| 10.0000 | Raw | MLP | 0.7312 | 0.8024 | 0.0887 | 268.0000 |
| 10.0000 | MASK | MLP | 0.3306 | 0.3628 | 0.0887 | 268.0000 |
| 10.0000 | Interp-0.5 | MLP | 0.3871 | 0.4248 | 0.0887 | 268.0000 |
| 10.0000 | Interp-0.25 | MLP | 0.3333 | 0.3658 | 0.0887 | 268.0000 |
| 10.0000 | Drop-0.3 | MLP | 0.7285 | 0.7994 | 0.0887 | 268.0000 |
| 10.0000 | Random-Matched | MLP | 0.0215 | 0.0236 | 0.0887 | 268.0000 |
| 10.0000 | Inv-MaskPrior | MLP | 0.2070 | 0.2271 | 0.0887 | 268.0000 |
| 10.0000 | Inv-Unigram | MLP | 0.0538 | 0.0590 | 0.0887 | 268.0000 |
| 10.0000 | Inv-OtherOnly | MLP | 0.1371 | 0.1504 | 0.0887 | 268.0000 |
| 10.0000 | Inv-Simplex | MLP | 0.3306 | 0.3628 | 0.0887 | 268.0000 |
| 10.0000 | Inv-FromRaw | MLP | 0.3441 | 0.3776 | 0.0887 | 268.0000 |
| 10.0000 | FisherTopK_k256 | MLP | 0.7312 | 0.8024 | 0.0887 | 268.0000 |
| 12.0000 | Raw | linear | 0.7661 | 0.8407 | 0.0887 | 268.0000 |
| 12.0000 | MASK | linear | 0.3844 | 0.4218 | 0.0887 | 268.0000 |
| 12.0000 | Interp-0.5 | linear | 0.4301 | 0.4720 | 0.0887 | 268.0000 |
| 12.0000 | Interp-0.25 | linear | 0.3898 | 0.4277 | 0.0887 | 268.0000 |
| 12.0000 | Drop-0.3 | linear | 0.7634 | 0.8378 | 0.0887 | 268.0000 |
| 12.0000 | Random-Matched | linear | 0.0215 | 0.0236 | 0.0887 | 268.0000 |
| 12.0000 | Inv-MaskPrior | linear | 0.2903 | 0.3186 | 0.0887 | 268.0000 |
| 12.0000 | Inv-Unigram | linear | 0.0511 | 0.0560 | 0.0887 | 268.0000 |
| 12.0000 | Inv-OtherOnly | linear | 0.1747 | 0.1917 | 0.0887 | 268.0000 |
| 12.0000 | Inv-Simplex | linear | 0.3844 | 0.4218 | 0.0887 | 268.0000 |
| 12.0000 | Inv-FromRaw | linear | 0.3763 | 0.4130 | 0.0887 | 268.0000 |
| 12.0000 | Raw | MLP | 0.7742 | 0.8496 | 0.0887 | 268.0000 |
| 12.0000 | MASK | MLP | 0.3952 | 0.4336 | 0.0887 | 268.0000 |
| 12.0000 | Interp-0.5 | MLP | 0.4301 | 0.4720 | 0.0887 | 268.0000 |
| 12.0000 | Interp-0.25 | MLP | 0.3898 | 0.4277 | 0.0887 | 268.0000 |
| 12.0000 | Drop-0.3 | MLP | 0.7688 | 0.8437 | 0.0887 | 268.0000 |
| 12.0000 | Random-Matched | MLP | 0.0269 | 0.0295 | 0.0887 | 268.0000 |
| 12.0000 | Inv-MaskPrior | MLP | 0.2957 | 0.3245 | 0.0887 | 268.0000 |
| 12.0000 | Inv-Unigram | MLP | 0.0376 | 0.0413 | 0.0887 | 268.0000 |
| 12.0000 | Inv-OtherOnly | MLP | 0.1505 | 0.1652 | 0.0887 | 268.0000 |
| 12.0000 | Inv-Simplex | MLP | 0.3898 | 0.4277 | 0.0887 | 268.0000 |
| 12.0000 | Inv-FromRaw | MLP | 0.3710 | 0.4071 | 0.0887 | 268.0000 |

## Table2: SemCor and context richness

Word-macro cells use the same complete target-word set across arms, with500 shared target-word bootstrap resamples. A pair’s richness is the mean of both endpoint MASK other-KLs; threshold is the native-focal median. SWORDS uses its original-frame MASK KL and original-frame median, shared by every candidate. Low-gap is not assumed to mean a short sentence; actual word lengths are saved. Words without all four cells in a stratum are excluded from that stratum and counts are shown.

Rlex is (PS−SYN)/(SL−CL). Its raw value and bootstrap interval are retained, but a nonpositive or numerically zero denominator prevents interpreting a lower ratio as better lexical disentanglement; those cases cannot count toward geometric domination. Positive denominators near zero can still produce unstable ratios.

| layer | arm | stratum | words | PS | SYN | PS_minus_SYN | SL_minus_CL | Rlex | CI_low | CI_high |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | Raw | all | 120.0000 | 0.7270 | 0.2241 | 0.5028 | 0.7217 | 0.6968 | 0.6564 | 0.7349 |
| 0.0000 | Raw | low_MASK_gap | 60.0000 | 0.7335 | 0.2154 | 0.5181 | 0.7231 | 0.7166 | 0.6402 | 0.7948 |
| 0.0000 | Raw | high_MASK_gap | 118.0000 | 0.7272 | 0.2257 | 0.5015 | 0.7157 | 0.7008 | 0.6601 | 0.7437 |
| 0.0000 | MASK | all | 120.0000 | 0.8192 | 0.8204 | -0.0012 | 0.0052 | -0.2374 | -2.8255 | 1.8521 |
| 0.0000 | MASK | low_MASK_gap | 60.0000 | 0.8176 | 0.8152 | 0.0024 | 0.0098 | 0.2429 | -4.7900 | 10.6470 |
| 0.0000 | MASK | high_MASK_gap | 118.0000 | 0.8235 | 0.8218 | 0.0017 | 0.0048 | 0.3532 | -2.4767 | 5.3332 |
| 0.0000 | Interp-0.5 | all | 120.0000 | 0.6904 | 0.3840 | 0.3063 | 0.4462 | 0.6866 | 0.6393 | 0.7305 |
| 0.0000 | Interp-0.5 | low_MASK_gap | 60.0000 | 0.6924 | 0.3733 | 0.3191 | 0.4510 | 0.7076 | 0.6011 | 0.8099 |
| 0.0000 | Interp-0.5 | high_MASK_gap | 118.0000 | 0.6937 | 0.3856 | 0.3081 | 0.4424 | 0.6965 | 0.6541 | 0.7479 |
| 0.0000 | Interp-0.25 | all | 120.0000 | 0.7384 | 0.6481 | 0.0902 | 0.1383 | 0.6523 | 0.5793 | 0.7256 |
| 0.0000 | Interp-0.25 | low_MASK_gap | 60.0000 | 0.7372 | 0.6392 | 0.0980 | 0.1440 | 0.6806 | 0.4742 | 0.9255 |
| 0.0000 | Interp-0.25 | high_MASK_gap | 118.0000 | 0.7433 | 0.6498 | 0.0936 | 0.1368 | 0.6841 | 0.6046 | 0.7798 |
| 0.0000 | Drop-0.3 | all | 120.0000 | 0.6395 | 0.1956 | 0.4439 | 0.6370 | 0.6969 | 0.6549 | 0.7352 |
| 0.0000 | Drop-0.3 | low_MASK_gap | 60.0000 | 0.6469 | 0.1879 | 0.4591 | 0.6385 | 0.7190 | 0.6391 | 0.7971 |
| 0.0000 | Drop-0.3 | high_MASK_gap | 118.0000 | 0.6400 | 0.1970 | 0.4429 | 0.6314 | 0.7015 | 0.6618 | 0.7439 |
| 0.0000 | Random-Matched | all | 120.0000 | 0.0041 | 0.0034 | 0.0007 | 0.0006 | 1.1729 | -9.9750 | 12.8569 |
| 0.0000 | Random-Matched | low_MASK_gap | 60.0000 | 0.0035 | 0.0028 | 0.0007 | -0.0003 | -2.3199 | -12.4972 | 10.0389 |
| 0.0000 | Random-Matched | high_MASK_gap | 118.0000 | 0.0055 | 0.0031 | 0.0024 | 0.0025 | 0.9436 | -5.0059 | 7.5311 |
| 0.0000 | Inv-MaskPrior | all | 120.0000 | 0.0243 | 0.0210 | 0.0034 | 0.0124 | 0.2703 | -0.2347 | 0.7463 |
| 0.0000 | Inv-MaskPrior | low_MASK_gap | 60.0000 | 0.0284 | 0.0214 | 0.0069 | 0.0120 | 0.5788 | -2.5984 | 9.3258 |
| 0.0000 | Inv-MaskPrior | high_MASK_gap | 118.0000 | 0.0249 | 0.0215 | 0.0034 | 0.0145 | 0.2340 | -0.2439 | 0.8837 |
| 0.0000 | Inv-Unigram | all | 120.0000 | 0.1641 | 0.1723 | -0.0083 | -0.0040 | 2.0709 | -16.5734 | 12.8386 |
| 0.0000 | Inv-Unigram | low_MASK_gap | 60.0000 | 0.1790 | 0.2002 | -0.0212 | 0.0055 | -3.8580 | -19.2925 | 24.8305 |
| 0.0000 | Inv-Unigram | high_MASK_gap | 118.0000 | 0.1576 | 0.1632 | -0.0056 | -0.0072 | 0.7683 | -7.2774 | 7.9522 |
| 0.0000 | Inv-OtherOnly | all | 120.0000 | 0.0219 | 0.0210 | 0.0009 | 0.0216 | 0.0408 | -0.2310 | 0.2783 |
| 0.0000 | Inv-OtherOnly | low_MASK_gap | 60.0000 | 0.0219 | 0.0196 | 0.0023 | 0.0196 | 0.1198 | -0.6064 | 1.1543 |
| 0.0000 | Inv-OtherOnly | high_MASK_gap | 118.0000 | 0.0199 | 0.0197 | 0.0002 | 0.0258 | 0.0068 | -0.2798 | 0.3042 |
| 0.0000 | Inv-Simplex | all | 120.0000 | 0.5033 | 0.5196 | -0.0164 | 0.0136 | -1.2062 | -11.9708 | 3.0201 |
| 0.0000 | Inv-Simplex | low_MASK_gap | 60.0000 | 0.5392 | 0.5359 | 0.0033 | 0.0143 | 0.2280 | -15.1669 | 8.4985 |
| 0.0000 | Inv-Simplex | high_MASK_gap | 118.0000 | 0.4916 | 0.5055 | -0.0139 | 0.0146 | -0.9559 | -8.9859 | 4.7375 |
| 0.0000 | Inv-FromRaw | all | 120.0000 | 0.0555 | 0.0500 | 0.0055 | 0.0623 | 0.0883 | -0.0391 | 0.2127 |
| 0.0000 | Inv-FromRaw | low_MASK_gap | 60.0000 | 0.0500 | 0.0429 | 0.0071 | 0.0586 | 0.1207 | -0.1549 | 0.4644 |
| 0.0000 | Inv-FromRaw | high_MASK_gap | 118.0000 | 0.0593 | 0.0522 | 0.0071 | 0.0661 | 0.1075 | -0.0374 | 0.2405 |
| 4.0000 | Raw | all | 120.0000 | 0.6120 | 0.4065 | 0.2055 | 0.4941 | 0.4159 | 0.3672 | 0.4574 |
| 4.0000 | Raw | low_MASK_gap | 60.0000 | 0.5913 | 0.3998 | 0.1914 | 0.4923 | 0.3889 | 0.3034 | 0.4750 |
| 4.0000 | Raw | high_MASK_gap | 118.0000 | 0.6152 | 0.4064 | 0.2087 | 0.4958 | 0.4211 | 0.3740 | 0.4749 |
| 4.0000 | MASK | all | 120.0000 | 0.6145 | 0.6395 | -0.0250 | 0.0505 | -0.4960 | -0.7317 | -0.2736 |
| 4.0000 | MASK | low_MASK_gap | 60.0000 | 0.6006 | 0.6342 | -0.0335 | 0.0614 | -0.5458 | -1.0287 | -0.1682 |
| 4.0000 | MASK | high_MASK_gap | 118.0000 | 0.6189 | 0.6402 | -0.0213 | 0.0462 | -0.4605 | -0.7468 | -0.2009 |
| 4.0000 | Interp-0.5 | all | 120.0000 | 0.5990 | 0.5818 | 0.0172 | 0.1299 | 0.1323 | 0.0431 | 0.2249 |
| 4.0000 | Interp-0.5 | low_MASK_gap | 60.0000 | 0.5858 | 0.5787 | 0.0071 | 0.1414 | 0.0502 | -0.1118 | 0.2261 |
| 4.0000 | Interp-0.5 | high_MASK_gap | 118.0000 | 0.6034 | 0.5824 | 0.0210 | 0.1262 | 0.1666 | 0.0704 | 0.2717 |
| 4.0000 | Interp-0.25 | all | 120.0000 | 0.6081 | 0.6304 | -0.0223 | 0.0563 | -0.3973 | -0.5975 | -0.1955 |
| 4.0000 | Interp-0.25 | low_MASK_gap | 60.0000 | 0.5950 | 0.6263 | -0.0312 | 0.0686 | -0.4557 | -0.8474 | -0.1222 |
| 4.0000 | Interp-0.25 | high_MASK_gap | 118.0000 | 0.6120 | 0.6306 | -0.0186 | 0.0517 | -0.3595 | -0.6049 | -0.1257 |
| 4.0000 | Drop-0.3 | all | 120.0000 | 0.5972 | 0.4062 | 0.1910 | 0.4567 | 0.4181 | 0.3705 | 0.4589 |
| 4.0000 | Drop-0.3 | low_MASK_gap | 60.0000 | 0.5800 | 0.3992 | 0.1807 | 0.4519 | 0.3999 | 0.3172 | 0.4850 |
| 4.0000 | Drop-0.3 | high_MASK_gap | 118.0000 | 0.6008 | 0.4071 | 0.1937 | 0.4591 | 0.4219 | 0.3738 | 0.4760 |
| 4.0000 | Random-Matched | all | 120.0000 | 0.2543 | 0.2499 | 0.0045 | 0.0031 | 1.4313 | -12.5644 | 13.5089 |
| 4.0000 | Random-Matched | low_MASK_gap | 60.0000 | 0.2473 | 0.2446 | 0.0027 | 0.0002 | 11.0638 | -11.9878 | 16.8750 |
| 4.0000 | Random-Matched | high_MASK_gap | 118.0000 | 0.2568 | 0.2519 | 0.0049 | 0.0052 | 0.9492 | -6.8190 | 6.3717 |
| 4.0000 | Inv-MaskPrior | all | 120.0000 | 0.2538 | 0.2623 | -0.0086 | 0.0213 | -0.4011 | -1.8750 | 0.1572 |
| 4.0000 | Inv-MaskPrior | low_MASK_gap | 60.0000 | 0.2378 | 0.2525 | -0.0147 | 0.0309 | -0.4765 | -3.4203 | 0.7078 |
| 4.0000 | Inv-MaskPrior | high_MASK_gap | 118.0000 | 0.2628 | 0.2694 | -0.0066 | 0.0186 | -0.3533 | -2.9074 | 0.5788 |
| 4.0000 | Inv-Unigram | all | 120.0000 | 0.3772 | 0.3933 | -0.0160 | -0.0054 | 2.9863 | -23.3720 | 18.2677 |
| 4.0000 | Inv-Unigram | low_MASK_gap | 60.0000 | 0.3979 | 0.4195 | -0.0216 | -0.0115 | 1.8746 | -18.2770 | 15.2794 |
| 4.0000 | Inv-Unigram | high_MASK_gap | 118.0000 | 0.3754 | 0.3831 | -0.0077 | -0.0061 | 1.2682 | -8.2705 | 7.6771 |
| 4.0000 | Inv-OtherOnly | all | 120.0000 | 0.2253 | 0.2256 | -0.0003 | 0.0251 | -0.0121 | -0.4312 | 0.4093 |
| 4.0000 | Inv-OtherOnly | low_MASK_gap | 60.0000 | 0.2099 | 0.2033 | 0.0066 | 0.0105 | 0.6340 | -5.8936 | 7.3044 |
| 4.0000 | Inv-OtherOnly | high_MASK_gap | 118.0000 | 0.2308 | 0.2290 | 0.0018 | 0.0295 | 0.0612 | -0.3584 | 0.5883 |
| 4.0000 | Inv-Simplex | all | 120.0000 | 0.5823 | 0.6067 | -0.0244 | 0.0521 | -0.4687 | -0.6687 | -0.2607 |
| 4.0000 | Inv-Simplex | low_MASK_gap | 60.0000 | 0.5767 | 0.6063 | -0.0296 | 0.0646 | -0.4582 | -0.8896 | -0.0914 |
| 4.0000 | Inv-Simplex | high_MASK_gap | 118.0000 | 0.5832 | 0.6049 | -0.0216 | 0.0476 | -0.4548 | -0.7515 | -0.2175 |
| 4.0000 | Inv-FromRaw | all | 120.0000 | 0.2627 | 0.2751 | -0.0124 | 0.0829 | -0.1500 | -0.2851 | -0.0285 |
| 4.0000 | Inv-FromRaw | low_MASK_gap | 60.0000 | 0.2504 | 0.2573 | -0.0068 | 0.0608 | -0.1126 | -0.4752 | 0.2712 |
| 4.0000 | Inv-FromRaw | high_MASK_gap | 118.0000 | 0.2665 | 0.2767 | -0.0102 | 0.0905 | -0.1124 | -0.2643 | 0.0355 |
| 6.0000 | Raw | all | 120.0000 | 0.5617 | 0.4490 | 0.1127 | 0.4048 | 0.2784 | 0.2265 | 0.3272 |
| 6.0000 | Raw | low_MASK_gap | 60.0000 | 0.5378 | 0.4406 | 0.0973 | 0.4024 | 0.2417 | 0.1467 | 0.3395 |
| 6.0000 | Raw | high_MASK_gap | 118.0000 | 0.5651 | 0.4489 | 0.1162 | 0.4083 | 0.2846 | 0.2291 | 0.3430 |
| 6.0000 | MASK | all | 120.0000 | 0.5738 | 0.5967 | -0.0229 | 0.0604 | -0.3791 | -0.5631 | -0.2101 |
| 6.0000 | MASK | low_MASK_gap | 60.0000 | 0.5587 | 0.5837 | -0.0249 | 0.0712 | -0.3504 | -0.7204 | -0.0644 |
| 6.0000 | MASK | high_MASK_gap | 118.0000 | 0.5792 | 0.5983 | -0.0191 | 0.0561 | -0.3404 | -0.5680 | -0.1303 |
| 6.0000 | Interp-0.5 | all | 120.0000 | 0.5795 | 0.5884 | -0.0090 | 0.0934 | -0.0960 | -0.2142 | 0.0198 |
| 6.0000 | Interp-0.5 | low_MASK_gap | 60.0000 | 0.5658 | 0.5797 | -0.0139 | 0.1053 | -0.1318 | -0.3506 | 0.0793 |
| 6.0000 | Interp-0.5 | high_MASK_gap | 118.0000 | 0.5852 | 0.5897 | -0.0045 | 0.0904 | -0.0494 | -0.1754 | 0.0896 |
| 6.0000 | Interp-0.25 | all | 120.0000 | 0.5750 | 0.5969 | -0.0219 | 0.0625 | -0.3501 | -0.5283 | -0.1909 |
| 6.0000 | Interp-0.25 | low_MASK_gap | 60.0000 | 0.5608 | 0.5852 | -0.0244 | 0.0740 | -0.3293 | -0.6707 | -0.0589 |
| 6.0000 | Interp-0.25 | high_MASK_gap | 118.0000 | 0.5801 | 0.5981 | -0.0180 | 0.0584 | -0.3078 | -0.5234 | -0.1077 |
| 6.0000 | Drop-0.3 | all | 120.0000 | 0.5595 | 0.4526 | 0.1069 | 0.3833 | 0.2790 | 0.2289 | 0.3291 |
| 6.0000 | Drop-0.3 | low_MASK_gap | 60.0000 | 0.5382 | 0.4439 | 0.0943 | 0.3778 | 0.2496 | 0.1499 | 0.3521 |
| 6.0000 | Drop-0.3 | high_MASK_gap | 118.0000 | 0.5634 | 0.4537 | 0.1097 | 0.3871 | 0.2834 | 0.2294 | 0.3431 |
| 6.0000 | Random-Matched | all | 120.0000 | 0.3347 | 0.3287 | 0.0060 | 0.0071 | 0.8424 | -4.6218 | 4.5215 |
| 6.0000 | Random-Matched | low_MASK_gap | 60.0000 | 0.3225 | 0.3205 | 0.0020 | 0.0071 | 0.2734 | -5.6069 | 5.7170 |
| 6.0000 | Random-Matched | high_MASK_gap | 118.0000 | 0.3374 | 0.3314 | 0.0061 | 0.0077 | 0.7818 | -3.7916 | 6.1384 |
| 6.0000 | Inv-MaskPrior | all | 120.0000 | 0.3105 | 0.3208 | -0.0103 | 0.0336 | -0.3060 | -0.9348 | 0.0939 |
| 6.0000 | Inv-MaskPrior | low_MASK_gap | 60.0000 | 0.2882 | 0.3096 | -0.0214 | 0.0428 | -0.4998 | -2.9238 | 0.4005 |
| 6.0000 | Inv-MaskPrior | high_MASK_gap | 118.0000 | 0.3249 | 0.3310 | -0.0062 | 0.0286 | -0.2155 | -1.3451 | 0.3229 |
| 6.0000 | Inv-Unigram | all | 120.0000 | 0.3726 | 0.3888 | -0.0162 | -0.0016 | 10.0913 | -29.3776 | 21.8359 |
| 6.0000 | Inv-Unigram | low_MASK_gap | 60.0000 | 0.3781 | 0.4017 | -0.0236 | 0.0030 | -7.9083 | -22.1253 | 19.1159 |
| 6.0000 | Inv-Unigram | high_MASK_gap | 118.0000 | 0.3792 | 0.3873 | -0.0081 | 0.0018 | -4.5048 | -8.4976 | 12.2446 |
| 6.0000 | Inv-OtherOnly | all | 120.0000 | 0.2633 | 0.2649 | -0.0016 | 0.0321 | -0.0511 | -0.5018 | 0.3167 |
| 6.0000 | Inv-OtherOnly | low_MASK_gap | 60.0000 | 0.2358 | 0.2286 | 0.0072 | 0.0126 | 0.5716 | -5.4232 | 9.2898 |
| 6.0000 | Inv-OtherOnly | high_MASK_gap | 118.0000 | 0.2762 | 0.2745 | 0.0017 | 0.0370 | 0.0459 | -0.3142 | 0.4477 |
| 6.0000 | Inv-Simplex | all | 120.0000 | 0.5718 | 0.5932 | -0.0214 | 0.0617 | -0.3471 | -0.5144 | -0.1899 |
| 6.0000 | Inv-Simplex | low_MASK_gap | 60.0000 | 0.5597 | 0.5822 | -0.0225 | 0.0747 | -0.3014 | -0.6218 | -0.0243 |
| 6.0000 | Inv-Simplex | high_MASK_gap | 118.0000 | 0.5762 | 0.5945 | -0.0183 | 0.0572 | -0.3198 | -0.5361 | -0.1165 |
| 6.0000 | Inv-FromRaw | all | 120.0000 | 0.3254 | 0.3453 | -0.0199 | 0.0881 | -0.2262 | -0.3747 | -0.0891 |
| 6.0000 | Inv-FromRaw | low_MASK_gap | 60.0000 | 0.3134 | 0.3223 | -0.0089 | 0.0638 | -0.1393 | -0.4937 | 0.2599 |
| 6.0000 | Inv-FromRaw | high_MASK_gap | 118.0000 | 0.3298 | 0.3495 | -0.0197 | 0.0963 | -0.2046 | -0.3670 | -0.0531 |
| 6.0000 | FisherTopK_k256 | all | 120.0000 | 0.5761 | 0.4632 | 0.1129 | 0.4521 | 0.2498 | 0.1975 | 0.2984 |
| 6.0000 | FisherTopK_k256 | low_MASK_gap | 60.0000 | 0.5524 | 0.4666 | 0.0858 | 0.4465 | 0.1921 | 0.1005 | 0.2837 |
| 6.0000 | FisherTopK_k256 | high_MASK_gap | 118.0000 | 0.5783 | 0.4600 | 0.1183 | 0.4540 | 0.2605 | 0.2067 | 0.3174 |
| 8.0000 | Raw | all | 120.0000 | 0.5194 | 0.4644 | 0.0549 | 0.3372 | 0.1630 | 0.1039 | 0.2206 |
| 8.0000 | Raw | low_MASK_gap | 60.0000 | 0.4993 | 0.4619 | 0.0375 | 0.3377 | 0.1109 | -0.0107 | 0.2352 |
| 8.0000 | Raw | high_MASK_gap | 118.0000 | 0.5234 | 0.4645 | 0.0589 | 0.3433 | 0.1716 | 0.1128 | 0.2354 |
| 8.0000 | MASK | all | 120.0000 | 0.5520 | 0.5778 | -0.0258 | 0.0660 | -0.3912 | -0.5770 | -0.2087 |
| 8.0000 | MASK | low_MASK_gap | 60.0000 | 0.5319 | 0.5612 | -0.0293 | 0.0778 | -0.3773 | -0.7216 | -0.0273 |
| 8.0000 | MASK | high_MASK_gap | 118.0000 | 0.5586 | 0.5816 | -0.0230 | 0.0624 | -0.3681 | -0.5737 | -0.1551 |
| 8.0000 | Interp-0.5 | all | 120.0000 | 0.5633 | 0.5861 | -0.0228 | 0.0776 | -0.2941 | -0.4531 | -0.1409 |
| 8.0000 | Interp-0.5 | low_MASK_gap | 60.0000 | 0.5444 | 0.5723 | -0.0279 | 0.0898 | -0.3109 | -0.5936 | -0.0010 |
| 8.0000 | Interp-0.5 | high_MASK_gap | 118.0000 | 0.5698 | 0.5894 | -0.0196 | 0.0758 | -0.2592 | -0.4194 | -0.0887 |
| 8.0000 | Interp-0.25 | all | 120.0000 | 0.5530 | 0.5790 | -0.0260 | 0.0673 | -0.3867 | -0.5695 | -0.2115 |
| 8.0000 | Interp-0.25 | low_MASK_gap | 60.0000 | 0.5338 | 0.5633 | -0.0295 | 0.0794 | -0.3716 | -0.6969 | -0.0250 |
| 8.0000 | Interp-0.25 | high_MASK_gap | 118.0000 | 0.5592 | 0.5824 | -0.0232 | 0.0639 | -0.3626 | -0.5604 | -0.1552 |
| 8.0000 | Drop-0.3 | all | 120.0000 | 0.5202 | 0.4685 | 0.0517 | 0.3241 | 0.1594 | 0.1021 | 0.2183 |
| 8.0000 | Drop-0.3 | low_MASK_gap | 60.0000 | 0.5009 | 0.4643 | 0.0366 | 0.3222 | 0.1135 | -0.0107 | 0.2441 |
| 8.0000 | Drop-0.3 | high_MASK_gap | 118.0000 | 0.5242 | 0.4695 | 0.0547 | 0.3303 | 0.1655 | 0.1049 | 0.2316 |
| 8.0000 | Random-Matched | all | 120.0000 | 0.3654 | 0.3591 | 0.0062 | 0.0102 | 0.6090 | -0.2547 | 2.8870 |
| 8.0000 | Random-Matched | low_MASK_gap | 60.0000 | 0.3493 | 0.3522 | -0.0029 | 0.0078 | -0.3715 | -10.6041 | 6.9899 |
| 8.0000 | Random-Matched | high_MASK_gap | 118.0000 | 0.3691 | 0.3616 | 0.0075 | 0.0097 | 0.7761 | -1.1614 | 6.5813 |
| 8.0000 | Inv-MaskPrior | all | 120.0000 | 0.3298 | 0.3510 | -0.0212 | 0.0424 | -0.5000 | -1.1239 | -0.0929 |
| 8.0000 | Inv-MaskPrior | low_MASK_gap | 60.0000 | 0.3019 | 0.3328 | -0.0309 | 0.0481 | -0.6410 | -3.0403 | 0.4620 |
| 8.0000 | Inv-MaskPrior | high_MASK_gap | 118.0000 | 0.3483 | 0.3672 | -0.0189 | 0.0371 | -0.5097 | -1.6509 | 0.0058 |
| 8.0000 | Inv-Unigram | all | 120.0000 | 0.3880 | 0.4023 | -0.0143 | -0.0030 | 4.8010 | -13.4878 | 23.3131 |
| 8.0000 | Inv-Unigram | low_MASK_gap | 60.0000 | 0.3906 | 0.4221 | -0.0315 | -0.0166 | 1.9000 | -12.6969 | 13.1115 |
| 8.0000 | Inv-Unigram | high_MASK_gap | 118.0000 | 0.3948 | 0.3993 | -0.0045 | 0.0009 | -4.8618 | -13.5950 | 14.4781 |
| 8.0000 | Inv-OtherOnly | all | 120.0000 | 0.2774 | 0.2816 | -0.0042 | 0.0370 | -0.1135 | -0.5532 | 0.2681 |
| 8.0000 | Inv-OtherOnly | low_MASK_gap | 60.0000 | 0.2500 | 0.2396 | 0.0104 | 0.0141 | 0.7398 | -6.8079 | 9.2991 |
| 8.0000 | Inv-OtherOnly | high_MASK_gap | 118.0000 | 0.2918 | 0.2926 | -0.0008 | 0.0427 | -0.0190 | -0.4126 | 0.3656 |
| 8.0000 | Inv-Simplex | all | 120.0000 | 0.5553 | 0.5801 | -0.0248 | 0.0674 | -0.3682 | -0.5368 | -0.1971 |
| 8.0000 | Inv-Simplex | low_MASK_gap | 60.0000 | 0.5357 | 0.5637 | -0.0280 | 0.0797 | -0.3513 | -0.6646 | -0.0147 |
| 8.0000 | Inv-Simplex | high_MASK_gap | 118.0000 | 0.5613 | 0.5837 | -0.0224 | 0.0640 | -0.3494 | -0.5547 | -0.1467 |
| 8.0000 | Inv-FromRaw | all | 120.0000 | 0.3523 | 0.3808 | -0.0285 | 0.0949 | -0.2998 | -0.4602 | -0.1557 |
| 8.0000 | Inv-FromRaw | low_MASK_gap | 60.0000 | 0.3363 | 0.3559 | -0.0195 | 0.0696 | -0.2808 | -0.6991 | 0.1677 |
| 8.0000 | Inv-FromRaw | high_MASK_gap | 118.0000 | 0.3553 | 0.3850 | -0.0297 | 0.1020 | -0.2916 | -0.4611 | -0.1354 |
| 8.0000 | FisherTopK_k256 | all | 120.0000 | 0.5456 | 0.4842 | 0.0614 | 0.3981 | 0.1542 | 0.0970 | 0.2101 |
| 8.0000 | FisherTopK_k256 | low_MASK_gap | 60.0000 | 0.5247 | 0.4896 | 0.0352 | 0.3919 | 0.0897 | -0.0273 | 0.2021 |
| 8.0000 | FisherTopK_k256 | high_MASK_gap | 118.0000 | 0.5499 | 0.4813 | 0.0686 | 0.4059 | 0.1691 | 0.1120 | 0.2317 |
| 10.0000 | Raw | all | 120.0000 | 0.4897 | 0.4683 | 0.0214 | 0.2755 | 0.0777 | 0.0155 | 0.1415 |
| 10.0000 | Raw | low_MASK_gap | 60.0000 | 0.4712 | 0.4615 | 0.0097 | 0.2796 | 0.0346 | -0.1024 | 0.1678 |
| 10.0000 | Raw | high_MASK_gap | 118.0000 | 0.4943 | 0.4696 | 0.0247 | 0.2812 | 0.0878 | 0.0174 | 0.1520 |
| 10.0000 | MASK | all | 120.0000 | 0.6065 | 0.6338 | -0.0273 | 0.0780 | -0.3503 | -0.5223 | -0.1910 |
| 10.0000 | MASK | low_MASK_gap | 60.0000 | 0.5953 | 0.6253 | -0.0300 | 0.0870 | -0.3449 | -0.6425 | -0.0460 |
| 10.0000 | MASK | high_MASK_gap | 118.0000 | 0.6117 | 0.6375 | -0.0258 | 0.0763 | -0.3380 | -0.5239 | -0.1697 |
| 10.0000 | Interp-0.5 | all | 120.0000 | 0.6078 | 0.6344 | -0.0266 | 0.0847 | -0.3141 | -0.4655 | -0.1738 |
| 10.0000 | Interp-0.5 | low_MASK_gap | 60.0000 | 0.5967 | 0.6260 | -0.0293 | 0.0931 | -0.3141 | -0.5934 | -0.0225 |
| 10.0000 | Interp-0.5 | high_MASK_gap | 118.0000 | 0.6122 | 0.6381 | -0.0259 | 0.0834 | -0.3112 | -0.4810 | -0.1533 |
| 10.0000 | Interp-0.25 | all | 120.0000 | 0.6050 | 0.6327 | -0.0278 | 0.0795 | -0.3493 | -0.5193 | -0.1950 |
| 10.0000 | Interp-0.25 | low_MASK_gap | 60.0000 | 0.5943 | 0.6242 | -0.0300 | 0.0884 | -0.3389 | -0.6334 | -0.0394 |
| 10.0000 | Interp-0.25 | high_MASK_gap | 118.0000 | 0.6098 | 0.6362 | -0.0264 | 0.0779 | -0.3389 | -0.5225 | -0.1723 |
| 10.0000 | Drop-0.3 | all | 120.0000 | 0.4940 | 0.4747 | 0.0193 | 0.2679 | 0.0721 | 0.0115 | 0.1363 |
| 10.0000 | Drop-0.3 | low_MASK_gap | 60.0000 | 0.4754 | 0.4677 | 0.0077 | 0.2688 | 0.0285 | -0.1129 | 0.1660 |
| 10.0000 | Drop-0.3 | high_MASK_gap | 118.0000 | 0.4989 | 0.4767 | 0.0222 | 0.2735 | 0.0810 | 0.0080 | 0.1477 |
| 10.0000 | Random-Matched | all | 120.0000 | 0.3984 | 0.3942 | 0.0042 | 0.0115 | 0.3635 | -1.4014 | 2.1775 |
| 10.0000 | Random-Matched | low_MASK_gap | 60.0000 | 0.3782 | 0.3848 | -0.0066 | 0.0137 | -0.4794 | -4.6120 | 5.0348 |
| 10.0000 | Random-Matched | high_MASK_gap | 118.0000 | 0.4033 | 0.3978 | 0.0055 | 0.0091 | 0.6079 | -7.2330 | 5.7815 |
| 10.0000 | Inv-MaskPrior | all | 120.0000 | 0.3791 | 0.4009 | -0.0218 | 0.0565 | -0.3857 | -0.9290 | -0.0273 |
| 10.0000 | Inv-MaskPrior | low_MASK_gap | 60.0000 | 0.3543 | 0.3806 | -0.0263 | 0.0607 | -0.4329 | -2.6851 | 0.6131 |
| 10.0000 | Inv-MaskPrior | high_MASK_gap | 118.0000 | 0.4012 | 0.4197 | -0.0185 | 0.0520 | -0.3565 | -1.1943 | 0.0749 |
| 10.0000 | Inv-Unigram | all | 120.0000 | 0.4170 | 0.4321 | -0.0150 | -0.0068 | 2.1992 | -15.2793 | 13.0744 |
| 10.0000 | Inv-Unigram | low_MASK_gap | 60.0000 | 0.4201 | 0.4494 | -0.0293 | -0.0394 | 0.7444 | -2.4489 | 5.9117 |
| 10.0000 | Inv-Unigram | high_MASK_gap | 118.0000 | 0.4258 | 0.4289 | -0.0031 | 0.0056 | -0.5577 | -8.3122 | 16.5853 |
| 10.0000 | Inv-OtherOnly | all | 120.0000 | 0.2974 | 0.3043 | -0.0070 | 0.0369 | -0.1889 | -0.8517 | 0.2574 |
| 10.0000 | Inv-OtherOnly | low_MASK_gap | 60.0000 | 0.2616 | 0.2476 | 0.0140 | 0.0032 | 4.3170 | -24.7746 | 15.1201 |
| 10.0000 | Inv-OtherOnly | high_MASK_gap | 118.0000 | 0.3180 | 0.3179 | 0.0001 | 0.0421 | 0.0033 | -0.4753 | 0.5080 |
| 10.0000 | Inv-Simplex | all | 120.0000 | 0.6039 | 0.6308 | -0.0269 | 0.0794 | -0.3387 | -0.5018 | -0.1874 |
| 10.0000 | Inv-Simplex | low_MASK_gap | 60.0000 | 0.5933 | 0.6221 | -0.0288 | 0.0883 | -0.3263 | -0.6238 | -0.0251 |
| 10.0000 | Inv-Simplex | high_MASK_gap | 118.0000 | 0.6086 | 0.6341 | -0.0254 | 0.0778 | -0.3270 | -0.5115 | -0.1621 |
| 10.0000 | Inv-FromRaw | all | 120.0000 | 0.3920 | 0.4231 | -0.0311 | 0.0970 | -0.3205 | -0.4676 | -0.1587 |
| 10.0000 | Inv-FromRaw | low_MASK_gap | 60.0000 | 0.3832 | 0.4000 | -0.0167 | 0.0779 | -0.2146 | -0.6160 | 0.2634 |
| 10.0000 | Inv-FromRaw | high_MASK_gap | 118.0000 | 0.3926 | 0.4264 | -0.0338 | 0.1025 | -0.3296 | -0.5143 | -0.1502 |
| 10.0000 | FisherTopK_k256 | all | 120.0000 | 0.5126 | 0.4751 | 0.0375 | 0.3529 | 0.1061 | 0.0506 | 0.1671 |
| 10.0000 | FisherTopK_k256 | low_MASK_gap | 60.0000 | 0.4967 | 0.4715 | 0.0252 | 0.3496 | 0.0721 | -0.0447 | 0.1905 |
| 10.0000 | FisherTopK_k256 | high_MASK_gap | 118.0000 | 0.5143 | 0.4730 | 0.0413 | 0.3605 | 0.1146 | 0.0523 | 0.1726 |
| 12.0000 | Raw | all | 120.0000 | 0.4667 | 0.4450 | 0.0217 | 0.2636 | 0.0825 | 0.0226 | 0.1428 |
| 12.0000 | Raw | low_MASK_gap | 60.0000 | 0.4568 | 0.4370 | 0.0198 | 0.2680 | 0.0739 | -0.0452 | 0.1984 |
| 12.0000 | Raw | high_MASK_gap | 118.0000 | 0.4686 | 0.4445 | 0.0242 | 0.2674 | 0.0903 | 0.0231 | 0.1528 |
| 12.0000 | MASK | all | 120.0000 | 0.4872 | 0.5211 | -0.0338 | 0.1094 | -0.3094 | -0.4487 | -0.1821 |
| 12.0000 | MASK | low_MASK_gap | 60.0000 | 0.4807 | 0.5154 | -0.0346 | 0.1241 | -0.2791 | -0.4755 | -0.0648 |
| 12.0000 | MASK | high_MASK_gap | 118.0000 | 0.4911 | 0.5243 | -0.0332 | 0.1056 | -0.3142 | -0.4619 | -0.1855 |
| 12.0000 | Interp-0.5 | all | 120.0000 | 0.4874 | 0.5216 | -0.0341 | 0.1195 | -0.2856 | -0.4111 | -0.1710 |
| 12.0000 | Interp-0.5 | low_MASK_gap | 60.0000 | 0.4816 | 0.5163 | -0.0347 | 0.1340 | -0.2591 | -0.4489 | -0.0437 |
| 12.0000 | Interp-0.5 | high_MASK_gap | 118.0000 | 0.4900 | 0.5247 | -0.0346 | 0.1156 | -0.2995 | -0.4395 | -0.1801 |
| 12.0000 | Interp-0.25 | all | 120.0000 | 0.4843 | 0.5186 | -0.0344 | 0.1116 | -0.3078 | -0.4480 | -0.1846 |
| 12.0000 | Interp-0.25 | low_MASK_gap | 60.0000 | 0.4784 | 0.5128 | -0.0343 | 0.1265 | -0.2714 | -0.4680 | -0.0575 |
| 12.0000 | Interp-0.25 | high_MASK_gap | 118.0000 | 0.4879 | 0.5219 | -0.0340 | 0.1077 | -0.3155 | -0.4664 | -0.1863 |
| 12.0000 | Drop-0.3 | all | 120.0000 | 0.4677 | 0.4480 | 0.0198 | 0.2592 | 0.0762 | 0.0161 | 0.1358 |
| 12.0000 | Drop-0.3 | low_MASK_gap | 60.0000 | 0.4578 | 0.4403 | 0.0175 | 0.2608 | 0.0670 | -0.0586 | 0.2015 |
| 12.0000 | Drop-0.3 | high_MASK_gap | 118.0000 | 0.4699 | 0.4482 | 0.0217 | 0.2632 | 0.0825 | 0.0119 | 0.1480 |
| 12.0000 | Random-Matched | all | 120.0000 | 0.3922 | 0.3933 | -0.0011 | 0.0211 | -0.0527 | -0.6043 | 0.3461 |
| 12.0000 | Random-Matched | low_MASK_gap | 60.0000 | 0.3787 | 0.3823 | -0.0036 | 0.0263 | -0.1363 | -0.9903 | 0.8919 |
| 12.0000 | Random-Matched | high_MASK_gap | 118.0000 | 0.3956 | 0.3974 | -0.0018 | 0.0184 | -0.0987 | -0.9333 | 0.4600 |
| 12.0000 | Inv-MaskPrior | all | 120.0000 | 0.3326 | 0.3579 | -0.0252 | 0.0814 | -0.3102 | -0.6004 | -0.0708 |
| 12.0000 | Inv-MaskPrior | low_MASK_gap | 60.0000 | 0.3130 | 0.3464 | -0.0335 | 0.0854 | -0.3919 | -1.0341 | 0.0480 |
| 12.0000 | Inv-MaskPrior | high_MASK_gap | 118.0000 | 0.3489 | 0.3713 | -0.0224 | 0.0800 | -0.2802 | -0.5868 | -0.0186 |
| 12.0000 | Inv-Unigram | all | 120.0000 | 0.3887 | 0.3906 | -0.0019 | -0.0043 | 0.4430 | -9.3139 | 13.0668 |
| 12.0000 | Inv-Unigram | low_MASK_gap | 60.0000 | 0.3782 | 0.4110 | -0.0328 | -0.0433 | 0.7577 | -1.9709 | 4.1301 |
| 12.0000 | Inv-Unigram | high_MASK_gap | 118.0000 | 0.3965 | 0.3922 | 0.0042 | 0.0158 | 0.2671 | -4.4477 | 5.4319 |
| 12.0000 | Inv-OtherOnly | all | 120.0000 | 0.2847 | 0.2950 | -0.0103 | 0.0488 | -0.2116 | -0.5435 | 0.0852 |
| 12.0000 | Inv-OtherOnly | low_MASK_gap | 60.0000 | 0.2615 | 0.2533 | 0.0082 | 0.0163 | 0.5025 | -5.3504 | 11.9277 |
| 12.0000 | Inv-OtherOnly | high_MASK_gap | 118.0000 | 0.2985 | 0.3040 | -0.0054 | 0.0556 | -0.0976 | -0.4245 | 0.1892 |
| 12.0000 | Inv-Simplex | all | 120.0000 | 0.4805 | 0.5145 | -0.0340 | 0.1120 | -0.3034 | -0.4412 | -0.1823 |
| 12.0000 | Inv-Simplex | low_MASK_gap | 60.0000 | 0.4751 | 0.5098 | -0.0348 | 0.1263 | -0.2756 | -0.4761 | -0.0594 |
| 12.0000 | Inv-Simplex | high_MASK_gap | 118.0000 | 0.4838 | 0.5171 | -0.0332 | 0.1080 | -0.3079 | -0.4591 | -0.1798 |
| 12.0000 | Inv-FromRaw | all | 120.0000 | 0.3441 | 0.3777 | -0.0336 | 0.1132 | -0.2966 | -0.4215 | -0.1580 |
| 12.0000 | Inv-FromRaw | low_MASK_gap | 60.0000 | 0.3397 | 0.3656 | -0.0259 | 0.1092 | -0.2374 | -0.5620 | 0.0692 |
| 12.0000 | Inv-FromRaw | high_MASK_gap | 118.0000 | 0.3429 | 0.3793 | -0.0364 | 0.1151 | -0.3161 | -0.4796 | -0.1846 |

## Table3: human-judged meaning

SWORDS binary good>0.5 vs bad=0; target-macro good/bad ranking with ties0.5; target-macro Spearman uses the selected continuous scores. At most2 good+2 bad candidates per150 targets permits at most600 direct source–substitution pairs: the prompt’s1500+ estimate is incompatible with these caps, so no additional pairs were manufactured. MASK same-frame similarity is exactly1. SCWS retains ALL eligible single-piece same-word pairs; remaining pairs are rating-stratified different words. Inflation matches each same-word pair to20 nearest-rated different-word pairs.

| layer | arm | stratum | scored_candidates | AUROC | paired_rank_accuracy | Spearman_target_mean | Spearman_target_SE |
|---|---|---|---|---|---|---|---|
| 0.0000 | Raw | all | 550.0000 | 0.8518 | 0.9000 | 0.7097 | 0.0314 |
| 0.0000 | Raw | low_MASK_gap | 268.0000 | 0.8439 | 0.8967 | 0.7059 | 0.0453 |
| 0.0000 | Raw | high_MASK_gap | 282.0000 | 0.8591 | 0.9033 | 0.7135 | 0.0437 |
| 0.0000 | MASK | all | 550.0000 | 0.5000 | 0.5000 | nan | nan |
| 0.0000 | MASK | low_MASK_gap | 268.0000 | 0.5000 | 0.5000 | nan | nan |
| 0.0000 | MASK | high_MASK_gap | 282.0000 | 0.5000 | 0.5000 | nan | nan |
| 0.0000 | Interp-0.5 | all | 550.0000 | 0.8190 | 0.8800 | 0.6734 | 0.0322 |
| 0.0000 | Interp-0.5 | low_MASK_gap | 268.0000 | 0.8061 | 0.8567 | 0.6344 | 0.0518 |
| 0.0000 | Interp-0.5 | high_MASK_gap | 282.0000 | 0.8318 | 0.9033 | 0.7124 | 0.0381 |
| 0.0000 | Interp-0.25 | all | 550.0000 | 0.7827 | 0.8350 | 0.6043 | 0.0377 |
| 0.0000 | Interp-0.25 | low_MASK_gap | 268.0000 | 0.7688 | 0.8133 | 0.5643 | 0.0569 |
| 0.0000 | Interp-0.25 | high_MASK_gap | 282.0000 | 0.7966 | 0.8567 | 0.6443 | 0.0495 |
| 0.0000 | Drop-0.3 | all | 550.0000 | 0.8434 | 0.8933 | 0.6950 | 0.0326 |
| 0.0000 | Drop-0.3 | low_MASK_gap | 268.0000 | 0.8416 | 0.8867 | 0.6792 | 0.0455 |
| 0.0000 | Drop-0.3 | high_MASK_gap | 282.0000 | 0.8439 | 0.9000 | 0.7108 | 0.0471 |
| 0.0000 | Random-Matched | all | 550.0000 | 0.4746 | 0.4650 | -0.0736 | 0.0501 |
| 0.0000 | Random-Matched | low_MASK_gap | 268.0000 | 0.4748 | 0.4833 | -0.0225 | 0.0762 |
| 0.0000 | Random-Matched | high_MASK_gap | 282.0000 | 0.4697 | 0.4467 | -0.1246 | 0.0651 |
| 0.0000 | Inv-MaskPrior | all | 550.0000 | 0.5866 | 0.6267 | 0.2233 | 0.0537 |
| 0.0000 | Inv-MaskPrior | low_MASK_gap | 268.0000 | 0.5577 | 0.6000 | 0.1765 | 0.0826 |
| 0.0000 | Inv-MaskPrior | high_MASK_gap | 282.0000 | 0.6142 | 0.6533 | 0.2701 | 0.0687 |
| 0.0000 | Inv-Unigram | all | 550.0000 | 0.5077 | 0.4700 | -0.0625 | 0.0503 |
| 0.0000 | Inv-Unigram | low_MASK_gap | 268.0000 | 0.5278 | 0.4700 | -0.0710 | 0.0743 |
| 0.0000 | Inv-Unigram | high_MASK_gap | 282.0000 | 0.4871 | 0.4700 | -0.0541 | 0.0685 |
| 0.0000 | Inv-OtherOnly | all | 550.0000 | 0.6237 | 0.6800 | 0.3001 | 0.0460 |
| 0.0000 | Inv-OtherOnly | low_MASK_gap | 268.0000 | 0.5840 | 0.6600 | 0.2663 | 0.0626 |
| 0.0000 | Inv-OtherOnly | high_MASK_gap | 282.0000 | 0.6608 | 0.7000 | 0.3340 | 0.0675 |
| 0.0000 | Inv-Simplex | all | 550.0000 | 0.6036 | 0.6400 | 0.2473 | 0.0495 |
| 0.0000 | Inv-Simplex | low_MASK_gap | 268.0000 | 0.6041 | 0.6233 | 0.2142 | 0.0734 |
| 0.0000 | Inv-Simplex | high_MASK_gap | 282.0000 | 0.6067 | 0.6567 | 0.2804 | 0.0668 |
| 0.0000 | Inv-FromRaw | all | 550.0000 | 0.6913 | 0.7200 | 0.3779 | 0.0454 |
| 0.0000 | Inv-FromRaw | low_MASK_gap | 268.0000 | 0.7078 | 0.7667 | 0.4575 | 0.0608 |
| 0.0000 | Inv-FromRaw | high_MASK_gap | 282.0000 | 0.6729 | 0.6733 | 0.2983 | 0.0664 |
| 2.0000 | Raw | all | 550.0000 | 0.8909 | 0.9233 | 0.7459 | 0.0271 |
| 2.0000 | Raw | low_MASK_gap | 268.0000 | 0.8780 | 0.9267 | 0.7525 | 0.0341 |
| 2.0000 | Raw | high_MASK_gap | 282.0000 | 0.9040 | 0.9200 | 0.7392 | 0.0423 |
| 2.0000 | MASK | all | 550.0000 | 0.5000 | 0.5000 | nan | nan |
| 2.0000 | MASK | low_MASK_gap | 268.0000 | 0.5000 | 0.5000 | nan | nan |
| 2.0000 | MASK | high_MASK_gap | 282.0000 | 0.5000 | 0.5000 | nan | nan |
| 2.0000 | Interp-0.5 | all | 550.0000 | 0.8033 | 0.8917 | 0.7006 | 0.0307 |
| 2.0000 | Interp-0.5 | low_MASK_gap | 268.0000 | 0.7885 | 0.8967 | 0.7097 | 0.0399 |
| 2.0000 | Interp-0.5 | high_MASK_gap | 282.0000 | 0.8173 | 0.8867 | 0.6915 | 0.0470 |
| 2.0000 | Interp-0.25 | all | 550.0000 | 0.7796 | 0.8767 | 0.6684 | 0.0322 |
| 2.0000 | Interp-0.25 | low_MASK_gap | 268.0000 | 0.7650 | 0.8633 | 0.6467 | 0.0486 |
| 2.0000 | Interp-0.25 | high_MASK_gap | 282.0000 | 0.7954 | 0.8900 | 0.6900 | 0.0426 |
| 2.0000 | Drop-0.3 | all | 550.0000 | 0.8830 | 0.9100 | 0.7187 | 0.0300 |
| 2.0000 | Drop-0.3 | low_MASK_gap | 268.0000 | 0.8778 | 0.9100 | 0.7150 | 0.0416 |
| 2.0000 | Drop-0.3 | high_MASK_gap | 282.0000 | 0.8883 | 0.9100 | 0.7223 | 0.0434 |
| 2.0000 | Random-Matched | all | 550.0000 | 0.4886 | 0.4767 | -0.0502 | 0.0494 |
| 2.0000 | Random-Matched | low_MASK_gap | 268.0000 | 0.4827 | 0.4633 | -0.0762 | 0.0735 |
| 2.0000 | Random-Matched | high_MASK_gap | 282.0000 | 0.4896 | 0.4900 | -0.0243 | 0.0664 |
| 2.0000 | Inv-MaskPrior | all | 550.0000 | 0.5513 | 0.5917 | 0.1455 | 0.0519 |
| 2.0000 | Inv-MaskPrior | low_MASK_gap | 268.0000 | 0.5301 | 0.5667 | 0.0936 | 0.0758 |
| 2.0000 | Inv-MaskPrior | high_MASK_gap | 282.0000 | 0.5702 | 0.6167 | 0.1975 | 0.0710 |
| 2.0000 | Inv-Unigram | all | 550.0000 | 0.5107 | 0.5167 | 0.0165 | 0.0536 |
| 2.0000 | Inv-Unigram | low_MASK_gap | 268.0000 | 0.5093 | 0.4967 | -0.0274 | 0.0786 |
| 2.0000 | Inv-Unigram | high_MASK_gap | 282.0000 | 0.5151 | 0.5367 | 0.0603 | 0.0730 |
| 2.0000 | Inv-OtherOnly | all | 550.0000 | 0.6219 | 0.6717 | 0.2969 | 0.0431 |
| 2.0000 | Inv-OtherOnly | low_MASK_gap | 268.0000 | 0.5795 | 0.6533 | 0.2575 | 0.0640 |
| 2.0000 | Inv-OtherOnly | high_MASK_gap | 282.0000 | 0.6616 | 0.6900 | 0.3363 | 0.0579 |
| 2.0000 | Inv-Simplex | all | 550.0000 | 0.5966 | 0.6267 | 0.2140 | 0.0499 |
| 2.0000 | Inv-Simplex | low_MASK_gap | 268.0000 | 0.6049 | 0.6133 | 0.1907 | 0.0729 |
| 2.0000 | Inv-Simplex | high_MASK_gap | 282.0000 | 0.5928 | 0.6400 | 0.2373 | 0.0685 |
| 2.0000 | Inv-FromRaw | all | 550.0000 | 0.6767 | 0.6650 | 0.2658 | 0.0517 |
| 2.0000 | Inv-FromRaw | low_MASK_gap | 268.0000 | 0.7110 | 0.6967 | 0.3234 | 0.0703 |
| 2.0000 | Inv-FromRaw | high_MASK_gap | 282.0000 | 0.6438 | 0.6333 | 0.2081 | 0.0757 |
| 4.0000 | Raw | all | 550.0000 | 0.9141 | 0.9333 | 0.7596 | 0.0285 |
| 4.0000 | Raw | low_MASK_gap | 268.0000 | 0.9133 | 0.9367 | 0.7670 | 0.0400 |
| 4.0000 | Raw | high_MASK_gap | 282.0000 | 0.9156 | 0.9300 | 0.7521 | 0.0409 |
| 4.0000 | MASK | all | 550.0000 | 0.5000 | 0.5000 | nan | nan |
| 4.0000 | MASK | low_MASK_gap | 268.0000 | 0.5000 | 0.5000 | nan | nan |
| 4.0000 | MASK | high_MASK_gap | 282.0000 | 0.5000 | 0.5000 | nan | nan |
| 4.0000 | Interp-0.5 | all | 550.0000 | 0.7581 | 0.8917 | 0.6916 | 0.0310 |
| 4.0000 | Interp-0.5 | low_MASK_gap | 268.0000 | 0.7536 | 0.9000 | 0.7056 | 0.0438 |
| 4.0000 | Interp-0.5 | high_MASK_gap | 282.0000 | 0.7610 | 0.8833 | 0.6777 | 0.0440 |
| 4.0000 | Interp-0.25 | all | 550.0000 | 0.7758 | 0.8900 | 0.6923 | 0.0291 |
| 4.0000 | Interp-0.25 | low_MASK_gap | 268.0000 | 0.7830 | 0.8833 | 0.6803 | 0.0433 |
| 4.0000 | Interp-0.25 | high_MASK_gap | 282.0000 | 0.7667 | 0.8967 | 0.7043 | 0.0391 |
| 4.0000 | Drop-0.3 | all | 550.0000 | 0.9026 | 0.9300 | 0.7520 | 0.0284 |
| 4.0000 | Drop-0.3 | low_MASK_gap | 268.0000 | 0.9068 | 0.9367 | 0.7586 | 0.0405 |
| 4.0000 | Drop-0.3 | high_MASK_gap | 282.0000 | 0.8996 | 0.9233 | 0.7454 | 0.0401 |
| 4.0000 | Random-Matched | all | 550.0000 | 0.5137 | 0.5000 | -0.0074 | 0.0549 |
| 4.0000 | Random-Matched | low_MASK_gap | 268.0000 | 0.5065 | 0.5133 | 0.0100 | 0.0840 |
| 4.0000 | Random-Matched | high_MASK_gap | 282.0000 | 0.5172 | 0.4867 | -0.0249 | 0.0712 |
| 4.0000 | Inv-MaskPrior | all | 550.0000 | 0.5206 | 0.5600 | 0.1021 | 0.0523 |
| 4.0000 | Inv-MaskPrior | low_MASK_gap | 268.0000 | 0.5021 | 0.5467 | 0.0642 | 0.0775 |
| 4.0000 | Inv-MaskPrior | high_MASK_gap | 282.0000 | 0.5392 | 0.5733 | 0.1399 | 0.0706 |
| 4.0000 | Inv-Unigram | all | 550.0000 | 0.5209 | 0.5067 | -0.0024 | 0.0516 |
| 4.0000 | Inv-Unigram | low_MASK_gap | 268.0000 | 0.5283 | 0.5367 | 0.0368 | 0.0745 |
| 4.0000 | Inv-Unigram | high_MASK_gap | 282.0000 | 0.5166 | 0.4767 | -0.0417 | 0.0715 |
| 4.0000 | Inv-OtherOnly | all | 550.0000 | 0.6001 | 0.6550 | 0.2792 | 0.0461 |
| 4.0000 | Inv-OtherOnly | low_MASK_gap | 268.0000 | 0.5391 | 0.6067 | 0.1905 | 0.0690 |
| 4.0000 | Inv-OtherOnly | high_MASK_gap | 282.0000 | 0.6598 | 0.7033 | 0.3678 | 0.0598 |
| 4.0000 | Inv-Simplex | all | 550.0000 | 0.5927 | 0.6292 | 0.2221 | 0.0495 |
| 4.0000 | Inv-Simplex | low_MASK_gap | 268.0000 | 0.6047 | 0.6100 | 0.1877 | 0.0724 |
| 4.0000 | Inv-Simplex | high_MASK_gap | 282.0000 | 0.5869 | 0.6483 | 0.2566 | 0.0677 |
| 4.0000 | Inv-FromRaw | all | 550.0000 | 0.6455 | 0.6550 | 0.2559 | 0.0510 |
| 4.0000 | Inv-FromRaw | low_MASK_gap | 268.0000 | 0.6683 | 0.7000 | 0.3188 | 0.0724 |
| 4.0000 | Inv-FromRaw | high_MASK_gap | 282.0000 | 0.6248 | 0.6100 | 0.1929 | 0.0716 |
| 6.0000 | Raw | all | 550.0000 | 0.9184 | 0.9483 | 0.7864 | 0.0249 |
| 6.0000 | Raw | low_MASK_gap | 268.0000 | 0.9198 | 0.9600 | 0.8017 | 0.0368 |
| 6.0000 | Raw | high_MASK_gap | 282.0000 | 0.9175 | 0.9367 | 0.7710 | 0.0338 |
| 6.0000 | MASK | all | 550.0000 | 0.5000 | 0.5000 | nan | nan |
| 6.0000 | MASK | low_MASK_gap | 268.0000 | 0.5000 | 0.5000 | nan | nan |
| 6.0000 | MASK | high_MASK_gap | 282.0000 | 0.5000 | 0.5000 | nan | nan |
| 6.0000 | Interp-0.5 | all | 550.0000 | 0.6884 | 0.8783 | 0.6622 | 0.0328 |
| 6.0000 | Interp-0.5 | low_MASK_gap | 268.0000 | 0.6939 | 0.8800 | 0.6625 | 0.0508 |
| 6.0000 | Interp-0.5 | high_MASK_gap | 282.0000 | 0.6840 | 0.8767 | 0.6619 | 0.0417 |
| 6.0000 | Interp-0.25 | all | 550.0000 | 0.7442 | 0.8683 | 0.6435 | 0.0338 |
| 6.0000 | Interp-0.25 | low_MASK_gap | 268.0000 | 0.7501 | 0.8867 | 0.6860 | 0.0417 |
| 6.0000 | Interp-0.25 | high_MASK_gap | 282.0000 | 0.7370 | 0.8500 | 0.6011 | 0.0531 |
| 6.0000 | Drop-0.3 | all | 550.0000 | 0.9088 | 0.9283 | 0.7505 | 0.0276 |
| 6.0000 | Drop-0.3 | low_MASK_gap | 268.0000 | 0.9100 | 0.9200 | 0.7295 | 0.0437 |
| 6.0000 | Drop-0.3 | high_MASK_gap | 282.0000 | 0.9086 | 0.9367 | 0.7714 | 0.0338 |
| 6.0000 | Random-Matched | all | 550.0000 | 0.5050 | 0.5033 | -0.0050 | 0.0555 |
| 6.0000 | Random-Matched | low_MASK_gap | 268.0000 | 0.4809 | 0.4967 | -0.0171 | 0.0824 |
| 6.0000 | Random-Matched | high_MASK_gap | 282.0000 | 0.5205 | 0.5100 | 0.0071 | 0.0749 |
| 6.0000 | Inv-MaskPrior | all | 550.0000 | 0.5016 | 0.5283 | 0.0547 | 0.0521 |
| 6.0000 | Inv-MaskPrior | low_MASK_gap | 268.0000 | 0.4909 | 0.5167 | 0.0168 | 0.0767 |
| 6.0000 | Inv-MaskPrior | high_MASK_gap | 282.0000 | 0.5099 | 0.5400 | 0.0926 | 0.0707 |
| 6.0000 | Inv-Unigram | all | 550.0000 | 0.5117 | 0.5117 | -0.0045 | 0.0520 |
| 6.0000 | Inv-Unigram | low_MASK_gap | 268.0000 | 0.5186 | 0.5367 | 0.0421 | 0.0792 |
| 6.0000 | Inv-Unigram | high_MASK_gap | 282.0000 | 0.5065 | 0.4867 | -0.0512 | 0.0677 |
| 6.0000 | Inv-OtherOnly | all | 550.0000 | 0.5890 | 0.6217 | 0.2108 | 0.0515 |
| 6.0000 | Inv-OtherOnly | low_MASK_gap | 268.0000 | 0.5238 | 0.5733 | 0.1380 | 0.0763 |
| 6.0000 | Inv-OtherOnly | high_MASK_gap | 282.0000 | 0.6548 | 0.6700 | 0.2836 | 0.0685 |
| 6.0000 | Inv-Simplex | all | 550.0000 | 0.5919 | 0.6300 | 0.2272 | 0.0495 |
| 6.0000 | Inv-Simplex | low_MASK_gap | 268.0000 | 0.5995 | 0.6150 | 0.2006 | 0.0715 |
| 6.0000 | Inv-Simplex | high_MASK_gap | 282.0000 | 0.5890 | 0.6450 | 0.2538 | 0.0688 |
| 6.0000 | Inv-FromRaw | all | 550.0000 | 0.6179 | 0.6550 | 0.2513 | 0.0514 |
| 6.0000 | Inv-FromRaw | low_MASK_gap | 268.0000 | 0.6215 | 0.6700 | 0.2690 | 0.0724 |
| 6.0000 | Inv-FromRaw | high_MASK_gap | 282.0000 | 0.6127 | 0.6400 | 0.2337 | 0.0734 |
| 6.0000 | FisherTopK_k256 | all | 550.0000 | 0.9200 | 0.9433 | 0.7778 | 0.0239 |
| 6.0000 | FisherTopK_k256 | low_MASK_gap | 268.0000 | 0.9206 | 0.9500 | 0.7873 | 0.0333 |
| 6.0000 | FisherTopK_k256 | high_MASK_gap | 282.0000 | 0.9193 | 0.9367 | 0.7682 | 0.0346 |
| 8.0000 | Raw | all | 550.0000 | 0.8848 | 0.9450 | 0.7751 | 0.0258 |
| 8.0000 | Raw | low_MASK_gap | 268.0000 | 0.8849 | 0.9500 | 0.7834 | 0.0352 |
| 8.0000 | Raw | high_MASK_gap | 282.0000 | 0.8861 | 0.9400 | 0.7668 | 0.0379 |
| 8.0000 | MASK | all | 550.0000 | 0.5000 | 0.5000 | nan | nan |
| 8.0000 | MASK | low_MASK_gap | 268.0000 | 0.5000 | 0.5000 | nan | nan |
| 8.0000 | MASK | high_MASK_gap | 282.0000 | 0.5000 | 0.5000 | nan | nan |
| 8.0000 | Interp-0.5 | all | 550.0000 | 0.6406 | 0.8400 | 0.6017 | 0.0371 |
| 8.0000 | Interp-0.5 | low_MASK_gap | 268.0000 | 0.6383 | 0.8500 | 0.6264 | 0.0549 |
| 8.0000 | Interp-0.5 | high_MASK_gap | 282.0000 | 0.6413 | 0.8300 | 0.5769 | 0.0501 |
| 8.0000 | Interp-0.25 | all | 550.0000 | 0.7041 | 0.8367 | 0.5913 | 0.0369 |
| 8.0000 | Interp-0.25 | low_MASK_gap | 268.0000 | 0.6942 | 0.8300 | 0.5825 | 0.0559 |
| 8.0000 | Interp-0.25 | high_MASK_gap | 282.0000 | 0.7162 | 0.8433 | 0.6002 | 0.0487 |
| 8.0000 | Drop-0.3 | all | 550.0000 | 0.8739 | 0.9333 | 0.7481 | 0.0242 |
| 8.0000 | Drop-0.3 | low_MASK_gap | 268.0000 | 0.8722 | 0.9233 | 0.7305 | 0.0382 |
| 8.0000 | Drop-0.3 | high_MASK_gap | 282.0000 | 0.8762 | 0.9433 | 0.7657 | 0.0298 |
| 8.0000 | Random-Matched | all | 550.0000 | 0.5023 | 0.4867 | -0.0420 | 0.0532 |
| 8.0000 | Random-Matched | low_MASK_gap | 268.0000 | 0.4890 | 0.5000 | -0.0066 | 0.0780 |
| 8.0000 | Random-Matched | high_MASK_gap | 282.0000 | 0.5079 | 0.4733 | -0.0775 | 0.0728 |
| 8.0000 | Inv-MaskPrior | all | 550.0000 | 0.4909 | 0.5300 | 0.0536 | 0.0527 |
| 8.0000 | Inv-MaskPrior | low_MASK_gap | 268.0000 | 0.4917 | 0.5267 | 0.0371 | 0.0783 |
| 8.0000 | Inv-MaskPrior | high_MASK_gap | 282.0000 | 0.4853 | 0.5333 | 0.0700 | 0.0710 |
| 8.0000 | Inv-Unigram | all | 550.0000 | 0.5173 | 0.5083 | -0.0206 | 0.0497 |
| 8.0000 | Inv-Unigram | low_MASK_gap | 268.0000 | 0.5235 | 0.5300 | 0.0117 | 0.0752 |
| 8.0000 | Inv-Unigram | high_MASK_gap | 282.0000 | 0.5131 | 0.4867 | -0.0529 | 0.0654 |
| 8.0000 | Inv-OtherOnly | all | 550.0000 | 0.5772 | 0.5967 | 0.1725 | 0.0495 |
| 8.0000 | Inv-OtherOnly | low_MASK_gap | 268.0000 | 0.5162 | 0.5233 | 0.0556 | 0.0737 |
| 8.0000 | Inv-OtherOnly | high_MASK_gap | 282.0000 | 0.6362 | 0.6700 | 0.2895 | 0.0637 |
| 8.0000 | Inv-Simplex | all | 550.0000 | 0.5950 | 0.6367 | 0.2378 | 0.0503 |
| 8.0000 | Inv-Simplex | low_MASK_gap | 268.0000 | 0.5971 | 0.6167 | 0.2052 | 0.0732 |
| 8.0000 | Inv-Simplex | high_MASK_gap | 282.0000 | 0.5939 | 0.6567 | 0.2708 | 0.0692 |
| 8.0000 | Inv-FromRaw | all | 550.0000 | 0.5882 | 0.5817 | 0.1178 | 0.0513 |
| 8.0000 | Inv-FromRaw | low_MASK_gap | 268.0000 | 0.5874 | 0.5700 | 0.0864 | 0.0712 |
| 8.0000 | Inv-FromRaw | high_MASK_gap | 282.0000 | 0.5905 | 0.5933 | 0.1491 | 0.0741 |
| 8.0000 | FisherTopK_k256 | all | 550.0000 | 0.8990 | 0.9467 | 0.7767 | 0.0235 |
| 8.0000 | FisherTopK_k256 | low_MASK_gap | 268.0000 | 0.8998 | 0.9467 | 0.7823 | 0.0339 |
| 8.0000 | FisherTopK_k256 | high_MASK_gap | 282.0000 | 0.9001 | 0.9467 | 0.7710 | 0.0326 |
| 10.0000 | Raw | all | 550.0000 | 0.8525 | 0.9200 | 0.7352 | 0.0283 |
| 10.0000 | Raw | low_MASK_gap | 268.0000 | 0.8401 | 0.9133 | 0.7267 | 0.0426 |
| 10.0000 | Raw | high_MASK_gap | 282.0000 | 0.8680 | 0.9267 | 0.7437 | 0.0375 |
| 10.0000 | MASK | all | 550.0000 | 0.5000 | 0.5000 | nan | nan |
| 10.0000 | MASK | low_MASK_gap | 268.0000 | 0.5000 | 0.5000 | nan | nan |
| 10.0000 | MASK | high_MASK_gap | 282.0000 | 0.5000 | 0.5000 | nan | nan |
| 10.0000 | Interp-0.5 | all | 550.0000 | 0.6233 | 0.8250 | 0.5759 | 0.0381 |
| 10.0000 | Interp-0.5 | low_MASK_gap | 268.0000 | 0.6177 | 0.8333 | 0.5980 | 0.0554 |
| 10.0000 | Interp-0.5 | high_MASK_gap | 282.0000 | 0.6269 | 0.8167 | 0.5538 | 0.0526 |
| 10.0000 | Interp-0.25 | all | 550.0000 | 0.6642 | 0.7883 | 0.5132 | 0.0401 |
| 10.0000 | Interp-0.25 | low_MASK_gap | 268.0000 | 0.6609 | 0.7933 | 0.5278 | 0.0556 |
| 10.0000 | Interp-0.25 | high_MASK_gap | 282.0000 | 0.6659 | 0.7833 | 0.4985 | 0.0582 |
| 10.0000 | Drop-0.3 | all | 550.0000 | 0.8391 | 0.9200 | 0.7340 | 0.0274 |
| 10.0000 | Drop-0.3 | low_MASK_gap | 268.0000 | 0.8291 | 0.9067 | 0.7057 | 0.0429 |
| 10.0000 | Drop-0.3 | high_MASK_gap | 282.0000 | 0.8549 | 0.9333 | 0.7623 | 0.0341 |
| 10.0000 | Random-Matched | all | 550.0000 | 0.5030 | 0.4883 | -0.0341 | 0.0521 |
| 10.0000 | Random-Matched | low_MASK_gap | 268.0000 | 0.4938 | 0.5100 | 0.0134 | 0.0755 |
| 10.0000 | Random-Matched | high_MASK_gap | 282.0000 | 0.5068 | 0.4667 | -0.0817 | 0.0718 |
| 10.0000 | Inv-MaskPrior | all | 550.0000 | 0.4931 | 0.5217 | 0.0365 | 0.0510 |
| 10.0000 | Inv-MaskPrior | low_MASK_gap | 268.0000 | 0.4984 | 0.5367 | 0.0491 | 0.0730 |
| 10.0000 | Inv-MaskPrior | high_MASK_gap | 282.0000 | 0.4853 | 0.5067 | 0.0239 | 0.0716 |
| 10.0000 | Inv-Unigram | all | 550.0000 | 0.5075 | 0.5250 | 0.0085 | 0.0496 |
| 10.0000 | Inv-Unigram | low_MASK_gap | 268.0000 | 0.5192 | 0.5467 | 0.0475 | 0.0722 |
| 10.0000 | Inv-Unigram | high_MASK_gap | 282.0000 | 0.4954 | 0.5033 | -0.0306 | 0.0682 |
| 10.0000 | Inv-OtherOnly | all | 550.0000 | 0.5676 | 0.6100 | 0.1970 | 0.0508 |
| 10.0000 | Inv-OtherOnly | low_MASK_gap | 268.0000 | 0.5239 | 0.5333 | 0.0794 | 0.0737 |
| 10.0000 | Inv-OtherOnly | high_MASK_gap | 282.0000 | 0.6083 | 0.6867 | 0.3146 | 0.0677 |
| 10.0000 | Inv-Simplex | all | 550.0000 | 0.5934 | 0.6208 | 0.2012 | 0.0506 |
| 10.0000 | Inv-Simplex | low_MASK_gap | 268.0000 | 0.5851 | 0.5750 | 0.1227 | 0.0737 |
| 10.0000 | Inv-Simplex | high_MASK_gap | 282.0000 | 0.6017 | 0.6667 | 0.2797 | 0.0686 |
| 10.0000 | Inv-FromRaw | all | 550.0000 | 0.5659 | 0.5617 | 0.0892 | 0.0524 |
| 10.0000 | Inv-FromRaw | low_MASK_gap | 268.0000 | 0.5571 | 0.5167 | -0.0019 | 0.0727 |
| 10.0000 | Inv-FromRaw | high_MASK_gap | 282.0000 | 0.5734 | 0.6067 | 0.1804 | 0.0744 |
| 10.0000 | FisherTopK_k256 | all | 550.0000 | 0.8668 | 0.9133 | 0.7271 | 0.0277 |
| 10.0000 | FisherTopK_k256 | low_MASK_gap | 268.0000 | 0.8570 | 0.9000 | 0.7064 | 0.0410 |
| 10.0000 | FisherTopK_k256 | high_MASK_gap | 282.0000 | 0.8782 | 0.9267 | 0.7478 | 0.0375 |
| 12.0000 | Raw | all | 550.0000 | 0.8529 | 0.9333 | 0.7630 | 0.0246 |
| 12.0000 | Raw | low_MASK_gap | 268.0000 | 0.8372 | 0.9367 | 0.7743 | 0.0298 |
| 12.0000 | Raw | high_MASK_gap | 282.0000 | 0.8770 | 0.9300 | 0.7517 | 0.0392 |
| 12.0000 | MASK | all | 550.0000 | 0.5000 | 0.5000 | nan | nan |
| 12.0000 | MASK | low_MASK_gap | 268.0000 | 0.5000 | 0.5000 | nan | nan |
| 12.0000 | MASK | high_MASK_gap | 282.0000 | 0.5000 | 0.5000 | nan | nan |
| 12.0000 | Interp-0.5 | all | 550.0000 | 0.6250 | 0.7967 | 0.5280 | 0.0416 |
| 12.0000 | Interp-0.5 | low_MASK_gap | 268.0000 | 0.6144 | 0.8067 | 0.5566 | 0.0606 |
| 12.0000 | Interp-0.5 | high_MASK_gap | 282.0000 | 0.6316 | 0.7867 | 0.4994 | 0.0572 |
| 12.0000 | Interp-0.25 | all | 550.0000 | 0.6518 | 0.7433 | 0.4424 | 0.0428 |
| 12.0000 | Interp-0.25 | low_MASK_gap | 268.0000 | 0.6495 | 0.7467 | 0.4591 | 0.0567 |
| 12.0000 | Interp-0.25 | high_MASK_gap | 282.0000 | 0.6540 | 0.7400 | 0.4257 | 0.0646 |
| 12.0000 | Drop-0.3 | all | 550.0000 | 0.8309 | 0.9217 | 0.7387 | 0.0268 |
| 12.0000 | Drop-0.3 | low_MASK_gap | 268.0000 | 0.8182 | 0.9067 | 0.7099 | 0.0395 |
| 12.0000 | Drop-0.3 | high_MASK_gap | 282.0000 | 0.8527 | 0.9367 | 0.7675 | 0.0362 |
| 12.0000 | Random-Matched | all | 550.0000 | 0.5101 | 0.5100 | 0.0008 | 0.0537 |
| 12.0000 | Random-Matched | low_MASK_gap | 268.0000 | 0.4986 | 0.5200 | 0.0232 | 0.0749 |
| 12.0000 | Random-Matched | high_MASK_gap | 282.0000 | 0.5164 | 0.5000 | -0.0217 | 0.0774 |
| 12.0000 | Inv-MaskPrior | all | 550.0000 | 0.4962 | 0.5150 | 0.0276 | 0.0527 |
| 12.0000 | Inv-MaskPrior | low_MASK_gap | 268.0000 | 0.4945 | 0.5167 | 0.0351 | 0.0770 |
| 12.0000 | Inv-MaskPrior | high_MASK_gap | 282.0000 | 0.4934 | 0.5133 | 0.0200 | 0.0725 |
| 12.0000 | Inv-Unigram | all | 550.0000 | 0.5101 | 0.5333 | 0.0381 | 0.0506 |
| 12.0000 | Inv-Unigram | low_MASK_gap | 268.0000 | 0.5211 | 0.5533 | 0.0687 | 0.0764 |
| 12.0000 | Inv-Unigram | high_MASK_gap | 282.0000 | 0.4962 | 0.5133 | 0.0076 | 0.0666 |
| 12.0000 | Inv-OtherOnly | all | 550.0000 | 0.5683 | 0.6433 | 0.2568 | 0.0486 |
| 12.0000 | Inv-OtherOnly | low_MASK_gap | 268.0000 | 0.5213 | 0.5733 | 0.1503 | 0.0702 |
| 12.0000 | Inv-OtherOnly | high_MASK_gap | 282.0000 | 0.6161 | 0.7133 | 0.3634 | 0.0654 |
| 12.0000 | Inv-Simplex | all | 550.0000 | 0.5958 | 0.6283 | 0.2153 | 0.0515 |
| 12.0000 | Inv-Simplex | low_MASK_gap | 268.0000 | 0.5813 | 0.5883 | 0.1442 | 0.0756 |
| 12.0000 | Inv-Simplex | high_MASK_gap | 282.0000 | 0.6120 | 0.6683 | 0.2854 | 0.0696 |
| 12.0000 | Inv-FromRaw | all | 550.0000 | 0.5656 | 0.5683 | 0.1067 | 0.0525 |
| 12.0000 | Inv-FromRaw | low_MASK_gap | 268.0000 | 0.5570 | 0.5500 | 0.0689 | 0.0737 |
| 12.0000 | Inv-FromRaw | high_MASK_gap | 282.0000 | 0.5744 | 0.5867 | 0.1446 | 0.0751 |

SCWS:

| layer | arm | pairs | Spearman | CI_low | CI_high | same_word_Spearman | different_word_Spearman | spelling_inflation_gap |
|---|---|---|---|---|---|---|---|---|
| 0.0000 | Raw | 400.0000 | 0.3985 | 0.3092 | 0.4803 | -0.0431 | 0.7167 | 0.6856 |
| 0.0000 | MASK | 400.0000 | -0.0174 | -0.1116 | 0.0743 | 0.0106 | -0.0458 | 0.0044 |
| 0.0000 | Interp-0.5 | 400.0000 | 0.3749 | 0.2935 | 0.4595 | -0.0350 | 0.5151 | 0.4241 |
| 0.0000 | Interp-0.25 | 400.0000 | 0.2942 | 0.2119 | 0.3811 | -0.0138 | 0.1959 | 0.1320 |
| 0.0000 | Drop-0.3 | 400.0000 | 0.3712 | 0.2866 | 0.4631 | -0.1163 | 0.6873 | 0.6095 |
| 0.0000 | Random-Matched | 400.0000 | -0.0134 | -0.0984 | 0.0940 | -0.0213 | 0.0625 | 0.0072 |
| 0.0000 | Inv-MaskPrior | 400.0000 | 0.0748 | -0.0183 | 0.1751 | 0.1129 | 0.0430 | 0.0206 |
| 0.0000 | Inv-Unigram | 400.0000 | -0.0211 | -0.1249 | 0.0734 | 0.0403 | -0.0759 | 0.0180 |
| 0.0000 | Inv-OtherOnly | 400.0000 | -0.0015 | -0.0997 | 0.0933 | 0.0140 | -0.0753 | 0.0189 |
| 0.0000 | Inv-Simplex | 400.0000 | -0.0603 | -0.1550 | 0.0369 | -0.0581 | -0.1762 | 0.0524 |
| 0.0000 | Inv-FromRaw | 400.0000 | 0.1861 | 0.0995 | 0.2754 | 0.1685 | 0.0113 | 0.0526 |
| 2.0000 | Raw | 400.0000 | 0.5844 | 0.5127 | 0.6496 | 0.4765 | 0.7899 | 0.4557 |
| 2.0000 | MASK | 400.0000 | 0.1832 | 0.0853 | 0.2710 | 0.2639 | 0.1126 | 0.0039 |
| 2.0000 | Interp-0.5 | 400.0000 | 0.4965 | 0.4225 | 0.5683 | 0.3190 | 0.4881 | 0.1614 |
| 2.0000 | Interp-0.25 | 400.0000 | 0.2331 | 0.1348 | 0.3227 | 0.2390 | 0.1382 | 0.0236 |
| 2.0000 | Drop-0.3 | 400.0000 | 0.5681 | 0.4986 | 0.6363 | 0.4351 | 0.7709 | 0.4258 |
| 2.0000 | Random-Matched | 400.0000 | 0.0066 | -0.0883 | 0.1050 | 0.1054 | -0.0171 | -0.0013 |
| 2.0000 | Inv-MaskPrior | 400.0000 | 0.0546 | -0.0367 | 0.1547 | 0.0964 | 0.0657 | -0.0023 |
| 2.0000 | Inv-Unigram | 400.0000 | -0.0386 | -0.1318 | 0.0593 | 0.0284 | -0.1114 | 0.0114 |
| 2.0000 | Inv-OtherOnly | 400.0000 | 0.0480 | -0.0547 | 0.1438 | 0.0273 | 0.0042 | 0.0144 |
| 2.0000 | Inv-Simplex | 400.0000 | 0.0968 | 0.0002 | 0.1924 | 0.1500 | -0.0758 | 0.0278 |
| 2.0000 | Inv-FromRaw | 400.0000 | 0.2810 | 0.2010 | 0.3634 | 0.2494 | 0.1593 | 0.0539 |
| 4.0000 | Raw | 400.0000 | 0.6424 | 0.5824 | 0.6973 | 0.5715 | 0.7890 | 0.2871 |
| 4.0000 | MASK | 400.0000 | 0.2798 | 0.1844 | 0.3695 | 0.3713 | 0.1655 | 0.0048 |
| 4.0000 | Interp-0.5 | 400.0000 | 0.5120 | 0.4378 | 0.5790 | 0.4414 | 0.4086 | 0.0659 |
| 4.0000 | Interp-0.25 | 400.0000 | 0.2999 | 0.2106 | 0.3880 | 0.3759 | 0.1739 | 0.0098 |
| 4.0000 | Drop-0.3 | 400.0000 | 0.6340 | 0.5747 | 0.6914 | 0.5692 | 0.7669 | 0.2765 |
| 4.0000 | Random-Matched | 400.0000 | -0.0059 | -0.0941 | 0.0981 | 0.0602 | -0.0301 | 0.0010 |
| 4.0000 | Inv-MaskPrior | 400.0000 | 0.0074 | -0.0884 | 0.0996 | 0.0326 | 0.0223 | -0.0125 |
| 4.0000 | Inv-Unigram | 400.0000 | 0.0236 | -0.0668 | 0.1174 | 0.0716 | -0.0027 | -0.0100 |
| 4.0000 | Inv-OtherOnly | 400.0000 | 0.0899 | -0.0108 | 0.1812 | 0.0850 | 0.0670 | 0.0165 |
| 4.0000 | Inv-Simplex | 400.0000 | 0.2676 | 0.1783 | 0.3608 | 0.3463 | 0.1249 | 0.0109 |
| 4.0000 | Inv-FromRaw | 400.0000 | 0.2931 | 0.2015 | 0.3818 | 0.2321 | 0.2540 | 0.0524 |
| 6.0000 | Raw | 400.0000 | 0.6806 | 0.6269 | 0.7313 | 0.5720 | 0.7700 | 0.1910 |
| 6.0000 | MASK | 400.0000 | 0.3195 | 0.2282 | 0.4112 | 0.4026 | 0.2040 | 0.0044 |
| 6.0000 | Interp-0.5 | 400.0000 | 0.4493 | 0.3644 | 0.5240 | 0.4692 | 0.3093 | 0.0270 |
| 6.0000 | Interp-0.25 | 400.0000 | 0.3331 | 0.2408 | 0.4242 | 0.4111 | 0.2111 | 0.0063 |
| 6.0000 | Drop-0.3 | 400.0000 | 0.6692 | 0.6136 | 0.7201 | 0.5615 | 0.7471 | 0.1873 |
| 6.0000 | Random-Matched | 400.0000 | 0.0237 | -0.0677 | 0.1236 | 0.0807 | 0.0200 | -0.0045 |
| 6.0000 | Inv-MaskPrior | 400.0000 | 0.0130 | -0.0775 | 0.1116 | 0.0172 | 0.0359 | -0.0086 |
| 6.0000 | Inv-Unigram | 400.0000 | 0.0636 | -0.0404 | 0.1594 | 0.1106 | 0.0650 | -0.0210 |
| 6.0000 | Inv-OtherOnly | 400.0000 | 0.0899 | -0.0112 | 0.1897 | 0.1072 | 0.0090 | 0.0273 |
| 6.0000 | Inv-Simplex | 400.0000 | 0.3223 | 0.2282 | 0.4149 | 0.4094 | 0.1886 | 0.0059 |
| 6.0000 | Inv-FromRaw | 400.0000 | 0.3108 | 0.2141 | 0.4048 | 0.2352 | 0.3124 | 0.0471 |
| 6.0000 | FisherTopK_k256 | 400.0000 | 0.6776 | 0.6238 | 0.7290 | 0.5608 | 0.7417 | 0.1870 |
| 8.0000 | Raw | 400.0000 | 0.6875 | 0.6340 | 0.7353 | 0.5485 | 0.7753 | 0.1352 |
| 8.0000 | MASK | 400.0000 | 0.3575 | 0.2691 | 0.4370 | 0.3732 | 0.2943 | 0.0125 |
| 8.0000 | Interp-0.5 | 400.0000 | 0.4225 | 0.3367 | 0.4957 | 0.4300 | 0.3308 | 0.0183 |
| 8.0000 | Interp-0.25 | 400.0000 | 0.3619 | 0.2715 | 0.4413 | 0.3776 | 0.2961 | 0.0125 |
| 8.0000 | Drop-0.3 | 400.0000 | 0.6804 | 0.6247 | 0.7300 | 0.5420 | 0.7587 | 0.1329 |
| 8.0000 | Random-Matched | 400.0000 | 0.0312 | -0.0599 | 0.1327 | 0.1154 | -0.0211 | -0.0043 |
| 8.0000 | Inv-MaskPrior | 400.0000 | 0.0145 | -0.0799 | 0.1118 | 0.0143 | 0.0213 | -0.0073 |
| 8.0000 | Inv-Unigram | 400.0000 | 0.0699 | -0.0351 | 0.1601 | 0.1211 | 0.0666 | -0.0242 |
| 8.0000 | Inv-OtherOnly | 400.0000 | 0.0383 | -0.0596 | 0.1361 | 0.0657 | -0.0389 | 0.0349 |
| 8.0000 | Inv-Simplex | 400.0000 | 0.3644 | 0.2765 | 0.4410 | 0.3817 | 0.3081 | 0.0107 |
| 8.0000 | Inv-FromRaw | 400.0000 | 0.3356 | 0.2380 | 0.4300 | 0.2519 | 0.3285 | 0.0466 |
| 8.0000 | FisherTopK_k256 | 400.0000 | 0.6738 | 0.6157 | 0.7261 | 0.5242 | 0.7657 | 0.1416 |
| 10.0000 | Raw | 400.0000 | 0.6683 | 0.6113 | 0.7154 | 0.5181 | 0.7528 | 0.1021 |
| 10.0000 | MASK | 400.0000 | 0.3890 | 0.2995 | 0.4665 | 0.3913 | 0.3626 | 0.0087 |
| 10.0000 | Interp-0.5 | 400.0000 | 0.4419 | 0.3583 | 0.5177 | 0.4548 | 0.3881 | 0.0105 |
| 10.0000 | Interp-0.25 | 400.0000 | 0.3920 | 0.3025 | 0.4709 | 0.3971 | 0.3642 | 0.0082 |
| 10.0000 | Drop-0.3 | 400.0000 | 0.6611 | 0.6032 | 0.7093 | 0.5074 | 0.7414 | 0.0995 |
| 10.0000 | Random-Matched | 400.0000 | 0.0496 | -0.0444 | 0.1482 | 0.1376 | -0.0411 | 0.0007 |
| 10.0000 | Inv-MaskPrior | 400.0000 | 0.0355 | -0.0654 | 0.1267 | 0.0361 | 0.0732 | -0.0224 |
| 10.0000 | Inv-Unigram | 400.0000 | 0.0426 | -0.0638 | 0.1362 | 0.1015 | 0.0532 | -0.0403 |
| 10.0000 | Inv-OtherOnly | 400.0000 | 0.0446 | -0.0586 | 0.1419 | 0.0602 | -0.0394 | 0.0453 |
| 10.0000 | Inv-Simplex | 400.0000 | 0.3915 | 0.3042 | 0.4690 | 0.3921 | 0.3682 | 0.0079 |
| 10.0000 | Inv-FromRaw | 400.0000 | 0.3726 | 0.2879 | 0.4593 | 0.3081 | 0.3753 | 0.0304 |
| 10.0000 | FisherTopK_k256 | 400.0000 | 0.6614 | 0.6004 | 0.7146 | 0.4875 | 0.7760 | 0.1225 |
| 12.0000 | Raw | 400.0000 | 0.6815 | 0.6257 | 0.7303 | 0.5435 | 0.7486 | 0.1038 |
| 12.0000 | MASK | 400.0000 | 0.5134 | 0.4351 | 0.5935 | 0.5123 | 0.4755 | 0.0202 |
| 12.0000 | Interp-0.5 | 400.0000 | 0.5458 | 0.4724 | 0.6218 | 0.5609 | 0.4750 | 0.0234 |
| 12.0000 | Interp-0.25 | 400.0000 | 0.5169 | 0.4396 | 0.5972 | 0.5203 | 0.4744 | 0.0196 |
| 12.0000 | Drop-0.3 | 400.0000 | 0.6792 | 0.6218 | 0.7295 | 0.5416 | 0.7372 | 0.1002 |
| 12.0000 | Random-Matched | 400.0000 | 0.1186 | 0.0287 | 0.2089 | 0.1946 | 0.0401 | -0.0014 |
| 12.0000 | Inv-MaskPrior | 400.0000 | 0.0951 | -0.0132 | 0.1914 | 0.0758 | 0.2046 | -0.0331 |
| 12.0000 | Inv-Unigram | 400.0000 | 0.0081 | -0.0910 | 0.1027 | 0.1043 | -0.0307 | -0.0285 |
| 12.0000 | Inv-OtherOnly | 400.0000 | 0.0473 | -0.0539 | 0.1471 | 0.0585 | -0.0016 | 0.0350 |
| 12.0000 | Inv-Simplex | 400.0000 | 0.5129 | 0.4362 | 0.5950 | 0.5157 | 0.4755 | 0.0192 |
| 12.0000 | Inv-FromRaw | 400.0000 | 0.4274 | 0.3331 | 0.5103 | 0.3716 | 0.4423 | 0.0304 |

## Table4: zero-retraining entity typing

Raw heads see FULL CoNLL train gold entity spans plus individual O words, preserving the previous pooling and five-class inventory. Exact cached full-training linear heads are reused at6/8/10; layer12 is fitted once. All MLP heads are newly trained on full CoNLL train, with native-dev typing macro-F1 selection (lr.001, AdamW weight decay.01, dropout.1, max40 epochs, patience5). The earlier90%-fit MLPs are deliberately NOT reused. There is NO fitting, re-centering, adaptation or checkpoint selection on inverted inputs. Typing uses gold boundaries; NRB/WTS macro-F1 includes PER/LOC/ORG while O/MISC predictions remain errors. These are not end-to-end span F1 numbers.

FisherTopK is loaded at layers6/8/10 and projected BACK to768 coordinates before the unchanged Raw head. This differs fundamentally from the earlier classifier retrained in a256-dimensional subspace; those earlier70%-F1 numbers are not reused here.

| head | layer | arm | dataset | F1_mean_SE | accuracy_mean_SE | raw_error_to_correct_rate | surface_name_error_to_correct_rate | raw_correct_broken_rate |
|---|---|---|---|---|---|---|---|---|
| linear | 6.0000 | Raw | nrb | 50.51 ± 0.10 | 49.17 ± 0.08 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 6.0000 | Raw | nrb | 54.97 ± 0.55 | 53.92 ± 0.46 | 0.0000 | 0.0000 | 0.0000 |
| linear | 6.0000 | MASK | nrb | 42.90 ± 0.17 | 30.83 ± 0.08 | 0.2934 | 0.2800 | 0.6763 |
| MLP | 6.0000 | MASK | nrb | 64.05 ± 3.33 | 51.83 ± 3.47 | 0.4471 | 0.4575 | 0.4208 |
| linear | 6.0000 | Interp-0.5 | nrb | 60.05 ± 0.30 | 50.42 ± 0.22 | 0.3984 | 0.3600 | 0.3864 |
| MLP | 6.0000 | Interp-0.5 | nrb | 76.58 ± 1.98 | 67.75 ± 2.27 | 0.5447 | 0.5177 | 0.2088 |
| linear | 6.0000 | Interp-0.25 | nrb | 45.67 ± 0.07 | 33.42 ± 0.08 | 0.3148 | 0.3022 | 0.6458 |
| MLP | 6.0000 | Interp-0.25 | nrb | 65.06 ± 2.87 | 53.08 ± 3.10 | 0.4525 | 0.4616 | 0.4021 |
| linear | 6.0000 | Drop-0.3 | nrb | 55.57 ± 0.17 | 53.92 ± 0.17 | 0.1623 | 0.1956 | 0.0712 |
| MLP | 6.0000 | Drop-0.3 | nrb | 61.40 ± 1.37 | 60.42 ± 1.21 | 0.2153 | 0.2106 | 0.0635 |
| linear | 6.0000 | Random-Matched | nrb | 44.03 ± 0.08 | 38.42 ± 0.08 | 0.3344 | 0.4267 | 0.5644 |
| MLP | 6.0000 | Random-Matched | nrb | 50.59 ± 0.74 | 44.67 ± 1.06 | 0.4087 | 0.4841 | 0.5210 |
| linear | 6.0000 | Inv-MaskPrior | nrb | 44.84 ± 0.43 | 33.67 ± 0.36 | 0.3246 | 0.2978 | 0.6509 |
| MLP | 6.0000 | Inv-MaskPrior | nrb | 55.64 ± 0.41 | 46.42 ± 0.44 | 0.4359 | 0.4396 | 0.5116 |
| linear | 6.0000 | Inv-Unigram | nrb | 41.94 ± 0.32 | 34.25 ± 0.25 | 0.2738 | 0.2444 | 0.5864 |
| MLP | 6.0000 | Inv-Unigram | nrb | 56.96 ± 1.26 | 50.25 ± 1.46 | 0.4270 | 0.4301 | 0.4330 |
| linear | 6.0000 | Inv-OtherOnly | nrb | 34.88 ± 0.10 | 26.58 ± 0.08 | 0.2279 | 0.2000 | 0.6949 |
| MLP | 6.0000 | Inv-OtherOnly | nrb | 38.82 ± 1.28 | 31.25 ± 1.42 | 0.2624 | 0.2668 | 0.6443 |
| linear | 6.0000 | Inv-Simplex | nrb | 52.54 ± 0.23 | 40.00 ± 0.25 | 0.4033 | 0.3733 | 0.6034 |
| MLP | 6.0000 | Inv-Simplex | nrb | 68.98 ± 2.42 | 57.83 ± 2.48 | 0.4903 | 0.4947 | 0.3464 |
| linear | 6.0000 | Inv-FromRaw | nrb | 46.49 ± 0.16 | 40.00 ± 0.14 | 0.3016 | 0.2933 | 0.4983 |
| MLP | 6.0000 | Inv-FromRaw | nrb | 52.57 ± 0.98 | 46.42 ± 1.02 | 0.3653 | 0.3622 | 0.4513 |
| linear | 6.0000 | FisherTopK_k256 | nrb | 49.91 ± 0.17 | 47.00 ± 0.14 | 0.2820 | 0.1778 | 0.3356 |
| MLP | 6.0000 | FisherTopK_k256 | nrb | 59.03 ± 1.90 | 58.08 ± 1.92 | 0.2802 | 0.2139 | 0.1621 |
| linear | 6.0000 | Raw | wts | 95.13 ± 0.08 | 94.42 ± 0.08 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 6.0000 | Raw | wts | 97.69 ± 0.23 | 97.33 ± 0.30 | 0.0000 | 0.0000 | 0.0000 |
| linear | 6.0000 | MASK | wts | 37.06 ± 0.32 | 26.00 ± 0.14 | 0.2240 | 0.2500 | 0.7379 |
| MLP | 6.0000 | MASK | wts | 64.54 ± 3.68 | 51.08 ± 3.84 | 0.4097 | 0.7222 | 0.4861 |
| linear | 6.0000 | Interp-0.5 | wts | 62.23 ± 0.00 | 54.00 ± 0.00 | 0.3584 | 0.5000 | 0.4492 |
| MLP | 6.0000 | Interp-0.5 | wts | 83.18 ± 0.79 | 74.92 ± 1.01 | 0.5313 | 0.7222 | 0.2448 |
| linear | 6.0000 | Interp-0.25 | wts | 42.16 ± 0.15 | 30.58 ± 0.08 | 0.2688 | 0.2500 | 0.6920 |
| MLP | 6.0000 | Interp-0.25 | wts | 66.22 ± 3.67 | 52.67 ± 3.92 | 0.4097 | 0.7222 | 0.4698 |
| linear | 6.0000 | Drop-0.3 | wts | 92.72 ± 0.00 | 92.25 ± 0.00 | 0.1792 | 0.2500 | 0.0335 |
| MLP | 6.0000 | Drop-0.3 | wts | 96.48 ± 0.51 | 96.08 ± 0.51 | 0.1254 | 0.0000 | 0.0163 |
| linear | 6.0000 | Random-Matched | wts | 38.18 ± 0.28 | 33.50 ± 0.25 | 0.2240 | 0.2500 | 0.6584 |
| MLP | 6.0000 | Random-Matched | wts | 49.16 ± 0.52 | 44.00 ± 0.88 | 0.1986 | 0.0000 | 0.5539 |
| linear | 6.0000 | Inv-MaskPrior | wts | 48.13 ± 0.10 | 36.92 ± 0.08 | 0.3584 | 0.5000 | 0.6302 |
| MLP | 6.0000 | Inv-MaskPrior | wts | 61.01 ± 0.47 | 51.58 ± 0.79 | 0.2840 | 0.4444 | 0.4777 |
| linear | 6.0000 | Inv-Unigram | wts | 45.39 ± 0.08 | 36.58 ± 0.08 | 0.1792 | 0.5000 | 0.6231 |
| MLP | 6.0000 | Inv-Unigram | wts | 58.03 ± 0.89 | 49.50 ± 1.15 | 0.1997 | 0.4444 | 0.4965 |
| linear | 6.0000 | Inv-OtherOnly | wts | 40.60 ± 0.05 | 31.58 ± 0.08 | 0.2688 | 0.0000 | 0.6814 |
| MLP | 6.0000 | Inv-OtherOnly | wts | 48.22 ± 1.69 | 39.67 ± 1.95 | 0.2689 | 0.0000 | 0.6001 |
| linear | 6.0000 | Inv-Simplex | wts | 52.53 ± 0.19 | 39.08 ± 0.08 | 0.3136 | 0.2500 | 0.6046 |
| MLP | 6.0000 | Inv-Simplex | wts | 73.14 ± 2.25 | 60.75 ± 2.52 | 0.4353 | 0.7222 | 0.3877 |
| linear | 6.0000 | Inv-FromRaw | wts | 62.45 ± 0.03 | 53.75 ± 0.00 | 0.4183 | 0.7500 | 0.4554 |
| MLP | 6.0000 | Inv-FromRaw | wts | 71.87 ± 0.45 | 64.33 ± 0.74 | 0.4838 | 1.0000 | 0.3518 |
| linear | 6.0000 | FisherTopK_k256 | wts | 86.31 ± 0.06 | 83.17 ± 0.08 | 0.4480 | 0.5000 | 0.1456 |
| MLP | 6.0000 | FisherTopK_k256 | wts | 94.72 ± 0.52 | 94.50 ± 0.52 | 0.4202 | 0.4444 | 0.0411 |
| linear | 8.0000 | Raw | nrb | 59.27 ± 0.28 | 57.83 ± 0.30 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 8.0000 | Raw | nrb | 66.61 ± 1.54 | 65.50 ± 1.63 | 0.0000 | 0.0000 | 0.0000 |
| linear | 8.0000 | MASK | nrb | 26.56 ± 0.21 | 23.83 ± 0.30 | 0.1956 | 0.2308 | 0.7305 |
| MLP | 8.0000 | MASK | nrb | 61.53 ± 2.94 | 49.58 ± 2.72 | 0.4046 | 0.4058 | 0.4558 |
| linear | 8.0000 | Interp-0.5 | nrb | 32.17 ± 0.21 | 31.00 ± 0.14 | 0.2648 | 0.2941 | 0.6570 |
| MLP | 8.0000 | Interp-0.5 | nrb | 72.33 ± 1.95 | 62.67 ± 2.38 | 0.4793 | 0.4903 | 0.2953 |
| linear | 8.0000 | Interp-0.25 | nrb | 28.48 ± 0.18 | 25.67 ± 0.22 | 0.2233 | 0.2580 | 0.7190 |
| MLP | 8.0000 | Interp-0.25 | nrb | 62.64 ± 3.06 | 51.08 ± 2.76 | 0.4146 | 0.4371 | 0.4377 |
| linear | 8.0000 | Drop-0.3 | nrb | 66.34 ± 0.16 | 64.67 ± 0.17 | 0.2253 | 0.2308 | 0.0461 |
| MLP | 8.0000 | Drop-0.3 | nrb | 72.02 ± 0.12 | 70.83 ± 0.08 | 0.2370 | 0.2893 | 0.0442 |
| linear | 8.0000 | Random-Matched | nrb | 43.69 ± 0.11 | 37.08 ± 0.08 | 0.3478 | 0.4343 | 0.6124 |
| MLP | 8.0000 | Random-Matched | nrb | 50.78 ± 0.51 | 45.25 ± 0.88 | 0.4156 | 0.5418 | 0.5283 |
| linear | 8.0000 | Inv-MaskPrior | nrb | 42.13 ± 0.03 | 32.42 ± 0.08 | 0.2945 | 0.2987 | 0.6542 |
| MLP | 8.0000 | Inv-MaskPrior | nrb | 60.80 ± 0.36 | 50.92 ± 0.55 | 0.4056 | 0.3941 | 0.4361 |
| linear | 8.0000 | Inv-Unigram | nrb | 46.76 ± 0.35 | 38.92 ± 0.30 | 0.3420 | 0.3350 | 0.5764 |
| MLP | 8.0000 | Inv-Unigram | nrb | 58.23 ± 0.81 | 49.75 ± 1.09 | 0.4221 | 0.4222 | 0.4624 |
| linear | 8.0000 | Inv-OtherOnly | nrb | 37.06 ± 0.19 | 27.75 ± 0.14 | 0.1917 | 0.1629 | 0.6599 |
| MLP | 8.0000 | Inv-OtherOnly | nrb | 42.36 ± 0.45 | 33.25 ± 0.14 | 0.2782 | 0.2713 | 0.6384 |
| linear | 8.0000 | Inv-Simplex | nrb | 30.30 ± 0.41 | 27.83 ± 0.44 | 0.2372 | 0.2398 | 0.6916 |
| MLP | 8.0000 | Inv-Simplex | nrb | 66.89 ± 2.22 | 55.50 ± 2.29 | 0.4483 | 0.4512 | 0.3883 |
| linear | 8.0000 | Inv-FromRaw | nrb | 48.36 ± 0.12 | 40.58 ± 0.08 | 0.3537 | 0.4208 | 0.5562 |
| MLP | 8.0000 | Inv-FromRaw | nrb | 60.04 ± 1.02 | 53.75 ± 0.87 | 0.4210 | 0.4136 | 0.4017 |
| linear | 8.0000 | FisherTopK_k256 | nrb | 52.93 ± 0.05 | 48.00 ± 0.00 | 0.2846 | 0.2171 | 0.3775 |
| MLP | 8.0000 | FisherTopK_k256 | nrb | 62.51 ± 1.63 | 60.83 ± 1.88 | 0.1514 | 0.0876 | 0.1519 |
| linear | 8.0000 | Raw | wts | 93.47 ± 0.00 | 93.25 ± 0.00 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 8.0000 | Raw | wts | 98.29 ± 0.36 | 98.17 ± 0.36 | 0.0000 | 0.0000 | 0.0000 |
| linear | 8.0000 | MASK | wts | 28.32 ± 0.25 | 23.17 ± 0.30 | 0.1111 | 0.0000 | 0.7596 |
| MLP | 8.0000 | MASK | wts | 53.47 ± 3.88 | 41.92 ± 3.80 | 0.1476 | 0.4444 | 0.5753 |
| linear | 8.0000 | Interp-0.5 | wts | 37.66 ± 0.05 | 34.00 ± 0.00 | 0.1852 | 0.0000 | 0.6488 |
| MLP | 8.0000 | Interp-0.5 | wts | 74.32 ± 2.04 | 64.42 ± 2.92 | 0.4095 | 0.7222 | 0.3512 |
| linear | 8.0000 | Interp-0.25 | wts | 29.58 ± 0.14 | 24.08 ± 0.17 | 0.1111 | 0.0000 | 0.7498 |
| MLP | 8.0000 | Interp-0.25 | wts | 55.72 ± 3.75 | 44.42 ± 3.80 | 0.1810 | 0.4444 | 0.5507 |
| linear | 8.0000 | Drop-0.3 | wts | 91.71 ± 0.00 | 91.25 ± 0.00 | 0.1852 | 0.0000 | 0.0349 |
| MLP | 8.0000 | Drop-0.3 | wts | 97.54 ± 0.22 | 97.42 ± 0.22 | 0.2952 | 0.7222 | 0.0136 |
| linear | 8.0000 | Random-Matched | wts | 44.16 ± 0.17 | 36.00 ± 0.14 | 0.3333 | 0.0000 | 0.6381 |
| MLP | 8.0000 | Random-Matched | wts | 52.10 ± 0.13 | 46.00 ± 0.76 | 0.4762 | 0.5556 | 0.5399 |
| linear | 8.0000 | Inv-MaskPrior | wts | 47.49 ± 0.08 | 37.00 ± 0.00 | 0.3704 | 0.0000 | 0.6300 |
| MLP | 8.0000 | Inv-MaskPrior | wts | 65.39 ± 0.19 | 55.42 ± 0.51 | 0.2619 | 0.4444 | 0.4406 |
| linear | 8.0000 | Inv-Unigram | wts | 49.68 ± 0.04 | 40.25 ± 0.00 | 0.1481 | 0.0000 | 0.5791 |
| MLP | 8.0000 | Inv-Unigram | wts | 56.45 ± 0.14 | 47.00 ± 0.52 | 0.2476 | 0.4444 | 0.5254 |
| linear | 8.0000 | Inv-OtherOnly | wts | 45.39 ± 0.15 | 34.50 ± 0.14 | 0.2222 | 0.0000 | 0.6461 |
| MLP | 8.0000 | Inv-OtherOnly | wts | 51.87 ± 0.27 | 42.42 ± 0.46 | 0.1667 | 0.0000 | 0.5713 |
| linear | 8.0000 | Inv-Simplex | wts | 32.48 ± 0.08 | 27.17 ± 0.08 | 0.1481 | 0.0000 | 0.7194 |
| MLP | 8.0000 | Inv-Simplex | wts | 65.34 ± 2.93 | 53.50 ± 3.55 | 0.2476 | 0.4444 | 0.4599 |
| linear | 8.0000 | Inv-FromRaw | wts | 65.04 ± 0.05 | 54.92 ± 0.08 | 0.3457 | 0.0000 | 0.4361 |
| MLP | 8.0000 | Inv-FromRaw | wts | 75.49 ± 0.98 | 68.17 ± 1.30 | 0.8381 | 1.0000 | 0.3208 |
| linear | 8.0000 | FisherTopK_k256 | wts | 84.56 ± 0.20 | 79.83 ± 0.22 | 0.5926 | 1.0000 | 0.1868 |
| MLP | 8.0000 | FisherTopK_k256 | wts | 97.81 ± 0.15 | 97.25 ± 0.14 | 0.4762 | 0.2778 | 0.0187 |
| linear | 10.0000 | Raw | nrb | 49.91 ± 0.06 | 46.67 ± 0.08 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 10.0000 | Raw | nrb | 64.48 ± 2.09 | 63.50 ± 2.13 | 0.0000 | 0.0000 | 0.0000 |
| linear | 10.0000 | MASK | nrb | 5.31 ± 0.10 | 3.92 ± 0.08 | 0.0469 | 0.0490 | 0.9696 |
| MLP | 10.0000 | MASK | nrb | 42.85 ± 5.82 | 30.58 ± 4.72 | 0.3091 | 0.3660 | 0.6974 |
| linear | 10.0000 | Interp-0.5 | nrb | 13.74 ± 0.02 | 12.00 ± 0.00 | 0.1125 | 0.0980 | 0.8714 |
| MLP | 10.0000 | Interp-0.5 | nrb | 54.94 ± 4.87 | 42.83 ± 4.36 | 0.4125 | 0.4452 | 0.5633 |
| linear | 10.0000 | Interp-0.25 | nrb | 5.10 ± 0.00 | 3.75 ± 0.00 | 0.0469 | 0.0490 | 0.9732 |
| MLP | 10.0000 | Interp-0.25 | nrb | 44.00 ± 5.86 | 31.67 ± 4.87 | 0.3157 | 0.3711 | 0.6847 |
| linear | 10.0000 | Drop-0.3 | nrb | 55.31 ± 0.00 | 51.25 ± 0.00 | 0.1516 | 0.0938 | 0.0750 |
| MLP | 10.0000 | Drop-0.3 | nrb | 71.67 ± 1.13 | 70.58 ± 1.12 | 0.2522 | 0.2773 | 0.0341 |
| linear | 10.0000 | Random-Matched | nrb | 50.77 ± 0.10 | 43.92 ± 0.08 | 0.4344 | 0.4979 | 0.5553 |
| MLP | 10.0000 | Random-Matched | nrb | 56.15 ± 1.33 | 48.08 ± 1.96 | 0.4554 | 0.5299 | 0.5044 |
| linear | 10.0000 | Inv-MaskPrior | nrb | 30.19 ± 0.02 | 21.50 ± 0.00 | 0.1922 | 0.1959 | 0.7589 |
| MLP | 10.0000 | Inv-MaskPrior | nrb | 54.12 ± 3.01 | 43.08 ± 3.05 | 0.3816 | 0.3862 | 0.5414 |
| linear | 10.0000 | Inv-Unigram | nrb | 46.36 ± 0.11 | 38.58 ± 0.08 | 0.3344 | 0.2775 | 0.5554 |
| MLP | 10.0000 | Inv-Unigram | nrb | 56.67 ± 1.20 | 47.83 ± 1.30 | 0.4182 | 0.4144 | 0.4858 |
| linear | 10.0000 | Inv-OtherOnly | nrb | 36.07 ± 0.02 | 27.50 ± 0.00 | 0.2344 | 0.1959 | 0.6786 |
| MLP | 10.0000 | Inv-OtherOnly | nrb | 40.38 ± 0.56 | 31.17 ± 0.74 | 0.2321 | 0.2289 | 0.6417 |
| linear | 10.0000 | Inv-Simplex | nrb | 5.88 ± 0.17 | 4.50 ± 0.14 | 0.0531 | 0.0612 | 0.9643 |
| MLP | 10.0000 | Inv-Simplex | nrb | 46.79 ± 5.78 | 34.08 ± 4.84 | 0.3282 | 0.3739 | 0.6546 |
| linear | 10.0000 | Inv-FromRaw | nrb | 40.32 ± 0.10 | 31.58 ± 0.08 | 0.2469 | 0.2775 | 0.6054 |
| MLP | 10.0000 | Inv-FromRaw | nrb | 62.20 ± 1.50 | 54.42 ± 1.97 | 0.4238 | 0.4936 | 0.3867 |
| linear | 10.0000 | FisherTopK_k256 | nrb | 44.06 ± 0.12 | 39.83 ± 0.08 | 0.2125 | 0.1387 | 0.3893 |
| MLP | 10.0000 | FisherTopK_k256 | nrb | 52.96 ± 1.18 | 52.42 ± 0.98 | 0.1981 | 0.1258 | 0.2906 |
| linear | 10.0000 | Raw | wts | 92.18 ± 0.15 | 91.25 ± 0.14 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 10.0000 | Raw | wts | 98.29 ± 0.44 | 98.17 ± 0.44 | 0.0000 | nan | 0.0000 |
| linear | 10.0000 | MASK | wts | 4.12 ± 0.00 | 2.50 ± 0.00 | 0.0000 | 0.0000 | 0.9726 |
| MLP | 10.0000 | MASK | wts | 34.39 ± 4.21 | 22.67 ± 3.20 | 0.1417 | nan | 0.7726 |
| linear | 10.0000 | Interp-0.5 | wts | 12.54 ± 0.02 | 9.50 ± 0.00 | 0.0286 | 0.2500 | 0.8986 |
| MLP | 10.0000 | Interp-0.5 | wts | 51.65 ± 4.67 | 38.42 ± 4.26 | 0.2583 | nan | 0.6139 |
| linear | 10.0000 | Interp-0.25 | wts | 4.66 ± 0.17 | 2.92 ± 0.08 | 0.0000 | 0.0000 | 0.9680 |
| MLP | 10.0000 | Interp-0.25 | wts | 35.67 ± 3.94 | 23.67 ± 3.03 | 0.1417 | nan | 0.7624 |
| linear | 10.0000 | Drop-0.3 | wts | 92.16 ± 0.00 | 90.75 ± 0.00 | 0.1808 | 0.5000 | 0.0228 |
| MLP | 10.0000 | Drop-0.3 | wts | 97.38 ± 0.52 | 97.25 ± 0.52 | 0.0833 | nan | 0.0110 |
| linear | 10.0000 | Random-Matched | wts | 48.48 ± 0.10 | 41.58 ± 0.08 | 0.4095 | 0.5000 | 0.5836 |
| MLP | 10.0000 | Random-Matched | wts | 54.14 ± 0.38 | 46.17 ± 0.98 | 0.3500 | nan | 0.5365 |
| linear | 10.0000 | Inv-MaskPrior | wts | 42.46 ± 0.16 | 31.42 ± 0.08 | 0.3047 | 0.2500 | 0.6849 |
| MLP | 10.0000 | Inv-MaskPrior | wts | 60.54 ± 1.61 | 48.75 ± 1.91 | 0.0333 | nan | 0.5043 |
| linear | 10.0000 | Inv-Unigram | wts | 49.11 ± 0.15 | 40.08 ± 0.17 | 0.3332 | 0.2500 | 0.5927 |
| MLP | 10.0000 | Inv-Unigram | wts | 54.76 ± 0.60 | 44.42 ± 0.82 | 0.1083 | nan | 0.5501 |
| linear | 10.0000 | Inv-OtherOnly | wts | 46.00 ± 0.08 | 36.25 ± 0.00 | 0.1424 | 0.0000 | 0.6164 |
| MLP | 10.0000 | Inv-OtherOnly | wts | 51.21 ± 0.95 | 41.33 ± 0.79 | 0.1000 | nan | 0.5815 |
| linear | 10.0000 | Inv-Simplex | wts | 8.51 ± 0.11 | 5.58 ± 0.08 | 0.0093 | 0.0000 | 0.9397 |
| MLP | 10.0000 | Inv-Simplex | wts | 42.33 ± 4.15 | 29.00 ± 3.41 | 0.1417 | nan | 0.7081 |
| linear | 10.0000 | Inv-FromRaw | wts | 62.57 ± 0.09 | 50.92 ± 0.08 | 0.3047 | 0.2500 | 0.4712 |
| MLP | 10.0000 | Inv-FromRaw | wts | 75.62 ± 1.48 | 66.33 ± 2.17 | 0.6917 | nan | 0.3371 |
| linear | 10.0000 | FisherTopK_k256 | wts | 79.29 ± 0.08 | 74.92 ± 0.08 | 0.3425 | 0.2500 | 0.2119 |
| MLP | 10.0000 | FisherTopK_k256 | wts | 90.80 ± 0.79 | 90.00 ± 0.75 | 0.4750 | nan | 0.0909 |
| linear | 12.0000 | Raw | nrb | 55.76 ± 0.08 | 54.17 ± 0.08 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 12.0000 | Raw | nrb | 60.76 ± 1.30 | 59.67 ± 1.34 | 0.0000 | 0.0000 | 0.0000 |
| linear | 12.0000 | MASK | nrb | 18.07 ± 0.15 | 10.33 ± 0.08 | 0.0709 | 0.1061 | 0.8692 |
| MLP | 12.0000 | MASK | nrb | 34.57 ± 5.97 | 22.50 ± 4.63 | 0.1701 | 0.1745 | 0.7381 |
| linear | 12.0000 | Interp-0.5 | nrb | 23.95 ± 0.00 | 14.75 ± 0.00 | 0.0818 | 0.1515 | 0.7969 |
| MLP | 12.0000 | Interp-0.5 | nrb | 39.53 ± 3.84 | 28.50 ± 3.11 | 0.2046 | 0.2454 | 0.6620 |
| linear | 12.0000 | Interp-0.25 | nrb | 18.10 ± 0.35 | 10.42 ± 0.22 | 0.0673 | 0.1061 | 0.8646 |
| MLP | 12.0000 | Interp-0.25 | nrb | 35.84 ± 5.24 | 23.58 ± 4.09 | 0.1839 | 0.1860 | 0.7295 |
| linear | 12.0000 | Drop-0.3 | nrb | 59.46 ± 0.10 | 58.42 ± 0.08 | 0.1364 | 0.1667 | 0.0369 |
| MLP | 12.0000 | Drop-0.3 | nrb | 67.79 ± 1.65 | 66.58 ± 1.64 | 0.2049 | 0.2162 | 0.0225 |
| linear | 12.0000 | Random-Matched | nrb | 53.16 ± 0.21 | 47.08 ± 0.22 | 0.4164 | 0.4848 | 0.4831 |
| MLP | 12.0000 | Random-Matched | nrb | 55.81 ± 1.31 | 49.25 ± 1.77 | 0.4740 | 0.5348 | 0.4946 |
| linear | 12.0000 | Inv-MaskPrior | nrb | 44.48 ± 0.21 | 33.33 ± 0.17 | 0.3000 | 0.3485 | 0.6385 |
| MLP | 12.0000 | Inv-MaskPrior | nrb | 49.88 ± 2.28 | 38.58 ± 2.22 | 0.3362 | 0.3944 | 0.5804 |
| linear | 12.0000 | Inv-Unigram | nrb | 46.25 ± 0.15 | 37.75 ± 0.14 | 0.3055 | 0.2929 | 0.5615 |
| MLP | 12.0000 | Inv-Unigram | nrb | 51.04 ± 4.14 | 40.58 ± 3.97 | 0.3344 | 0.2903 | 0.5458 |
| linear | 12.0000 | Inv-OtherOnly | nrb | 37.03 ± 0.00 | 30.50 ± 0.00 | 0.2473 | 0.2121 | 0.6462 |
| MLP | 12.0000 | Inv-OtherOnly | nrb | 40.11 ± 0.75 | 31.25 ± 0.66 | 0.2394 | 0.2330 | 0.6386 |
| linear | 12.0000 | Inv-Simplex | nrb | 19.19 ± 0.15 | 11.08 ± 0.08 | 0.0709 | 0.1061 | 0.8554 |
| MLP | 12.0000 | Inv-Simplex | nrb | 37.51 ± 5.93 | 25.08 ± 4.84 | 0.1907 | 0.2004 | 0.7088 |
| linear | 12.0000 | Inv-FromRaw | nrb | 52.42 ± 0.09 | 41.08 ± 0.08 | 0.2836 | 0.3788 | 0.4815 |
| MLP | 12.0000 | Inv-FromRaw | nrb | 53.95 ± 4.29 | 43.08 ± 3.70 | 0.2942 | 0.2981 | 0.4771 |
| linear | 12.0000 | Raw | wts | 92.95 ± 0.00 | 92.25 ± 0.00 | 0.0000 | 0.0000 | 0.0000 |
| MLP | 12.0000 | Raw | wts | 96.98 ± 0.45 | 96.58 ± 0.46 | 0.0000 | 0.0000 | 0.0000 |
| linear | 12.0000 | MASK | wts | 15.85 ± 0.13 | 9.08 ± 0.08 | 0.0000 | 0.0000 | 0.9015 |
| MLP | 12.0000 | MASK | wts | 36.53 ± 4.20 | 24.50 ± 3.63 | 0.2403 | 0.0000 | 0.7544 |
| linear | 12.0000 | Interp-0.5 | wts | 29.26 ± 0.25 | 18.42 ± 0.17 | 0.0968 | 0.0000 | 0.8085 |
| MLP | 12.0000 | Interp-0.5 | wts | 49.60 ± 4.32 | 36.08 ± 3.83 | 0.3167 | 0.1111 | 0.6370 |
| linear | 12.0000 | Interp-0.25 | wts | 14.87 ± 0.61 | 8.50 ± 0.38 | 0.0000 | 0.0000 | 0.9079 |
| MLP | 12.0000 | Interp-0.25 | wts | 38.16 ± 4.52 | 25.92 ± 3.92 | 0.2750 | 0.1111 | 0.7406 |
| linear | 12.0000 | Drop-0.3 | wts | 92.29 ± 0.08 | 91.58 ± 0.08 | 0.3656 | 1.0000 | 0.0379 |
| MLP | 12.0000 | Drop-0.3 | wts | 95.21 ± 1.19 | 94.92 ± 1.23 | 0.2625 | 0.2222 | 0.0259 |
| linear | 12.0000 | Random-Matched | wts | 52.67 ± 0.08 | 47.67 ± 0.08 | 0.4194 | 0.5000 | 0.5185 |
| MLP | 12.0000 | Random-Matched | wts | 51.99 ± 0.96 | 46.33 ± 1.34 | 0.4042 | 0.8889 | 0.5341 |
| linear | 12.0000 | Inv-MaskPrior | wts | 54.74 ± 0.11 | 43.00 ± 0.14 | 0.3548 | 0.0000 | 0.5637 |
| MLP | 12.0000 | Inv-MaskPrior | wts | 62.00 ± 2.11 | 50.83 ± 2.25 | 0.4042 | 0.1111 | 0.4876 |
| linear | 12.0000 | Inv-Unigram | wts | 54.01 ± 0.20 | 44.83 ± 0.17 | 0.3548 | 0.0000 | 0.5438 |
| MLP | 12.0000 | Inv-Unigram | wts | 58.48 ± 1.51 | 46.58 ± 1.97 | 0.1736 | 0.0000 | 0.5239 |
| linear | 12.0000 | Inv-OtherOnly | wts | 47.88 ± 0.00 | 39.50 ± 0.00 | 0.3548 | 0.0000 | 0.6016 |
| MLP | 12.0000 | Inv-OtherOnly | wts | 50.30 ± 1.31 | 39.75 ± 1.28 | 0.2931 | 0.0000 | 0.5989 |
| linear | 12.0000 | Inv-Simplex | wts | 19.91 ± 0.14 | 11.67 ± 0.08 | 0.0000 | 0.0000 | 0.8735 |
| MLP | 12.0000 | Inv-Simplex | wts | 41.38 ± 3.55 | 28.92 ± 3.43 | 0.2958 | 0.0000 | 0.7104 |
| linear | 12.0000 | Inv-FromRaw | wts | 65.43 ± 0.10 | 53.33 ± 0.08 | 0.3871 | 0.5000 | 0.4544 |
| MLP | 12.0000 | Inv-FromRaw | wts | 68.69 ± 2.65 | 57.33 ± 2.74 | 0.5319 | 0.7778 | 0.4247 |

The surface-name error proxy requires Raw to predict the original WordPiece’s training-majority label and to be wrong. It is not proof that the classifier causally used spelling. Generic Raw-error repair and Raw-correct breakage are reported separately; the WTS breakage measure is especially relevant to retaining normal entity behavior. Seed SE is initialization/optimization variation, not dataset uncertainty.

## Table5: CoarseWSD

Same stratified sampled occurrences and five folds for all arms; independent C=1 L2 word-specific classifiers and cosine1-NN. Rare senses below5 examples remain included and are flagged per word. Silhouette uses cosine distances. Means and SEs are across the10 words.

| layer | arm | words | linear_accuracy | linear_accuracy_word_SE | NN_accuracy | NN_accuracy_word_SE | SL_minus_PS | silhouette |
|---|---|---|---|---|---|---|---|---|
| 0.0000 | Raw | 10.0000 | 0.4750 | 0.0288 | 0.4650 | 0.0312 | 0.0002 | -0.0082 |
| 0.0000 | MASK | 10.0000 | 0.4667 | 0.0293 | 0.4617 | 0.0299 | 0.0005 | -0.0081 |
| 0.0000 | Interp-0.5 | 10.0000 | 0.4750 | 0.0288 | 0.4633 | 0.0321 | 0.0005 | -0.0081 |
| 0.0000 | Interp-0.25 | 10.0000 | 0.4717 | 0.0282 | 0.4600 | 0.0309 | 0.0007 | -0.0081 |
| 0.0000 | Drop-0.3 | 10.0000 | 0.4400 | 0.0334 | 0.4467 | 0.0319 | -0.0000 | -0.0041 |
| 0.0000 | Random-Matched | 10.0000 | 0.4317 | 0.0332 | 0.3950 | 0.0242 | -0.0009 | -0.0024 |
| 0.0000 | Inv-MaskPrior | 10.0000 | 0.5617 | 0.0281 | 0.4933 | 0.0395 | 0.0070 | 0.0042 |
| 0.0000 | Inv-Unigram | 10.0000 | 0.5100 | 0.0250 | 0.5317 | 0.0406 | 0.0003 | -0.0045 |
| 0.0000 | Inv-OtherOnly | 10.0000 | 0.5683 | 0.0465 | 0.5383 | 0.0354 | 0.0072 | 0.0035 |
| 0.0000 | Inv-Simplex | 10.0000 | 0.6600 | 0.0405 | 0.4800 | 0.0266 | 0.0075 | 0.0001 |
| 0.0000 | Inv-FromRaw | 10.0000 | 0.7467 | 0.0366 | 0.7300 | 0.0328 | 0.0265 | 0.0238 |
| 2.0000 | Raw | 10.0000 | 0.9250 | 0.0137 | 0.9050 | 0.0189 | 0.1017 | 0.3286 |
| 2.0000 | MASK | 10.0000 | 0.7500 | 0.0332 | 0.6083 | 0.0296 | 0.0126 | 0.0405 |
| 2.0000 | Interp-0.5 | 10.0000 | 0.8800 | 0.0215 | 0.7733 | 0.0308 | 0.0451 | 0.1253 |
| 2.0000 | Interp-0.25 | 10.0000 | 0.7717 | 0.0373 | 0.6217 | 0.0296 | 0.0168 | 0.0486 |
| 2.0000 | Drop-0.3 | 10.0000 | 0.9250 | 0.0122 | 0.9050 | 0.0145 | 0.0935 | 0.2640 |
| 2.0000 | Random-Matched | 10.0000 | 0.6317 | 0.0565 | 0.5600 | 0.0334 | 0.0082 | 0.0067 |
| 2.0000 | Inv-MaskPrior | 10.0000 | 0.6600 | 0.0381 | 0.5533 | 0.0374 | 0.0132 | 0.0115 |
| 2.0000 | Inv-Unigram | 10.0000 | 0.6100 | 0.0326 | 0.5417 | 0.0386 | 0.0049 | 0.0000 |
| 2.0000 | Inv-OtherOnly | 10.0000 | 0.6450 | 0.0433 | 0.5550 | 0.0348 | 0.0152 | 0.0135 |
| 2.0000 | Inv-Simplex | 10.0000 | 0.7900 | 0.0364 | 0.6050 | 0.0352 | 0.0206 | 0.0435 |
| 2.0000 | Inv-FromRaw | 10.0000 | 0.7650 | 0.0337 | 0.7250 | 0.0298 | 0.0515 | 0.0544 |
| 4.0000 | Raw | 10.0000 | 0.9183 | 0.0154 | 0.8900 | 0.0227 | 0.1274 | 0.2960 |
| 4.0000 | MASK | 10.0000 | 0.7867 | 0.0349 | 0.6650 | 0.0369 | 0.0301 | 0.0630 |
| 4.0000 | Interp-0.5 | 10.0000 | 0.8833 | 0.0259 | 0.7750 | 0.0352 | 0.0566 | 0.1232 |
| 4.0000 | Interp-0.25 | 10.0000 | 0.8033 | 0.0338 | 0.6800 | 0.0368 | 0.0325 | 0.0671 |
| 4.0000 | Drop-0.3 | 10.0000 | 0.9283 | 0.0141 | 0.8983 | 0.0216 | 0.1180 | 0.2656 |
| 4.0000 | Random-Matched | 10.0000 | 0.6833 | 0.0534 | 0.5750 | 0.0340 | 0.0097 | 0.0094 |
| 4.0000 | Inv-MaskPrior | 10.0000 | 0.6583 | 0.0420 | 0.5733 | 0.0508 | 0.0142 | 0.0141 |
| 4.0000 | Inv-Unigram | 10.0000 | 0.6033 | 0.0353 | 0.5550 | 0.0421 | 0.0059 | 0.0027 |
| 4.0000 | Inv-OtherOnly | 10.0000 | 0.6367 | 0.0457 | 0.5817 | 0.0383 | 0.0138 | 0.0128 |
| 4.0000 | Inv-Simplex | 10.0000 | 0.8117 | 0.0314 | 0.6850 | 0.0367 | 0.0327 | 0.0651 |
| 4.0000 | Inv-FromRaw | 10.0000 | 0.7800 | 0.0328 | 0.7367 | 0.0305 | 0.0524 | 0.0599 |
| 6.0000 | Raw | 10.0000 | 0.9200 | 0.0175 | 0.9083 | 0.0240 | 0.1413 | 0.2915 |
| 6.0000 | MASK | 10.0000 | 0.8500 | 0.0316 | 0.7400 | 0.0328 | 0.0429 | 0.0844 |
| 6.0000 | Interp-0.5 | 10.0000 | 0.8950 | 0.0214 | 0.8200 | 0.0303 | 0.0614 | 0.1276 |
| 6.0000 | Interp-0.25 | 10.0000 | 0.8533 | 0.0299 | 0.7383 | 0.0339 | 0.0443 | 0.0875 |
| 6.0000 | Drop-0.3 | 10.0000 | 0.9217 | 0.0189 | 0.9000 | 0.0233 | 0.1339 | 0.2741 |
| 6.0000 | Random-Matched | 10.0000 | 0.7350 | 0.0490 | 0.6317 | 0.0366 | 0.0137 | 0.0157 |
| 6.0000 | Inv-MaskPrior | 10.0000 | 0.7283 | 0.0432 | 0.6650 | 0.0470 | 0.0225 | 0.0270 |
| 6.0000 | Inv-Unigram | 10.0000 | 0.6350 | 0.0389 | 0.5767 | 0.0414 | 0.0083 | 0.0061 |
| 6.0000 | Inv-OtherOnly | 10.0000 | 0.6917 | 0.0411 | 0.5983 | 0.0445 | 0.0175 | 0.0183 |
| 6.0000 | Inv-Simplex | 10.0000 | 0.8517 | 0.0314 | 0.7367 | 0.0295 | 0.0445 | 0.0886 |
| 6.0000 | Inv-FromRaw | 10.0000 | 0.8100 | 0.0307 | 0.7633 | 0.0367 | 0.0570 | 0.0700 |
| 6.0000 | FisherTopK_k256 | 10.0000 | 0.9133 | 0.0208 | 0.8967 | 0.0293 | 0.1476 | 0.3161 |
| 8.0000 | Raw | 10.0000 | 0.9150 | 0.0234 | 0.9033 | 0.0230 | 0.1481 | 0.2761 |
| 8.0000 | MASK | 10.0000 | 0.8650 | 0.0328 | 0.7567 | 0.0386 | 0.0520 | 0.0999 |
| 8.0000 | Interp-0.5 | 10.0000 | 0.8833 | 0.0281 | 0.8100 | 0.0344 | 0.0593 | 0.1209 |
| 8.0000 | Interp-0.25 | 10.0000 | 0.8683 | 0.0309 | 0.7700 | 0.0370 | 0.0526 | 0.1015 |
| 8.0000 | Drop-0.3 | 10.0000 | 0.9083 | 0.0245 | 0.8933 | 0.0233 | 0.1425 | 0.2649 |
| 8.0000 | Random-Matched | 10.0000 | 0.7450 | 0.0470 | 0.6450 | 0.0488 | 0.0167 | 0.0203 |
| 8.0000 | Inv-MaskPrior | 10.0000 | 0.7850 | 0.0436 | 0.7017 | 0.0392 | 0.0323 | 0.0415 |
| 8.0000 | Inv-Unigram | 10.0000 | 0.6417 | 0.0487 | 0.5817 | 0.0506 | 0.0089 | 0.0069 |
| 8.0000 | Inv-OtherOnly | 10.0000 | 0.6917 | 0.0419 | 0.6083 | 0.0425 | 0.0211 | 0.0230 |
| 8.0000 | Inv-Simplex | 10.0000 | 0.8633 | 0.0318 | 0.7717 | 0.0389 | 0.0521 | 0.1015 |
| 8.0000 | Inv-FromRaw | 10.0000 | 0.8217 | 0.0361 | 0.7817 | 0.0406 | 0.0642 | 0.0823 |
| 8.0000 | FisherTopK_k256 | 10.0000 | 0.9067 | 0.0275 | 0.9000 | 0.0314 | 0.1508 | 0.3159 |
| 10.0000 | Raw | 10.0000 | 0.9167 | 0.0221 | 0.8983 | 0.0241 | 0.1677 | 0.2907 |
| 10.0000 | MASK | 10.0000 | 0.9017 | 0.0262 | 0.8550 | 0.0347 | 0.0691 | 0.1571 |
| 10.0000 | Interp-0.5 | 10.0000 | 0.9033 | 0.0248 | 0.8767 | 0.0303 | 0.0718 | 0.1671 |
| 10.0000 | Interp-0.25 | 10.0000 | 0.9033 | 0.0260 | 0.8600 | 0.0332 | 0.0702 | 0.1592 |
| 10.0000 | Drop-0.3 | 10.0000 | 0.9217 | 0.0199 | 0.8983 | 0.0221 | 0.1625 | 0.2834 |
| 10.0000 | Random-Matched | 10.0000 | 0.7550 | 0.0470 | 0.6800 | 0.0412 | 0.0221 | 0.0291 |
| 10.0000 | Inv-MaskPrior | 10.0000 | 0.8500 | 0.0356 | 0.7667 | 0.0432 | 0.0514 | 0.0738 |
| 10.0000 | Inv-Unigram | 10.0000 | 0.6867 | 0.0525 | 0.5717 | 0.0489 | 0.0119 | 0.0103 |
| 10.0000 | Inv-OtherOnly | 10.0000 | 0.7400 | 0.0384 | 0.6417 | 0.0434 | 0.0288 | 0.0326 |
| 10.0000 | Inv-Simplex | 10.0000 | 0.9067 | 0.0246 | 0.8550 | 0.0363 | 0.0694 | 0.1574 |
| 10.0000 | Inv-FromRaw | 10.0000 | 0.8817 | 0.0249 | 0.8183 | 0.0312 | 0.0823 | 0.1118 |
| 10.0000 | FisherTopK_k256 | 10.0000 | 0.9133 | 0.0194 | 0.9050 | 0.0265 | 0.1764 | 0.3488 |
| 12.0000 | Raw | 10.0000 | 0.9267 | 0.0158 | 0.9200 | 0.0166 | 0.1707 | 0.2920 |
| 12.0000 | MASK | 10.0000 | 0.9333 | 0.0149 | 0.9333 | 0.0188 | 0.1383 | 0.2275 |
| 12.0000 | Interp-0.5 | 10.0000 | 0.9433 | 0.0147 | 0.9400 | 0.0174 | 0.1426 | 0.2403 |
| 12.0000 | Interp-0.25 | 10.0000 | 0.9333 | 0.0149 | 0.9350 | 0.0180 | 0.1406 | 0.2301 |
| 12.0000 | Drop-0.3 | 10.0000 | 0.9300 | 0.0157 | 0.9200 | 0.0147 | 0.1697 | 0.2893 |
| 12.0000 | Random-Matched | 10.0000 | 0.8400 | 0.0319 | 0.7833 | 0.0350 | 0.0415 | 0.0589 |
| 12.0000 | Inv-MaskPrior | 10.0000 | 0.8767 | 0.0256 | 0.8600 | 0.0282 | 0.1028 | 0.1402 |
| 12.0000 | Inv-Unigram | 10.0000 | 0.7483 | 0.0330 | 0.5867 | 0.0319 | 0.0174 | 0.0138 |
| 12.0000 | Inv-OtherOnly | 10.0000 | 0.8083 | 0.0315 | 0.7450 | 0.0346 | 0.0479 | 0.0582 |
| 12.0000 | Inv-Simplex | 10.0000 | 0.9350 | 0.0146 | 0.9333 | 0.0184 | 0.1404 | 0.2288 |
| 12.0000 | Inv-FromRaw | 10.0000 | 0.9183 | 0.0193 | 0.8950 | 0.0200 | 0.1200 | 0.1574 |

## Table6: fixed-input far/all ablation

This is a common subset of up to200 SemCor and100 SWORDS focal inputs. The same MaskPrior parameters, step count and inputs are used. SemCor Rlex includes only subset words with all four cells; it is not compared as though it had the full120-word population.

| mode | layer | inputs | words | Rlex | CI_low | CI_high | SWORDS_AUROC | SWORDS_rank_accuracy | other_KL | self_probability |
|---|---|---|---|---|---|---|---|---|---|---|
| far | 0.0000 | 300.0000 | 14.0000 | -2.8024 | -24.6957 | 17.6103 | 0.5224 | 0.5357 | 0.0282 | 0.0978 |
| far | 2.0000 | 300.0000 | 14.0000 | -2.0476 | -19.1045 | 10.9246 | 0.4993 | 0.5357 | 0.0282 | 0.0978 |
| far | 4.0000 | 300.0000 | 14.0000 | -1.3360 | -11.9062 | 8.6735 | 0.4633 | 0.5238 | 0.0282 | 0.0978 |
| far | 6.0000 | 300.0000 | 14.0000 | -0.7738 | -12.7090 | 7.4484 | 0.4483 | 0.4881 | 0.0282 | 0.0978 |
| far | 8.0000 | 300.0000 | 14.0000 | -0.4457 | -5.9024 | 3.3508 | 0.4388 | 0.4643 | 0.0282 | 0.0978 |
| far | 10.0000 | 300.0000 | 14.0000 | 0.1227 | -3.8792 | 5.3335 | 0.4429 | 0.4286 | 0.0282 | 0.0978 |
| far | 12.0000 | 300.0000 | 14.0000 | -0.0411 | -0.9087 | 1.7791 | 0.4456 | 0.4048 | 0.0282 | 0.0978 |
| all | 0.0000 | 300.0000 | 14.0000 | -1.1978 | -3.3794 | 0.1387 | 0.5286 | 0.5238 | 0.0589 | 0.1029 |
| all | 2.0000 | 300.0000 | 14.0000 | -1.6781 | -11.3784 | 10.1523 | 0.5456 | 0.5357 | 0.0589 | 0.1029 |
| all | 4.0000 | 300.0000 | 14.0000 | -0.9401 | -7.0165 | 0.7450 | 0.5544 | 0.5714 | 0.0589 | 0.1029 |
| all | 6.0000 | 300.0000 | 14.0000 | -0.8365 | -7.1128 | 1.2403 | 0.4966 | 0.5000 | 0.0589 | 0.1029 |
| all | 8.0000 | 300.0000 | 14.0000 | -0.5622 | -3.2390 | 0.8842 | 0.4884 | 0.5238 | 0.0589 | 0.1029 |
| all | 10.0000 | 300.0000 | 14.0000 | -0.1778 | -1.9221 | 1.0422 | 0.4864 | 0.5238 | 0.0589 | 0.1029 |
| all | 12.0000 | 300.0000 | 14.0000 | -0.3093 | -1.3239 | 0.4633 | 0.5020 | 0.5000 | 0.0589 | 0.1029 |

Full-pool variant comparisons and cheap-control domination flags:

| layer | arm | Rlex | SWORDS_AUROC | SCWS_rho | NRB_MLP_F1 | lower_Rlex_than_all_cheap | higher_SWORDS_than_all_cheap | higher_SCWS_than_all_cheap | higher_NRB_MLP_than_all_cheap | geometry_joint_domination |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Inv-MaskPrior | 0.2703 | 0.5866 | 0.0748 |  | False | False | False |  | False |
| 0 | Inv-Unigram | 2.0709 | 0.5077 | -0.0211 |  | False | False | False |  | False |
| 0 | Inv-OtherOnly | 0.0408 | 0.6237 | -0.0015 |  | False | False | False |  | False |
| 0 | Inv-Simplex | -1.2062 | 0.6036 | -0.0603 |  | True | False | False |  | False |
| 0 | Inv-FromRaw | 0.0883 | 0.6913 | 0.1861 |  | False | False | False |  | False |
| 2 | Inv-MaskPrior | -0.3184 | 0.5513 | 0.0546 |  | False | False | False |  | False |
| 2 | Inv-Unigram | 2.5605 | 0.5107 | -0.0386 |  | False | False | False |  | False |
| 2 | Inv-OtherOnly | -0.1383 | 0.6219 | 0.0480 |  | False | False | False |  | False |
| 2 | Inv-Simplex | -0.7244 | 0.5966 | 0.0968 |  | True | False | False |  | False |
| 2 | Inv-FromRaw | -0.0752 | 0.6767 | 0.2810 |  | False | False | False |  | False |
| 4 | Inv-MaskPrior | -0.4011 | 0.5206 | 0.0074 |  | False | False | False |  | False |
| 4 | Inv-Unigram | 2.9863 | 0.5209 | 0.0236 |  | False | False | False |  | False |
| 4 | Inv-OtherOnly | -0.0121 | 0.6001 | 0.0899 |  | False | False | False |  | False |
| 4 | Inv-Simplex | -0.4687 | 0.5927 | 0.2676 |  | False | False | False |  | False |
| 4 | Inv-FromRaw | -0.1500 | 0.6455 | 0.2931 |  | False | False | False |  | False |
| 6 | Inv-MaskPrior | -0.3060 | 0.5016 | 0.0130 | 0.5564 | False | False | False | False | False |
| 6 | Inv-Unigram | 10.0913 | 0.5117 | 0.0636 | 0.5696 | False | False | False | False | False |
| 6 | Inv-OtherOnly | -0.0511 | 0.5890 | 0.0899 | 0.3882 | False | False | False | False | False |
| 6 | Inv-Simplex | -0.3471 | 0.5919 | 0.3223 | 0.6898 | False | False | False | False | False |
| 6 | Inv-FromRaw | -0.2262 | 0.6179 | 0.3108 | 0.5257 | False | False | False | False | False |
| 8 | Inv-MaskPrior | -0.5000 | 0.4909 | 0.0145 | 0.6080 | True | False | False | False | False |
| 8 | Inv-Unigram | 4.8010 | 0.5173 | 0.0699 | 0.5823 | False | False | False | False | False |
| 8 | Inv-OtherOnly | -0.1135 | 0.5772 | 0.0383 | 0.4236 | False | False | False | False | False |
| 8 | Inv-Simplex | -0.3682 | 0.5950 | 0.3644 | 0.6689 | False | False | False | False | False |
| 8 | Inv-FromRaw | -0.2998 | 0.5882 | 0.3356 | 0.6004 | False | False | False | False | False |
| 10 | Inv-MaskPrior | -0.3857 | 0.4931 | 0.0355 | 0.5412 | True | False | False | False | False |
| 10 | Inv-Unigram | 2.1992 | 0.5075 | 0.0426 | 0.5667 | False | False | False | False | False |
| 10 | Inv-OtherOnly | -0.1889 | 0.5676 | 0.0446 | 0.4038 | False | False | False | False | False |
| 10 | Inv-Simplex | -0.3387 | 0.5934 | 0.3915 | 0.4679 | False | False | False | False | False |
| 10 | Inv-FromRaw | -0.3205 | 0.5659 | 0.3726 | 0.6220 | False | False | False | False | False |
| 12 | Inv-MaskPrior | -0.3102 | 0.4962 | 0.0951 | 0.4988 | True | False | False | False | False |
| 12 | Inv-Unigram | 0.4430 | 0.5101 | 0.0081 | 0.5104 | False | False | False | False | False |
| 12 | Inv-OtherOnly | -0.2116 | 0.5683 | 0.0473 | 0.4011 | False | False | False | False | False |
| 12 | Inv-Simplex | -0.3034 | 0.5958 | 0.5129 | 0.3751 | False | False | False | False | False |
| 12 | Inv-FromRaw | -0.2966 | 0.5656 | 0.4274 | 0.5395 | False | False | False | False | False |

## Qualitative excerpt

## SemCor homonym: remain

But bitterness had more cause to **remain** , even increasingly to corrode .

Pool index 1027; focal input position 7.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | remain (0.878), persist (0.041), exist (0.015), grow (0.013), linger (0.008) | remain (0.000), remained (0.670), remains (0.817), stay (0.896), remaining (0.948) |
| MASK | rise (0.106), grow (0.081), burn (0.067), rage (0.031), anger (0.030) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | rise (0.234), grow (0.145), burn (0.114), build (0.051), stir (0.050) | arise (10.624), adhere (10.626), roam (10.632), vowed (10.632), replicate (10.634) |
| Inv-Unigram | . (0.147), the (0.026), , (0.015), " (0.012), and (0.012) | [MASK] (1.853), [SEP] (2.268), be (2.371), . (2.374), ; (2.388) |
| Inv-Simplex | rise (0.172), grow (0.126), burn (0.052), swell (0.047), build (0.029) | [unused111] (0.782), [unused620] (0.782), [unused100] (0.783), [unused116] (0.783), [unused301] (0.783) |

Cousin Joshua Dover decided to **remain** with the Reverend and poor Isaac Pitt until life passed away - and he was hurt so badly he did not seem for long in this world .

Pool index 425; focal input position 6.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | remain (0.817), stay (0.152), leave (0.012), live (0.006), go (0.004) | remain (0.000), remained (0.670), remains (0.817), stay (0.896), remaining (0.948) |
| MASK | stay (0.549), live (0.291), be (0.045), remain (0.037), sit (0.005) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | stay (0.532), live (0.253), remain (0.088), be (0.029), sit (0.007) | [MASK] (10.731), ##iver (10.809), ##iff (10.826), ##matic (10.832), ##nic (10.838) |
| Inv-Unigram | , (0.086), . (0.057), - (0.056), the (0.049), and (0.046) | [MASK] (1.517), [SEP] (2.080), [CLS] (2.160), ##´ (2.192), ය (2.205) |
| Inv-Simplex | stay (0.445), live (0.348), be (0.059), remain (0.050), sit (0.007) | [SEP] (0.923), ##宣 (0.939), ය (0.945), [MASK] (0.946), 禾 (0.948) |

## SemCor homonym: read

Be it enacted by the Senate and House of Representatives of the United States of America in Congress assembled , That the Act of July 3 , 1952 ( 66 Stat. 328 ) as amended ( 42 U. S. C. 1952 - 1958 ) , is further amended to **read** as follows :

Pool index 857; focal input position 54.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | be (0.554), read (0.287), pass (0.030), act (0.025), amend (0.007) | read (0.000), reading (0.925), reads (0.986), writer (1.224), write (1.229) |
| MASK | be (0.715), become (0.126), read (0.024), act (0.017), it (0.011) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | act (0.724), , (0.089), . (0.012), as (0.011), ... (0.010) | [CLS] (11.317), [MASK] (11.321), stated (11.327), study (11.328), prime (11.330) |
| Inv-Unigram | . (0.226), and (0.038), , (0.036), - (0.023), ##l (0.019) | [MASK] (1.235), [SEP] (1.920), [CLS] (1.929), . (2.072), ##´ (2.076) |
| Inv-Simplex | be (0.746), become (0.120), act (0.019), read (0.018), it (0.012) | [MASK] (0.428), [SEP] (1.151), ##´ (1.277), 禾 (1.283), 事 (1.286) |

The American Bishops assembled at the Third Plenary Council of Baltimore urged the Catholic people to **read** the Holy Bible .

Pool index 1315; focal input position 18.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | read (1.000), reading (0.000), hear (0.000), learn (0.000), write (0.000) | read (0.000), reading (0.925), reads (0.986), writer (1.224), write (1.229) |
| MASK | accept (0.263), follow (0.158), embrace (0.054), learn (0.034), read (0.032) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | . (1.000), , (0.000), the (0.000), ; (0.000), ... (0.000) | [MASK] (10.989), [SEP] (11.057), against (11.070), to (11.071), understand (11.078) |
| Inv-Unigram | the (0.076), . (0.074), in (0.053), and (0.032), of (0.031) | [MASK] (1.441), [SEP] (1.981), ##‘ (2.053), 宀 (2.056), ##‐ (2.065) |
| Inv-Simplex | accept (0.267), follow (0.155), embrace (0.053), learn (0.034), read (0.032) | [MASK] (0.239), [SEP] (1.284), ##´ (1.418), 禾 (1.427), ##\ (1.428) |

## SWORDS swap: human score=0.00

Even if you did find this vampire cat, he’d tear you apart! If he got your girl, she’s **probably** dead!” I shook him off and squeezed between two dancing nymphs, getting almost to the edge of the dance floor.

Pool index 2095; focal input position 26.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | probably (0.922), likely (0.031), ll (0.028), bloody (0.003), will (0.003) | probably (0.000), likely (0.836), possibly (0.880), perhaps (0.898), apparently (0.900) |
| MASK | already (0.639), not (0.084), probably (0.081), still (0.074), fucking (0.018) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | already (0.811), probably (0.058), still (0.039), not (0.028), definitely (0.012) | [MASK] (10.869), coven (10.950), ##not (10.955), occupy (10.958), not (10.963) |
| Inv-Unigram | . (0.101), the (0.026), , (0.022), " (0.015), of (0.015) | [MASK] (1.078), [SEP] (1.842), [CLS] (1.866), . (1.947), ##´ (1.957) |
| Inv-Simplex | already (0.636), probably (0.087), not (0.078), still (0.059), fucking (0.024) | [SEP] (0.856), ##9 (0.906), soldiers (0.910), ##8 (0.912), ##7 (0.913) |

Even if you did find this vampire cat, he’d tear you apart! If he got your girl, she’s **surely** dead!” I shook him off and squeezed between two dancing nymphs, getting almost to the edge of the dance floor.

Pool index 2179; focal input position 26.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | surely (0.990), certainly (0.004), likely (0.002), probably (0.001), sure (0.001) | surely (0.000), certainly (1.026), obviously (1.071), undoubtedly (1.133), [unused566] (1.135) |
| MASK | already (0.639), not (0.084), probably (0.081), still (0.074), fucking (0.018) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | already (0.659), probably (0.100), not (0.084), still (0.033), all (0.019) | [MASK] (10.322), much (10.361), she (10.364), to (10.365), her (10.372) |
| Inv-Unigram | . (0.176), , (0.165), of (0.092), the (0.046), a (0.039) | [MASK] (1.724), [SEP] (2.230), ##‘ (2.281), 禾 (2.287), ##宣 (2.289) |
| Inv-Simplex | already (0.659), probably (0.080), not (0.071), still (0.057), fucking (0.022) | ##宣 (0.882), ය (0.886), 禾 (0.887), 事 (0.890), ##´ (0.890) |

## SWORDS swap: human score=0.00

You wouldn't believe half of the shit I've seen, even when I was straight. It was a Friday **night.** Rachel and I went out to dinner, and when we finished, she saw that there was a message on her cell phone.

Pool index 2103; focal input position 25.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | night (0.997), evening (0.001), weekend (0.001), date (0.000), day (0.000) | night (0.000), evening (0.883), day (0.931), morning (1.018), afternoon (1.054) |
| MASK | night (0.883), afternoon (0.057), evening (0.040), morning (0.018), dinner (0.000) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | . (0.569), i (0.218), me (0.110), ' (0.012), was (0.008) | [SEP] (11.487), magic (11.506), [MASK] (11.509), ritual (11.511), lines (11.513) |
| Inv-Unigram | , (0.085), . (0.063), in (0.033), : (0.028), the (0.021) | [MASK] (1.449), [SEP] (2.092), ァ (2.157), 禾 (2.163), ##\ (2.168) |
| Inv-Simplex | night (0.903), afternoon (0.044), evening (0.037), morning (0.015), dinner (0.000) | [SEP] (0.855), ##9 (0.902), 1986 (0.903), 1982 (0.903), 1993 (0.905) |

You wouldn't believe half of the shit I've seen, even when I was straight. It was a Friday **gloom** Rachel and I went out to dinner, and when we finished, she saw that there was a message on her cell phone.

Pool index 2207; focal input position 25.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | gloom (0.779), day (0.091), night (0.030), late (0.027), friday (0.007) | gloom (0.000), sadness (1.095), [unused162] (1.098), [unused145] (1.101), [unused29] (1.101) |
| MASK | night (0.883), afternoon (0.057), evening (0.040), morning (0.018), dinner (0.000) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | night (0.897), afternoon (0.049), evening (0.034), morning (0.018), dinner (0.000) | [MASK] (9.864), [SEP] (9.886), [CLS] (9.887), circus (9.891), ##zo (9.896) |
| Inv-Unigram | . (0.044), ) (0.025), the (0.019), " (0.012), , (0.011) | [CLS] (4.535), [MASK] (4.592), [SEP] (4.710), muttered (4.740), was (4.756) |
| Inv-Simplex | night (0.897), afternoon (0.048), evening (0.038), morning (0.016), dinner (0.000) | [SEP] (0.874), . (0.953), [MASK] (0.958), ##9 (0.959), the (0.963) |

## NRB Raw-error example: gold=ORG, Raw=PER

In 2002 , **Knight** paid $ 1.5 million to settle regulatory charges of violations such as not respecting posted quotes .

Pool index 3759; focal input position 4.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | knight (0.989), he (0.001), the (0.000), it (0.000), . (0.000) | knight (0.000), knights (1.015), richard (1.143), soldiers (1.156), 1983 (1.161) |
| MASK | he (0.116), it (0.084), google (0.063), microsoft (0.041), congress (0.018) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | he (0.441), she (0.043), it (0.010), they (0.009), the (0.007) | [MASK] (10.547), awards (10.620), award (10.631), trophy (10.646), trophies (10.649) |
| Inv-Unigram | . (0.132), the (0.028), " (0.016), , (0.015), and (0.010) | [MASK] (0.634), [SEP] (1.524), ##´ (1.691), ##\ (1.693), ය (1.696) |
| Inv-Simplex | he (0.106), it (0.096), google (0.068), microsoft (0.042), congress (0.016) | [MASK] (0.498), [SEP] (1.122), ##´ (1.221), 禾 (1.225), 事 (1.227) |

## NRB Raw-error example: gold=PER, Raw=ORG

By 1923 **Coventry** was one of the most consistent full forwards in the league and would remain the club 's leading goal kicker for the next five seasons , as well as playing in three losing grand final sides .

Pool index 3906; focal input position 3.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | coventry (0.996), he (0.001), his (0.000), ##e (0.000), morris (0.000) | coventry (0.000), birmingham (0.994), warwickshire (1.013), [unused439] (1.040), [unused613] (1.040) |
| MASK | he (0.893), smith (0.002), brown (0.002), she (0.001), anderson (0.001) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | he (0.923), smith (0.004), watts (0.001), williams (0.001), dalton (0.001) | summer (10.312), jefferson (10.313), towers (10.318), ##御 (10.318), carter (10.319) |
| Inv-Unigram | he (0.787), smith (0.005), brown (0.003), wilson (0.002), williams (0.002) | [MASK] (0.989), [SEP] (1.824), ##´ (1.868), [CLS] (1.877), ᆼ (1.880) |
| Inv-Simplex | he (0.857), brown (0.002), smith (0.002), kelly (0.001), anderson (0.001) | ##宣 (0.817), ය (0.829), 禾 (0.831), 事 (0.833), 史 (0.837) |

## NRB Raw-error example: gold=ORG, Raw=LOC

Its proponents counter that the **Duluth** model is effective and makes best use of scarce resources .

Pool index 3737; focal input position 6.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | duluth (0.967), minneapolis (0.002), minnesota (0.001), portage (0.001), city (0.001) | duluth (0.000), [unused266] (1.114), [unused304] (1.115), [unused613] (1.115), [unused162] (1.115) |
| MASK | new (0.019), current (0.010), economic (0.010), alternative (0.009), latter (0.006) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | new (0.020), alternative (0.012), economic (0.010), current (0.009), proposed (0.007) | [MASK] (11.261), [CLS] (11.295), [SEP] (11.399), phoenix (11.411), many (11.413) |
| Inv-Unigram | new (0.005), project (0.004), alternative (0.004), current (0.004), consensus (0.004) | [MASK] (0.756), [SEP] (1.600), [CLS] (1.713), ##´ (1.755), ##& (1.755) |
| Inv-Simplex | new (0.014), economic (0.009), alternative (0.009), current (0.008), resource (0.007) | ##宣 (0.829), ය (0.840), 禾 (0.843), 事 (0.843), 史 (0.846) |

## NRB Raw-error example: gold=PER, Raw=ORG

In the final fixture of their tour **Shrewsbury** scored another double century to finish with 721 runs at 65.54 , 500 more than anyone else .

Pool index 3828; focal input position 8.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | shrewsbury (0.872), the (0.030), they (0.019), he (0.005), shropshire (0.005) | shrewsbury (0.000), shropshire (1.015), [unused128] (1.016), [unused251] (1.017), [unused548] (1.017) |
| MASK | he (0.850), they (0.023), she (0.016), australia (0.002), england (0.001) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | he (0.884), she (0.012), they (0.010), smith (0.001), miller (0.001) | [MASK] (10.462), they (10.533), she (10.550), replace (10.559), friendly (10.563) |
| Inv-Unigram | . (0.107), the (0.033), , (0.018), and (0.012), of (0.010) | [MASK] (0.654), [SEP] (1.565), [CLS] (1.680), 禾 (1.712), ャ (1.714) |
| Inv-Simplex | he (0.871), they (0.012), she (0.010), australia (0.001), taylor (0.001) | [MASK] (0.694), [SEP] (1.031), ##´ (1.051), 禾 (1.054), ය (1.056) |


## Honest synthesis and reproducibility

Read spelling suppression, held-out discourse preservation, identity decoding, human judgments and fixed-head behavior together. A low self-echo rate does not prove erased lexical information; low probe accuracy can also reflect destroyed meaning. High initialization cosine does not prove uniqueness. Distance from the token table does not establish adversariality, and the simplex convex hull is not a guarantee of natural language validity. If Simplex and free inversion have unequal fidelity, their semantic gap does not isolate the effect of off-manifold directions.

Drop0.3 applies standard inverted coordinate dropout to the word embedding,4 independent draws. The reported representation is their mean hidden trajectory; physics is averaged per draw and held-out columns are evaluated per draw. Thus this stochastic ensemble is not claimed to be one coherent single-vector network trajectory. Its qualitative top list, if inspected, is one actual draw. The dropout baseline follows the embedding-dropout idea of [Zhou et al., ACL2019](https://aclanthology.org/P19-1328/), not their complete BERT-large lexical-substitution system.

No old project file or experiment is modified. Resolved nominal stage configs, selected effective parameters, runtime budget, exact counts, selection IDs, full-vocabulary reference distributions, optimized inputs, all seven layer states, optimizer curves, simplex weights, raw-head and probe states, predictions and qualitative selections remain in this directory. Variant aggregates and stage checkpoints are resumable; redundant finished per-batch shards are removed only after aggregate checkpoints exist.

Stage times(seconds): {"prepare": 37.74538663029671, "calibrate": 270.27802523225546, "references": 26.144059863872826, "controls": 275.85959300398827, "ablations": 247.30721653671935, "inversion": 7941.090017465409, "raw_features": 40.94437653105706, "heads": 64.33165236283094, "physics": 13.263007306028157, "external": 76.32100542774424, "zero_retrain": 1.9172654091380537, "identity": 19.802118035033345, "ablation_scores": 0.5514714340679348, "qualitative": 0.4193826140835881, "report": 1.2071388172917068}. Stage sum before reporting: 2.50h. Budget details: {"initial_projected_hours": 2.0885575129430958, "final_projected_hours": 2.0885575129430958, "cap_factor": 1.0, "measured_seconds_per_length_work_unit": 0.0008575608243704091, "calibration_compute_seconds": 269.01997641613707, "calibration_actual_finite": true, "lr_backoff_once": false, "unchanged": {"inversion_variants": 5, "steps": 40, "target_cap": 4}, "note": "Only sentence/group caps shrink if initial projection exceeds4h; ALL eligible single-piece SCWS same-word pairs remain. Projected time includes measured Stage0 and a20-minute analysis/head reserve."}.

Evaluation correction: MLP heads are evaluated in eval mode with dropout disabled. Typing predictions and dependent qualitative/report outputs were recomputed from cached features (4.2 seconds); no models were retrained or inversions repeated. Original full-run wall time: 2.85 hours; report regeneration does not count idle time as experiment runtime.
