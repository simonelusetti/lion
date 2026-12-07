# Rank and scale controls for the cached Fisher experiment

**Verdict:** The Fisher advantage is stronger with a linear head and does not clearly persist with the nonlinear head. This is not a consistent architecture-independent Fisher-specific gain.

Primary comparison fixed from the original result: **layer8, rank256**. Fisher minus PCA: SemCor Rlex **+0.0328** (95% word-bootstrap CI +0.0293 to +0.0367); SWORDS AUROC **+2.40pp**; SCWS rho **+0.0368**. NRB macro-F1: linear **+9.97 ± 0.06pp**; MLP **+2.62 ± 2.38pp** (paired seed SE).

Lower Rlex indicates less lexical confounding; higher SWORDS/SCWS indicates better alignment with human judgments. These outcomes must be read jointly. Twice-the-SE flags across the three seeds are descriptive optimizer/initialization checks, not population significance tests or uncertainty over test examples.

## Table 1: rank-matched geometry

Exactly the cached full1358-word SemCor comparison, full SWORDS and all2003 SCWS pairs. Rlex CIs use the same500 target-word resamples. RandomTopK averages three fixed bases; its Rlex CI averages the three bootstrap statistics within each shared resample. Rho columns are coefficients, not percentages. Per-basis values and basis SDs are saved.

| layer | arm | Rlex_95CI | SWORDS_AUROC | SWORDS_Spearman | SCWS_Spearman | SCWS_different_word_Spearman |
|---|---|---|---|---|---|---|
| 6.0000 | Raw | 0.3018 [0.2880, 0.3163] | 0.9128 | 0.4736 | 0.6971 | 0.6395 |
| 6.0000 | FisherTopK_k128 | 0.2300 [0.2155, 0.2438] | 0.9123 | 0.4620 | 0.6898 | 0.6295 |
| 6.0000 | PCATopK_k128 | 0.1743 [0.1587, 0.1899] | 0.8989 | 0.4526 | 0.6486 | 0.5760 |
| 6.0000 | FisherTopK_k256 | 0.2697 [0.2563, 0.2825] | 0.9196 | 0.4726 | 0.7055 | 0.6499 |
| 6.0000 | PCATopK_k256 | 0.2518 [0.2379, 0.2656] | 0.9089 | 0.4706 | 0.6831 | 0.6179 |
| 6.0000 | FisherTopK_k384 | 0.2867 [0.2733, 0.2997] | 0.9211 | 0.4739 | 0.7094 | 0.6562 |
| 6.0000 | PCATopK_k384 | 0.2777 [0.2638, 0.2918] | 0.9127 | 0.4740 | 0.6922 | 0.6310 |
| 6.0000 | FisherMetric_norm_a0.25 | 0.2746 [0.2607, 0.2883] | 0.9192 | 0.4765 | 0.6974 | 0.6397 |
| 6.0000 | FisherMetric_norm_a0.25_RawRMS | 0.2746 [0.2607, 0.2883] | 0.9192 | 0.4765 | 0.6974 | 0.6397 |
| 6.0000 | FisherMetric_norm_a0.5 | 0.2433 [0.2288, 0.2575] | 0.9149 | 0.4684 | 0.6464 | 0.5786 |
| 6.0000 | FisherMetric_norm_a0.5_RawRMS | 0.2433 [0.2288, 0.2575] | 0.9149 | 0.4684 | 0.6464 | 0.5786 |
| 6.0000 | RandomTopK_k256 | 0.3039 [0.2905, 0.3179] | 0.9039 | 0.4564 | 0.6604 | 0.5912 |
| 8.0000 | Raw | 0.2097 [0.1954, 0.2247] | 0.8867 | 0.4610 | 0.6784 | 0.6161 |
| 8.0000 | FisherTopK_k128 | 0.1621 [0.1461, 0.1760] | 0.8908 | 0.4510 | 0.6852 | 0.6302 |
| 8.0000 | PCATopK_k128 | 0.0980 [0.0802, 0.1146] | 0.8636 | 0.4391 | 0.6328 | 0.5620 |
| 8.0000 | FisherTopK_k256 | 0.1964 [0.1818, 0.2104] | 0.8994 | 0.4617 | 0.7045 | 0.6517 |
| 8.0000 | PCATopK_k256 | 0.1636 [0.1483, 0.1794] | 0.8754 | 0.4492 | 0.6677 | 0.6026 |
| 8.0000 | FisherTopK_k384 | 0.2080 [0.1938, 0.2219] | 0.8994 | 0.4616 | 0.7014 | 0.6471 |
| 8.0000 | PCATopK_k384 | 0.1892 [0.1746, 0.2045] | 0.8802 | 0.4527 | 0.6758 | 0.6124 |
| 8.0000 | FisherMetric_norm_a0.25 | 0.1870 [0.1722, 0.2014] | 0.8936 | 0.4626 | 0.6866 | 0.6289 |
| 8.0000 | FisherMetric_norm_a0.25_RawRMS | 0.1870 [0.1722, 0.2014] | 0.8936 | 0.4626 | 0.6866 | 0.6289 |
| 8.0000 | FisherMetric_norm_a0.5 | 0.1512 [0.1353, 0.1656] | 0.8776 | 0.4495 | 0.6242 | 0.5534 |
| 8.0000 | FisherMetric_norm_a0.5_RawRMS | 0.1512 [0.1353, 0.1656] | 0.8776 | 0.4495 | 0.6242 | 0.5534 |
| 8.0000 | RandomTopK_k256 | 0.2120 [0.1977, 0.2269] | 0.8763 | 0.4470 | 0.6424 | 0.5720 |
| 10.0000 | Raw | 0.1336 [0.1164, 0.1497] | 0.8541 | 0.4377 | 0.6522 | 0.5916 |
| 10.0000 | FisherTopK_k128 | 0.1411 [0.1250, 0.1561] | 0.8497 | 0.4178 | 0.6622 | 0.6107 |
| 10.0000 | PCATopK_k128 | 0.0463 [0.0267, 0.0631] | 0.8257 | 0.4042 | 0.5895 | 0.5253 |
| 10.0000 | FisherTopK_k256 | 0.1554 [0.1400, 0.1703] | 0.8659 | 0.4351 | 0.6897 | 0.6380 |
| 10.0000 | PCATopK_k256 | 0.0934 [0.0759, 0.1097] | 0.8391 | 0.4174 | 0.6346 | 0.5735 |
| 10.0000 | FisherTopK_k384 | 0.1537 [0.1376, 0.1687] | 0.8661 | 0.4372 | 0.6946 | 0.6448 |
| 10.0000 | PCATopK_k384 | 0.1146 [0.0971, 0.1310] | 0.8440 | 0.4240 | 0.6467 | 0.5856 |
| 10.0000 | FisherMetric_norm_a0.25 | 0.1251 [0.1091, 0.1414] | 0.8549 | 0.4339 | 0.6532 | 0.5948 |
| 10.0000 | FisherMetric_norm_a0.25_RawRMS | 0.1251 [0.1091, 0.1414] | 0.8549 | 0.4339 | 0.6532 | 0.5948 |
| 10.0000 | FisherMetric_norm_a0.5 | 0.0485 [0.0246, 0.0703] | 0.8111 | 0.3893 | 0.4678 | 0.3862 |
| 10.0000 | FisherMetric_norm_a0.5_RawRMS | 0.0485 [0.0246, 0.0703] | 0.8111 | 0.3893 | 0.4678 | 0.3862 |
| 10.0000 | RandomTopK_k256 | 0.1369 [0.1203, 0.1527] | 0.8483 | 0.4297 | 0.6228 | 0.5591 |

## Table 2: linear entity typing

Macro-F1%, mean ± SE over the same three seeds0/1/2. Full original CoNLL train population; C=1 and the exact parent L2 solver/penalty. Raw and unit-scale FisherTopK rows are reused unchanged from the parent run. PCA, random and normalized-Fisher controls are newly fitted. Random metrics are averaged across the three bases WITHIN each seed, then the SE uses the three seed means.

| layer | arm | nrb | wts | conll_test | wnut |
|---|---|---|---|---|---|
| 6 | Raw | 52.54 ± 0.05 | 87.05 ± 0.03 | 89.45 ± 0.00 | 47.68 ± 0.07 |
| 6 | FisherTopK_k128 | 50.56 ± 0.03 | 88.87 ± 0.04 | 86.84 ± 0.00 | 49.53 ± 0.06 |
| 6 | PCATopK_k128 | 40.63 ± 0.01 | 87.23 ± 0.08 | 87.78 ± 0.01 | 47.71 ± 0.04 |
| 6 | FisherTopK_k256 | 57.59 ± 0.06 | 90.54 ± 0.02 | 88.68 ± 0.02 | 50.36 ± 0.08 |
| 6 | PCATopK_k256 | 46.75 ± 0.03 | 86.86 ± 0.01 | 88.85 ± 0.01 | 47.32 ± 0.04 |
| 6 | FisherTopK_k384 | 56.57 ± 0.04 | 90.00 ± 0.02 | 89.41 ± 0.03 | 49.14 ± 0.08 |
| 6 | PCATopK_k384 | 50.95 ± 0.05 | 88.54 ± 0.02 | 89.22 ± 0.01 | 49.70 ± 0.00 |
| 6 | RandomTopK_k256 | 46.39 ± 0.00 | 86.72 ± 0.03 | 87.28 ± 0.00 | 46.55 ± 0.03 |
| 6 | FisherMetric_norm_a0.25 | 52.63 ± 0.05 | 87.24 ± 0.05 | 89.47 ± 0.01 | 47.47 ± 0.11 |
| 6 | FisherMetric_norm_a0.25_RawRMS | 52.72 ± 0.01 | 87.26 ± 0.06 | 89.50 ± 0.01 | 47.34 ± 0.12 |
| 6 | FisherMetric_norm_a0.5 | 53.08 ± 0.03 | 87.47 ± 0.02 | 89.58 ± 0.02 | 47.90 ± 0.07 |
| 6 | FisherMetric_norm_a0.5_RawRMS | 53.55 ± 0.04 | 87.61 ± 0.04 | 89.63 ± 0.01 | 48.49 ± 0.03 |
| 8 | Raw | 61.66 ± 0.06 | 89.31 ± 0.06 | 89.55 ± 0.01 | 47.35 ± 0.05 |
| 8 | FisherTopK_k128 | 68.43 ± 0.05 | 92.15 ± 0.12 | 87.63 ± 0.01 | 46.87 ± 0.06 |
| 8 | PCATopK_k128 | 60.70 ± 0.03 | 90.77 ± 0.00 | 88.55 ± 0.01 | 48.63 ± 0.02 |
| 8 | FisherTopK_k256 | 70.02 ± 0.01 | 92.12 ± 0.08 | 89.73 ± 0.02 | 48.02 ± 0.06 |
| 8 | PCATopK_k256 | 60.05 ± 0.05 | 89.69 ± 0.01 | 89.80 ± 0.01 | 50.86 ± 0.02 |
| 8 | FisherTopK_k384 | 67.51 ± 0.05 | 92.11 ± 0.05 | 89.66 ± 0.02 | 50.44 ± 0.01 |
| 8 | PCATopK_k384 | 61.58 ± 0.02 | 90.81 ± 0.03 | 90.21 ± 0.02 | 49.48 ± 0.01 |
| 8 | RandomTopK_k256 | 60.52 ± 0.01 | 89.76 ± 0.01 | 88.53 ± 0.01 | 48.25 ± 0.03 |
| 8 | FisherMetric_norm_a0.25 | 62.64 ± 0.05 | 89.89 ± 0.00 | 89.66 ± 0.02 | 47.86 ± 0.06 |
| 8 | FisherMetric_norm_a0.25_RawRMS | 62.59 ± 0.07 | 90.02 ± 0.10 | 89.61 ± 0.02 | 48.05 ± 0.04 |
| 8 | FisherMetric_norm_a0.5 | 63.89 ± 0.02 | 90.67 ± 0.04 | 89.88 ± 0.02 | 48.85 ± 0.04 |
| 8 | FisherMetric_norm_a0.5_RawRMS | 65.11 ± 0.03 | 91.27 ± 0.04 | 90.14 ± 0.01 | 49.59 ± 0.03 |
| 10 | Raw | 56.74 ± 0.08 | 87.29 ± 0.05 | 89.52 ± 0.02 | 47.07 ± 0.03 |
| 10 | FisherTopK_k128 | 62.62 ± 0.03 | 91.06 ± 0.00 | 85.31 ± 0.00 | 48.30 ± 0.03 |
| 10 | PCATopK_k128 | 61.51 ± 0.03 | 90.46 ± 0.03 | 87.20 ± 0.02 | 48.41 ± 0.05 |
| 10 | FisherTopK_k256 | 66.84 ± 0.02 | 88.90 ± 0.01 | 88.40 ± 0.00 | 50.21 ± 0.04 |
| 10 | PCATopK_k256 | 66.60 ± 0.05 | 92.56 ± 0.05 | 88.98 ± 0.01 | 51.13 ± 0.01 |
| 10 | FisherTopK_k384 | 62.39 ± 0.09 | 87.83 ± 0.06 | 89.91 ± 0.02 | 49.33 ± 0.03 |
| 10 | PCATopK_k384 | 69.36 ± 0.03 | 93.90 ± 0.03 | 89.91 ± 0.00 | 48.65 ± 0.01 |
| 10 | RandomTopK_k256 | 61.30 ± 0.00 | 88.91 ± 0.01 | 87.54 ± 0.02 | 47.05 ± 0.02 |
| 10 | FisherMetric_norm_a0.25 | 58.62 ± 0.11 | 88.67 ± 0.05 | 89.68 ± 0.02 | 47.58 ± 0.05 |
| 10 | FisherMetric_norm_a0.25_RawRMS | 58.64 ± 0.16 | 88.59 ± 0.04 | 89.67 ± 0.02 | 47.49 ± 0.12 |
| 10 | FisherMetric_norm_a0.5 | 60.20 ± 0.12 | 89.97 ± 0.08 | 89.98 ± 0.01 | 47.42 ± 0.04 |
| 10 | FisherMetric_norm_a0.5_RawRMS | 62.21 ± 0.11 | 91.39 ± 0.13 | 90.27 ± 0.02 | 49.01 ± 0.13 |

## Table 3: nonlinear entity typing

New MLP for every arm: din->256->5, ReLU, dropout0.1, AdamW lr0.001, weight decay0.01, batch2048, gradient clip1.0. At most20 epochs, patience3, selected independently per arm on held-out five-class macro-F1. One fixed10% split of unique token-ID sentence groups keeps duplicate sentences together. All arms use 174,329 fit examples and 18,748 validation examples. These MLP absolute scores use90% of original training data, whereas linear heads use100%; the Fisher/PCA comparison is matched WITHIN each head family.

Independent heads are tensorized by input dimension using the existing tagger.ensemble implementation. Conditions of the same dimension share seed initialization, original order and dropout random numbers. Each head keeps its own best validation checkpoint and stopping epoch. Random again averages bases within seed; no probability ensemble is introduced.

| layer | arm | nrb | wts | conll_test | wnut |
|---|---|---|---|---|---|
| 6 | Raw | 60.58 ± 0.62 | 93.79 ± 0.46 | 92.48 ± 0.17 | 53.75 ± 0.52 |
| 6 | FisherMetric_norm_a0.5 | 60.03 ± 0.84 | 93.58 ± 1.16 | 92.47 ± 0.12 | 53.65 ± 0.21 |
| 6 | PCATopK_k256 | 50.78 ± 0.24 | 92.15 ± 0.38 | 92.69 ± 0.10 | 52.36 ± 0.35 |
| 6 | FisherTopK_k256 | 59.23 ± 0.40 | 92.29 ± 0.26 | 92.23 ± 0.15 | 54.41 ± 0.20 |
| 6 | RandomTopK_k256 | 51.25 ± 0.43 | 91.12 ± 0.10 | 91.66 ± 0.08 | 53.38 ± 0.29 |
| 6 | FisherTopK_k384 | 58.63 ± 1.28 | 92.09 ± 0.48 | 92.29 ± 0.20 | 53.57 ± 0.21 |
| 8 | Raw | 64.79 ± 0.38 | 93.59 ± 0.14 | 92.79 ± 0.01 | 55.28 ± 0.10 |
| 8 | FisherMetric_norm_a0.5 | 69.12 ± 1.48 | 93.77 ± 0.88 | 92.44 ± 0.05 | 55.33 ± 0.72 |
| 8 | PCATopK_k256 | 63.90 ± 1.20 | 93.38 ± 0.47 | 92.92 ± 0.21 | 55.39 ± 0.52 |
| 8 | FisherTopK_k256 | 66.51 ± 1.18 | 92.43 ± 0.73 | 92.81 ± 0.09 | 54.20 ± 0.52 |
| 8 | RandomTopK_k256 | 63.53 ± 0.11 | 92.91 ± 0.28 | 92.19 ± 0.15 | 54.60 ± 0.13 |
| 8 | FisherTopK_k384 | 61.50 ± 1.10 | 92.27 ± 0.69 | 92.52 ± 0.08 | 55.27 ± 0.68 |
| 10 | Raw | 65.99 ± 1.81 | 93.19 ± 0.65 | 92.40 ± 0.07 | 55.48 ± 0.55 |
| 10 | FisherMetric_norm_a0.5 | 67.60 ± 0.48 | 92.04 ± 0.38 | 92.20 ± 0.15 | 56.22 ± 0.69 |
| 10 | PCATopK_k256 | 66.26 ± 1.05 | 93.73 ± 0.26 | 92.48 ± 0.04 | 54.82 ± 0.45 |
| 10 | FisherTopK_k256 | 68.32 ± 1.47 | 92.78 ± 0.62 | 92.21 ± 0.14 | 53.72 ± 0.10 |
| 10 | RandomTopK_k256 | 63.08 ± 0.25 | 91.26 ± 0.43 | 91.73 ± 0.05 | 53.90 ± 0.07 |
| 10 | FisherTopK_k384 | 65.47 ± 0.24 | 92.48 ± 0.38 | 92.47 ± 0.13 | 54.98 ± 0.29 |

## Paired Fisher minus rank-matched PCA

Negative Rlex differences favor Fisher. Positive human-score and F1 differences favor Fisher. All ranks are matched exactly; Fisher384 versus PCA256 is not counted as a rank-matched MLP contrast.

| layer | rank | Fisher_minus_PCA_Rlex | CI_low | CI_high | SWORDS_AUROC | SCWS_Spearman | SCWS_different_word_Spearman |
|---|---|---|---|---|---|---|---|
| 6.0000 | 128.0000 | 0.0557 | 0.0506 | 0.0617 | 0.0134 | 0.0411 | 0.0534 |
| 6.0000 | 256.0000 | 0.0179 | 0.0151 | 0.0212 | 0.0107 | 0.0224 | 0.0320 |
| 6.0000 | 384.0000 | 0.0090 | 0.0070 | 0.0111 | 0.0084 | 0.0171 | 0.0253 |
| 8.0000 | 128.0000 | 0.0641 | 0.0584 | 0.0707 | 0.0272 | 0.0524 | 0.0682 |
| 8.0000 | 256.0000 | 0.0328 | 0.0293 | 0.0367 | 0.0240 | 0.0368 | 0.0492 |
| 8.0000 | 384.0000 | 0.0188 | 0.0162 | 0.0218 | 0.0192 | 0.0256 | 0.0347 |
| 10.0000 | 128.0000 | 0.0948 | 0.0877 | 0.1022 | 0.0240 | 0.0727 | 0.0854 |
| 10.0000 | 256.0000 | 0.0620 | 0.0573 | 0.0670 | 0.0268 | 0.0550 | 0.0645 |
| 10.0000 | 384.0000 | 0.0391 | 0.0355 | 0.0429 | 0.0220 | 0.0478 | 0.0592 |

| head | layer | rank | NRB_F1_gain_pp | paired_seed_SE_pp |
|---|---|---|---|---|
| linear | 6.0000 | 128.0000 | 9.9304 | 0.0235 |
| linear | 6.0000 | 256.0000 | 10.8347 | 0.0381 |
| linear | 6.0000 | 384.0000 | 5.6205 | 0.0434 |
| linear | 8.0000 | 128.0000 | 7.7273 | 0.0627 |
| linear | 8.0000 | 256.0000 | 9.9679 | 0.0586 |
| linear | 8.0000 | 384.0000 | 5.9273 | 0.0407 |
| linear | 10.0000 | 128.0000 | 1.1139 | 0.0468 |
| linear | 10.0000 | 256.0000 | 0.2417 | 0.0334 |
| linear | 10.0000 | 384.0000 | -6.9752 | 0.1007 |
| MLP | 6.0000 | 256.0000 | 8.4508 | 0.4645 |
| MLP | 8.0000 | 256.0000 | 2.6167 | 2.3762 |
| MLP | 10.0000 | 256.0000 | 2.0579 | 2.3232 |

## Scale, reuse and limits

FisherMetric_norm divides G by trace(G)/768, adds1e-4 I, then uses powers0.25/0.5. The _RawRMS arm additionally multiplies every feature by ONE scalar fitted from full CoNLL train, matching Raw RMS L2 norm (sqrt(mean squared vector norm)). Arithmetic mean L2 norms are recorded too. No per-example normalization or feature-wise whitening is used. Matching global scale removes a scalar regularization confound; directional regularization remains anisotropic, so it does not make the entire L2 penalty equivalent to Raw.

Positive uniform scalings leave cosine geometry invariant. Normalized-Fisher/RMS geometry therefore reuses the corresponding parent Fisher power results. Raw/FisherTopK geometry points are reused, while paired bootstrap contrasts are recomputed from cached features. All other geometry is computed from cached features. No BERT forward pass, no Fisher estimation, no original file was overwritten.

All typing datasets, gold focal boundaries and label mappings are identical to the parent: NRB/WTS macro-F1 over PER/LOC/ORG; CoNLL/WNUT over O/PER/LOC/ORG/MISC. Surrounding NRB/WTS O placeholders remain unlabelled. These are gold-boundary typing F1 scores, not end-to-end NER span F1. The source Fisher numerical validation had30/32 directions within10%; the same cached estimate and its remaining numerical uncertainty are inherited.

Per-basis/per-seed CSVs, paired gains, model states, MLP histories/selection, predictions, split indices and normalization diagnostics are saved here. Random bases use fixed Gaussian-QR seeds420/421/422 and unit-scale orthonormal columns. Raw/PCATopK/FisherTopK comparisons keep the stated feature scales. No control arm is selected using a test set.

Optimization limits: 2/90 newly fitted linear heads missed the parent's declared gradient tolerance; details are in linear_optimization.csv. 40/72 MLP heads reached epoch20; selected/stopping epochs and validation histories are saved. Random seed SE does not include uncertainty over the three fixed projection bases.

Stage times (seconds): {"prepare": 10.307620521169156, "geometry": 24.745967898052186, "linear": 747.8442141842097, "mlp": 110.04957383032888}. Stage sum before reporting: 14.9 minutes.
