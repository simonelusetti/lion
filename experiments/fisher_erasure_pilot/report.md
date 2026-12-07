# Curved pullback-Fisher erasure pilot

## Numerical validation and scope

Mandatory reference checks: **PASS**, 183/183. Validation alone uses float64 and unit-norm random directions, explicitly approved on 2026-12-04; all production BERT, Fisher, solver and erasure tensors are float32. Eager attention, TF32 disabled. Original FP32 failures are retained in numerical_debug/.

Official CoNLL-2003 train/validation/test, uncased BERT, layers6/10/12. At most one single-piece focal word per sentence per task; exact input strings are disjoint between Fit/Audit/Eval. Actual counts and label distributions are in data/manifest.json. Guiding/control models use Fit only. Fresh linear/MLP audit models use erased Audit-Train only, with three seeds; all leakage measurements below use Eval.

## Execution validity

Fit-only eta calibration reached the requested median stopping range in **0/84 arms**. Unmet cases are protocol limitations and remain flagged; they must not be interpreted as matched step resolution. The averaged Fisher exceeded its 5% directional-error target in **9/9 settings**.

These are the corrected Stage2 results. The initial nonlinear run was invalidated by CG gradient aliasing and is retained under numerical_debug/invalid_stage2_cg_alias/. Stage1 was unaffected. The corrected solver clones its residual; trust norms use the centered directional Fisher scalar. A known-SPD solution/input-preservation check is saved in cg_validation.json.

Eight CG iterations left per-arm median relative residuals ranging from **0.327 to 3.058**. These are poorly converged inverse solves, not precise natural-gradient solutions. Together with failed step-resolution calibration and the global-Fisher approximation error, this makes the nonlinear curvature comparison inconclusive. The valid linear stage is separate.

## Stage 0 telemetry

All eight requested quantiles, p90/p10 and near-zero shares are in stage0_telemetry.csv. Entropy is unmasked MLM entropy, not masked-word entropy.

| Layer | Task | Curvature p10 | p50 | p90 | Share <1e-8 | T=2 triggered |
|---|---|---:|---:|---:|---:|---|
| 10 | capitalized | 4.49e-06 | 0.000355 | 0.0127 | 0.0% | no |
| 10 | coarse_POS | 1.08e-05 | 0.00105 | 0.0241 | 0.0% | no |
| 10 | plurality | 9.47e-05 | 0.00257 | 0.0561 | 0.0% | no |
| 12 | capitalized | 5.26e-06 | 0.000354 | 0.0121 | 0.1% | no |
| 12 | coarse_POS | 1.61e-05 | 0.00154 | 0.0276 | 0.0% | no |
| 12 | plurality | 0.00025 | 0.00535 | 0.0768 | 0.0% | no |
| 6 | capitalized | 1.67e-06 | 0.000142 | 0.00668 | 0.2% | no |
| 6 | coarse_POS | 2.56e-06 | 0.00034 | 0.011 | 0.1% | no |
| 6 | plurality | 1.37e-05 | 0.000355 | 0.00621 | 0.0% | no |

| Pair | Metric T | Global top-K | Retained mass | Maximum directional relative error |
|---|---:|---:|---:|---:|
| layer10_capitalized | 1.0 | 64 | 0.98945 | 22.18% |
| layer10_coarse_POS | 1.0 | 64 | 0.94667 | 24.03% |
| layer10_plurality | 1.0 | 64 | 0.96338 | 19.30% |
| layer12_capitalized | 1.0 | 64 | 0.98945 | 18.78% |
| layer12_coarse_POS | 1.0 | 64 | 0.94667 | 19.08% |
| layer12_plurality | 1.0 | 64 | 0.96338 | 17.13% |
| layer6_capitalized | 1.0 | 64 | 0.98945 | 16.77% |
| layer6_coarse_POS | 1.0 | 64 | 0.94667 | 23.66% |
| layer6_plurality | 1.0 | 64 | 0.96338 | 19.00% |

The global matrix is the specified top-32 centered-Jacobian approximation, expanded to top64 if its maximum discrepancy on 16 exact directional checks exceeds 5%. An inaccurate top64 approximation is flagged and prevents an affirmative curvature-vs-anisotropy verdict. It is not silently described as the exact full Fisher.

## Stage 1 linear erasure

Full values, token SEs, median/p90 bootstrap SEs, fresh-audit F1/AUROC, frozen control F1/accuracy/retention, guardedness and NER KL: stage1_linear.csv. p99 winsorized and T=2 arms are descriptive appendices in that CSV.

| Layer | Task | Arm | Audit linear acc | Audit MLP acc | Mean MLM KL ± row SE | Median / p90 | Top1 agreement | Control F1: chunk/POS/NER | NER KL |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | capitalized | Raw | 93.17% | 94.30% | 0 ± 0 | 0 / 0 | 100.0% | 87.2 / 79.6 / 88.3 | 0 |
| 10 | capitalized | MeanProj | 59.05% | 92.29% | 0.05882 ± 0.004 | 0.00243 / 0.125 | 97.2% | 77.7 / 64.0 / 59.7 | 1.13 |
| 10 | capitalized | LEACE | 59.09% | 92.78% | 0.04584 ± 0.0033 | 0.00188 / 0.0979 | 97.4% | 82.4 / 72.4 / 68.0 | 0.717 |
| 10 | capitalized | Curved-Fisher LEACE | 59.04% | 92.17% | 0.06527 ± 0.0063 | 0.00246 / 0.102 | 97.7% | 69.1 / 62.0 / 61.9 | 2.91 |
| 10 | capitalized | Unc-Affine Curved-Fisher | 59.02% | 92.26% | 0.05918 ± 0.0058 | 0.00273 / 0.092 | 97.6% | 69.1 / 62.9 / 59.9 | 2.88 |
| 10 | coarse_POS | Raw | 90.05% | 91.43% | 0 ± 0 | 0 / 0 | 100.0% | 85.9 / — / 89.6 | 0 |
| 10 | coarse_POS | MeanProj | 49.32% | 83.74% | 0.189 ± 0.0084 | 0.0173 / 0.545 | 91.5% | 45.9 / — / 75.8 | 0.421 |
| 10 | coarse_POS | LEACE | 49.45% | 84.24% | 0.09237 ± 0.005 | 0.00752 / 0.233 | 94.5% | 56.2 / — / 80.2 | 0.266 |
| 10 | coarse_POS | Curved-Fisher LEACE | 49.50% | 84.27% | 0.08726 ± 0.0051 | 0.00986 / 0.197 | 95.5% | 45.1 / — / 76.5 | 0.722 |
| 10 | plurality | Raw | 97.01% | 97.01% | 0 ± 0 | 0 / 0 | 100.0% | 25.0 / — / 79.0 | 0 |
| 10 | plurality | MeanProj | 59.21% | 85.75% | 0.1303 ± 0.0092 | 0.00443 / 0.312 | 92.8% | 25.0 / — / 80.8 | 0.000322 |
| 10 | plurality | LEACE | 59.33% | 86.48% | 0.1253 ± 0.0087 | 0.00387 / 0.34 | 93.0% | 25.0 / — / 80.1 | 0.000147 |
| 10 | plurality | Curved-Fisher LEACE | 59.27% | 85.90% | 0.1744 ± 0.012 | 0.00614 / 0.402 | 91.7% | 25.0 / — / 80.4 | 0.000418 |
| 10 | plurality | Unc-Affine Curved-Fisher | 59.27% | 86.77% | 0.17 ± 0.012 | 0.00803 / 0.415 | 91.4% | 25.0 / — / 79.3 | 0.00047 |
| 12 | capitalized | Raw | 92.70% | 93.67% | 0 ± 0 | 0 / 0 | 100.0% | 86.3 / 79.1 / 87.3 | 0 |
| 12 | capitalized | MeanProj | 58.13% | 90.70% | 0.01449 ± 0.00093 | 0.000756 / 0.0323 | 99.1% | 79.8 / 68.1 / 65.2 | 0.768 |
| 12 | capitalized | LEACE | 58.13% | 90.76% | 0.01387 ± 0.00091 | 0.00072 / 0.0318 | 98.9% | 81.9 / 69.7 / 65.4 | 0.776 |
| 12 | capitalized | Curved-Fisher LEACE | 58.09% | 90.75% | 0.01368 ± 0.0011 | 0.000696 / 0.0272 | 99.4% | 72.7 / 61.0 / 59.0 | 2.73 |
| 12 | capitalized | Unc-Affine Curved-Fisher | 58.09% | 90.75% | 0.01124 ± 0.00091 | 0.000831 / 0.0212 | 99.2% | 72.7 / 60.7 / 59.8 | 2.64 |
| 12 | coarse_POS | Raw | 89.25% | 90.71% | 0 ± 0 | 0 / 0 | 100.0% | 83.4 / — / 89.4 | 0 |
| 12 | coarse_POS | MeanProj | 48.49% | 81.81% | 0.09687 ± 0.0042 | 0.00929 / 0.299 | 94.7% | 44.9 / — / 71.8 | 0.871 |
| 12 | coarse_POS | LEACE | 48.53% | 82.99% | 0.03453 ± 0.0019 | 0.00362 / 0.086 | 97.1% | 54.7 / — / 79.9 | 0.316 |
| 12 | coarse_POS | Curved-Fisher LEACE | 48.50% | 82.09% | 0.04381 ± 0.0029 | 0.00526 / 0.0943 | 97.3% | 45.7 / — / 70.3 | 1.19 |
| 12 | plurality | Raw | 95.60% | 96.39% | 0 ± 0 | 0 / 0 | 100.0% | 25.0 / — / 75.1 | 0 |
| 12 | plurality | MeanProj | 59.62% | 83.08% | 0.1012 ± 0.0062 | 0.00808 / 0.279 | 93.6% | 25.0 / — / 77.3 | 0.00109 |
| 12 | plurality | LEACE | 59.62% | 83.10% | 0.1013 ± 0.0068 | 0.00511 / 0.293 | 93.7% | 25.0 / — / 75.4 | 0.000997 |
| 12 | plurality | Curved-Fisher LEACE | 59.87% | 83.53% | 0.17 ± 0.013 | 0.00884 / 0.409 | 92.3% | 25.0 / — / 73.0 | 0.0029 |
| 12 | plurality | Unc-Affine Curved-Fisher | 59.83% | 83.68% | 0.1678 ± 0.013 | 0.00993 / 0.413 | 92.4% | 25.0 / — / 74.6 | 0.00308 |
| 6 | capitalized | Raw | 93.18% | 94.64% | 0 ± 0 | 0 / 0 | 100.0% | 88.2 / 84.6 / 88.9 | 0 |
| 6 | capitalized | MeanProj | 57.02% | 92.12% | 0.03173 ± 0.0031 | 0.000887 / 0.0461 | 98.2% | 81.5 / 74.4 / 66.7 | 0.769 |
| 6 | capitalized | LEACE | 57.11% | 92.26% | 0.03 ± 0.0028 | 0.000801 / 0.0483 | 98.2% | 84.3 / 76.6 / 66.7 | 0.781 |
| 6 | capitalized | Curved-Fisher LEACE | 57.07% | 91.96% | 0.07927 ± 0.0076 | 0.000823 / 0.0691 | 97.7% | 72.9 / 66.0 / 57.7 | 3.41 |
| 6 | coarse_POS | Raw | 92.17% | 92.80% | 0 ± 0 | 0 / 0 | 100.0% | 88.2 / — / 89.5 | 0 |
| 6 | coarse_POS | MeanProj | 49.01% | 87.66% | 0.1103 ± 0.0072 | 0.00472 / 0.246 | 94.1% | 55.1 / — / 79.7 | 0.287 |
| 6 | coarse_POS | LEACE | 48.80% | 88.15% | 0.06984 ± 0.005 | 0.00274 / 0.133 | 94.9% | 64.1 / — / 80.3 | 0.285 |
| 6 | coarse_POS | Curved-Fisher LEACE | 49.13% | 87.95% | 0.07885 ± 0.0063 | 0.00507 / 0.144 | 95.8% | 46.6 / — / 70.2 | 1.01 |
| 6 | plurality | Raw | 98.09% | 98.11% | 0 ± 0 | 0 / 0 | 100.0% | 25.0 / — / 81.9 | 0 |
| 6 | plurality | MeanProj | 57.71% | 90.21% | 0.08273 ± 0.007 | 0.00148 / 0.147 | 95.2% | 25.0 / — / 81.7 | 0.000391 |
| 6 | plurality | LEACE | 57.71% | 90.11% | 0.07189 ± 0.0061 | 0.00142 / 0.139 | 95.4% | 25.0 / — / 80.4 | 0.000492 |
| 6 | plurality | Curved-Fisher LEACE | 57.65% | 90.17% | 0.1011 ± 0.0086 | 0.00188 / 0.218 | 94.5% | 25.0 / — / 82.5 | 0.000636 |

## Stage 2 matched leakage

Curved-Fisher uses its predeclared step20 snapshot as reference. Each competitor uses the actual snapshot closest in independent audit MLP accuracy. Rows outside ±1 pp are unmatched: no comparative ratio or gate success is claimed. No interpolation is used. Complete snapshot metrics and temperature/damping checks are in stage2_pareto.csv and stage2_matched.csv.

| Layer | Task | +LEACE | Arm | Step | Audit acc: linear/MLP | Mean MLM KL ± SE | Median / p90 | Matched | KL ratio arm / Curved ± paired SE | Control F1: chunk/POS/NER | NER KL |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 10 | capitalized | False | Curved-Fisher | 20 | 89.75% / 91.17% | 0.04446 ± 0.0046 | 0.0196 / 0.0865 | True | 1.000 ± 0.000 | 36.4 / 35.3 / 37.7 | 6.42 |
| 10 | capitalized | False | Full-Space MLP | 5 | 90.75% / 91.42% | 0.1887 ± 0.02 | 0.0219 / 0.601 | True | 4.243 ± 0.519 | 78.6 / 49.8 / 42.0 | 2.9 |
| 10 | capitalized | False | MANCE | 1 | 86.00% / 87.83% | 0.02005 ± 0.0025 | 0.00241 / 0.0541 | False | unmatched | 89.2 / 80.0 / 87.0 | 0.137 |
| 10 | capitalized | False | Const-Fisher | 10 | 90.25% / 90.25% | 0.03037 ± 0.0034 | 0.00323 / 0.0989 | True | 0.683 ± 0.092 | 87.1 / 73.6 / 83.1 | 0.24 |
| 10 | capitalized | True | Curved-Fisher | 20 | 88.75% / 90.58% | 0.04583 ± 0.0086 | 0.00281 / 0.0888 | True | 1.000 ± 0.000 | 82.6 / 73.2 / 74.3 | 0.523 |
| 10 | capitalized | True | Full-Space MLP | 20 | 90.50% / 90.92% | 0.04179 ± 0.0071 | 0.00265 / 0.088 | True | 0.912 ± 0.056 | 82.8 / 73.7 / 73.9 | 0.569 |
| 10 | capitalized | True | MANCE | 20 | 72.25% / 79.83% | 0.4597 ± 0.047 | 0.0477 / 1.52 | False | unmatched | 70.3 / 60.2 / 42.9 | 1.56 |
| 10 | capitalized | True | Const-Fisher | 10 | 90.25% / 91.33% | 0.04675 ± 0.0082 | 0.0031 / 0.0916 | True | 1.020 ± 0.027 | 83.5 / 73.8 / 72.8 | 0.657 |
| 10 | coarse_POS | False | Curved-Fisher | 20 | 70.25% / 70.08% | 0.01895 ± 0.0022 | 0.00935 / 0.0355 | True | 1.000 ± 0.000 | 26.3 / — / 28.7 | 4.19 |
| 10 | coarse_POS | False | Full-Space MLP | 5 | 67.00% / 69.83% | 0.1855 ± 0.021 | 0.0148 / 0.532 | True | 9.790 ± 1.452 | 52.1 / — / 78.9 | 0.325 |
| 10 | coarse_POS | False | MANCE | 3 | 66.50% / 67.75% | 0.02211 ± 0.0036 | 0.00255 / 0.0506 | False | unmatched | 78.0 / — / 93.5 | 0.00327 |
| 10 | coarse_POS | False | Const-Fisher | 5 | 70.50% / 70.92% | 0.06026 ± 0.0068 | 0.0085 / 0.181 | True | 3.180 ± 0.476 | 55.8 / — / 79.7 | 0.252 |
| 10 | coarse_POS | True | Curved-Fisher | 20 | 61.75% / 64.17% | 0.1134 ± 0.015 | 0.00724 / 0.324 | True | 1.000 ± 0.000 | 38.8 / — / 80.0 | 0.28 |
| 10 | coarse_POS | True | Full-Space MLP | 20 | 63.75% / 63.58% | 0.1168 ± 0.015 | 0.0102 / 0.327 | True | 1.029 ± 0.041 | 37.8 / — / 81.7 | 0.278 |
| 10 | coarse_POS | True | MANCE | 20 | 38.75% / 45.08% | 0.6194 ± 0.053 | 0.141 / 1.91 | False | unmatched | 26.9 / — / 67.1 | 0.721 |
| 10 | coarse_POS | True | Const-Fisher | 10 | 67.75% / 67.58% | 0.1207 ± 0.015 | 0.00915 / 0.349 | False | unmatched | 41.9 / — / 80.8 | 0.272 |
| 10 | plurality | False | Curved-Fisher | 20 | 89.00% / 91.00% | 0.01091 ± 0.00091 | 0.00623 / 0.0216 | True | 1.000 ± 0.000 | 25.0 / — / 82.5 | 0.0532 |
| 10 | plurality | False | Full-Space MLP | 20 | 92.75% / 92.58% | 0.4908 ± 0.045 | 0.142 / 1.35 | False | unmatched | 25.0 / — / 86.4 | 0.0154 |
| 10 | plurality | False | MANCE | 3 | 91.00% / 90.92% | 0.01252 ± 0.0015 | 0.00244 / 0.0339 | True | 1.147 ± 0.154 | 25.0 / — / 81.6 | 0.000179 |
| 10 | plurality | False | Const-Fisher | 5 | 92.25% / 92.00% | 0.07726 ± 0.0079 | 0.0187 / 0.233 | True | 7.080 ± 0.890 | 25.0 / — / 82.2 | 0.0193 |
| 10 | plurality | True | Curved-Fisher | 20 | 83.25% / 81.17% | 0.1864 ± 0.021 | 0.00797 / 0.616 | True | 1.000 ± 0.000 | 25.0 / — / 84.5 | 0.000157 |
| 10 | plurality | True | Full-Space MLP | 3 | 90.75% / 88.75% | 0.2327 ± 0.025 | 0.0174 / 0.825 | False | unmatched | 25.0 / — / 81.6 | 0.000398 |
| 10 | plurality | True | MANCE | 1 | 52.50% / 61.67% | 0.214 ± 0.023 | 0.0123 / 0.705 | False | unmatched | 25.0 / — / 84.5 | 0.000157 |
| 10 | plurality | True | Const-Fisher | 5 | 92.00% / 93.17% | 0.1927 ± 0.021 | 0.0161 / 0.633 | False | unmatched | 25.0 / — / 84.5 | 0.000633 |
| 12 | capitalized | False | Curved-Fisher | 20 | 91.25% / 92.17% | 0.01639 ± 0.00073 | 0.0143 / 0.025 | True | 1.000 ± 0.000 | 22.8 / 31.2 / 37.1 | 6.22 |
| 12 | capitalized | False | Full-Space MLP | 1 | 92.00% / 93.08% | 0.0292 ± 0.0032 | 0.00416 / 0.0859 | True | 1.781 ± 0.208 | 73.9 / 52.8 / 34.9 | 3.74 |
| 12 | capitalized | False | MANCE | 1 | 87.25% / 88.50% | 0.003449 ± 0.0004 | 0.00044 / 0.0102 | False | unmatched | 79.7 / 74.8 / 87.4 | 0.0202 |
| 12 | capitalized | False | Const-Fisher | 3 | 92.50% / 93.08% | 0.002387 ± 0.00032 | 0.000188 / 0.00735 | True | 0.146 ± 0.021 | 39.3 / 44.6 / 21.8 | 6.03 |
| 12 | capitalized | True | Curved-Fisher | 20 | 89.25% / 91.17% | 0.01256 ± 0.0019 | 0.000828 / 0.0251 | True | 1.000 ± 0.000 | 79.7 / 67.2 / 70.4 | 0.625 |
| 12 | capitalized | True | Full-Space MLP | 5 | 86.00% / 89.33% | 0.0147 ± 0.0022 | 0.00121 / 0.0316 | False | unmatched | 78.2 / 67.2 / 67.6 | 0.672 |
| 12 | capitalized | True | MANCE | 10 | 74.25% / 79.50% | 0.2658 ± 0.036 | 0.0263 / 0.636 | False | unmatched | 68.1 / 55.5 / 55.1 | 1.25 |
| 12 | capitalized | True | Const-Fisher | 3 | 91.50% / 92.58% | 0.0125 ± 0.0019 | 0.000819 / 0.0244 | False | unmatched | 77.1 / 68.5 / 71.7 | 0.564 |
| 12 | coarse_POS | False | Curved-Fisher | 20 | 66.75% / 68.92% | 2.297e-05 ± 1.2e-06 | 1.35e-05 / 6.48e-05 | True | 1.000 ± 0.000 | 56.3 / — / 90.0 | 0.00933 |
| 12 | coarse_POS | False | Full-Space MLP | 5 | 64.00% / 67.17% | 0.09402 ± 0.01 | 0.0138 / 0.306 | False | unmatched | 49.4 / — / 78.2 | 0.328 |
| 12 | coarse_POS | False | MANCE | 5 | 66.00% / 67.92% | 0.009132 ± 0.0011 | 0.00098 / 0.0281 | True | 397.617 ± 40.079 | 76.3 / — / 88.9 | 0.01 |
| 12 | coarse_POS | False | Const-Fisher | 3 | 70.00% / 71.75% | 2.08e-05 ± 2.1e-06 | 2.3e-06 / 6.36e-05 | False | unmatched | 76.3 / — / 89.4 | 0.00223 |
| 12 | coarse_POS | True | Curved-Fisher | 20 | 57.00% / 60.58% | 0.06114 ± 0.0086 | 0.00487 / 0.155 | True | 1.000 ± 0.000 | 40.2 / — / 79.2 | 0.343 |
| 12 | coarse_POS | True | Full-Space MLP | 20 | 57.75% / 60.67% | 0.06924 ± 0.0092 | 0.00641 / 0.181 | True | 1.132 ± 0.026 | 38.2 / — / 80.0 | 0.348 |
| 12 | coarse_POS | True | MANCE | 1 | 30.00% / 44.42% | 0.06757 ± 0.0094 | 0.00553 / 0.157 | False | unmatched | 42.7 / — / 79.1 | 0.36 |
| 12 | coarse_POS | True | Const-Fisher | 5 | 59.50% / 63.42% | 0.06125 ± 0.0086 | 0.005 / 0.157 | False | unmatched | 41.6 / — / 79.5 | 0.353 |
| 12 | plurality | False | Curved-Fisher | 20 | 91.00% / 92.00% | 0.008545 ± 0.00027 | 0.00783 / 0.0149 | True | 1.000 ± 0.000 | 25.0 / — / 50.8 | 0.441 |
| 12 | plurality | False | Full-Space MLP | 10 | 91.50% / 92.08% | 0.2944 ± 0.028 | 0.103 / 0.776 | True | 34.456 ± 3.277 | 25.0 / — / 70.7 | 0.0571 |
| 12 | plurality | False | MANCE | 1 | 93.00% / 92.33% | 0.0009222 ± 8.9e-05 | 0.000197 / 0.00271 | True | 0.108 ± 0.011 | 25.0 / — / 78.1 | 6.52e-05 |
| 12 | plurality | False | Const-Fisher | 10 | 92.75% / 92.67% | 0.0005298 ± 5.7e-05 | 0.000112 / 0.00132 | True | 0.062 ± 0.007 | 25.0 / — / 80.9 | 0.00523 |
| 12 | plurality | True | Curved-Fisher | 20 | 79.00% / 80.33% | 0.1344 ± 0.015 | 0.00971 / 0.491 | True | 1.000 ± 0.000 | 25.0 / — / 80.9 | 0.00176 |
| 12 | plurality | True | Full-Space MLP | 1 | 81.00% / 81.67% | 0.1548 ± 0.016 | 0.0136 / 0.552 | False | unmatched | 25.0 / — / 78.1 | 0.001 |
| 12 | plurality | True | MANCE | 1 | 50.75% / 60.92% | 0.1444 ± 0.016 | 0.0105 / 0.516 | False | unmatched | 25.0 / — / 78.1 | 0.00116 |
| 12 | plurality | True | Const-Fisher | 5 | 86.50% / 88.33% | 0.1396 ± 0.015 | 0.0112 / 0.496 | False | unmatched | 25.0 / — / 76.1 | 0.0104 |
| 6 | capitalized | False | Curved-Fisher | 20 | 87.25% / 90.92% | 0.04036 ± 0.011 | 0.00968 / 0.0658 | True | 1.000 ± 0.000 | 37.7 / 43.9 / 47.6 | 7.17 |
| 6 | capitalized | False | Full-Space MLP | 20 | 90.75% / 91.08% | 0.4215 ± 0.038 | 0.0697 / 1.3 | True | 10.444 ± 3.050 | 58.5 / 70.2 / 60.3 | 0.961 |
| 6 | capitalized | False | MANCE | 3 | 88.50% / 90.67% | 0.01184 ± 0.003 | 0.000631 / 0.0231 | True | 0.293 ± 0.106 | 85.6 / 82.4 / 88.7 | 0.0383 |
| 6 | capitalized | False | Const-Fisher | 20 | 91.75% / 91.58% | 0.1776 ± 0.017 | 0.0273 / 0.499 | True | 4.400 ± 1.272 | 75.2 / 76.2 / 82.5 | 0.376 |
| 6 | capitalized | True | Curved-Fisher | 20 | 90.00% / 91.25% | 0.03374 ± 0.0074 | 0.00107 / 0.0557 | True | 1.000 ± 0.000 | 80.3 / 76.3 / 74.7 | 0.773 |
| 6 | capitalized | True | Full-Space MLP | 20 | 88.00% / 90.08% | 0.03126 ± 0.0066 | 0.000934 / 0.0619 | False | unmatched | 80.1 / 78.2 / 73.3 | 0.798 |
| 6 | capitalized | True | MANCE | 20 | 77.25% / 81.67% | 0.4934 ± 0.066 | 0.0312 / 1.38 | False | unmatched | 60.3 / 64.2 / 56.2 | 1.22 |
| 6 | capitalized | True | Const-Fisher | 1 | 89.50% / 92.08% | 0.03274 ± 0.0067 | 0.00107 / 0.0566 | True | 0.970 ± 0.024 | 80.5 / 75.1 / 70.5 | 0.894 |
| 6 | coarse_POS | False | Curved-Fisher | 20 | 76.25% / 75.42% | 0.01658 ± 0.0023 | 0.0077 / 0.0303 | True | 1.000 ± 0.000 | 30.0 / — / 32.4 | 4.08 |
| 6 | coarse_POS | False | Full-Space MLP | 10 | 73.08% / 75.67% | 0.3949 ± 0.045 | 0.0474 / 1.28 | True | 23.827 ± 3.604 | 35.2 / — / 42.3 | 1.96 |
| 6 | coarse_POS | False | MANCE | 3 | 74.50% / 76.50% | 0.01718 ± 0.0028 | 0.00119 / 0.0413 | False | unmatched | 85.0 / — / 90.0 | 0.0139 |
| 6 | coarse_POS | False | Const-Fisher | 20 | 77.50% / 78.58% | 0.7687 ± 0.059 | 0.213 / 2.14 | False | unmatched | 24.5 / — / 45.7 | 2.73 |
| 6 | coarse_POS | True | Curved-Fisher | 20 | 69.75% / 71.92% | 0.07837 ± 0.014 | 0.0033 / 0.161 | True | 1.000 ± 0.000 | 40.4 / — / 79.1 | 0.214 |
| 6 | coarse_POS | True | Full-Space MLP | 20 | 69.75% / 71.33% | 0.07903 ± 0.014 | 0.00334 / 0.191 | True | 1.008 ± 0.057 | 41.0 / — / 80.7 | 0.201 |
| 6 | coarse_POS | True | MANCE | 20 | 53.00% / 57.58% | 0.9483 ± 0.084 | 0.204 / 3.09 | False | unmatched | 21.7 / — / 66.1 | 0.51 |
| 6 | coarse_POS | True | Const-Fisher | 10 | 72.75% / 75.17% | 0.0826 ± 0.015 | 0.00322 / 0.163 | False | unmatched | 43.7 / — / 81.6 | 0.201 |
| 6 | plurality | False | Curved-Fisher | 20 | 96.00% / 95.25% | 7.255e-05 ± 7.3e-06 | 2.45e-05 / 0.00021 | True | 1.000 ± 0.000 | 25.0 / — / 91.2 | 0.000353 |
| 6 | plurality | False | Full-Space MLP | 10 | 93.50% / 93.25% | 0.01477 ± 0.0021 | 0.00158 / 0.0385 | False | unmatched | 25.0 / — / 91.2 | 0.000367 |
| 6 | plurality | False | MANCE | 1 | 84.00% / 82.25% | 0.05487 ± 0.008 | 0.00611 / 0.142 | False | unmatched | 25.0 / — / 90.4 | 0.00185 |
| 6 | plurality | False | Const-Fisher | 20 | 96.25% / 95.67% | 0.0379 ± 0.006 | 0.00432 / 0.0785 | True | 522.482 ± 90.442 | 25.0 / — / 90.4 | 0.00237 |
| 6 | plurality | True | Curved-Fisher | 20 | 88.25% / 85.33% | 0.1221 ± 0.017 | 0.00392 / 0.326 | True | 1.000 ± 0.000 | 25.0 / — / 90.4 | 0.000641 |
| 6 | plurality | True | Full-Space MLP | 5 | 87.00% / 88.67% | 0.2063 ± 0.025 | 0.0139 / 0.626 | False | unmatched | 25.0 / — / 91.2 | 0.00151 |
| 6 | plurality | True | MANCE | 20 | 65.00% / 71.42% | 0.2841 ± 0.03 | 0.0341 / 0.826 | False | unmatched | 25.0 / — / 91.2 | 0.00217 |
| 6 | plurality | True | Const-Fisher | 5 | 87.50% / 89.25% | 0.1464 ± 0.018 | 0.00947 / 0.416 | False | unmatched | 25.0 / — / 84.5 | 0.00194 |

### Layer10 damping sensitivity (factor0.1)

| Task | +LEACE | Arm | Audit MLP acc | Mean MLM KL ± SE | Matched |
|---|---|---|---:|---:|---|
| capitalized | False | Curved-Fisher | 87.25% | 0.1021 ± 0.008 | True |
| capitalized | False | Const-Fisher | 90.50% | 0.02951 ± 0.0035 | False |
| capitalized | True | Curved-Fisher | 90.92% | 0.04578 ± 0.0086 | True |
| capitalized | True | Const-Fisher | 93.00% | 0.07576 ± 0.0095 | False |
| coarse_POS | False | Curved-Fisher | 61.58% | 0.2173 ± 0.018 | True |
| coarse_POS | False | Const-Fisher | 71.75% | 0.7195 ± 0.047 | False |
| coarse_POS | True | Curved-Fisher | 63.75% | 0.1134 ± 0.015 | True |
| coarse_POS | True | Const-Fisher | 63.83% | 0.1208 ± 0.016 | True |
| plurality | False | Curved-Fisher | 83.75% | 0.09113 ± 0.0059 | True |
| plurality | False | Const-Fisher | 91.25% | 0.06585 ± 0.0057 | False |
| plurality | True | Curved-Fisher | 80.00% | 0.1864 ± 0.021 | True |
| plurality | True | Const-Fisher | 92.50% | 0.195 ± 0.021 | False |

### Step1 damped local-reference check

Ratio of mean incremental exact KL to the mean proposed local reference; this is a diagnostic ratio, not a bound guarantee. Full +LEACE/temperature/damping rows and per-token arrays are saved separately.

| Layer | Task | Full-Space | MANCE | Const-Fisher | Curved-Fisher |
|---|---|---:|---:|---:|---:|
| 6 | plurality | 70.67 | 1330 | 53.55 | 0.5784 |
| 6 | capitalized | 13.46 | 1105 | 13.02 | 0.978 |
| 6 | coarse_POS | 2659 | 1368 | 767.5 | 5.116 |
| 10 | plurality | 544 | 465.3 | 32.72 | 22.32 |
| 10 | capitalized | 80.24 | 460.6 | 36.82 | 3.18 |
| 10 | coarse_POS | 1599 | 803.1 | 323.6 | 3.541 |
| 12 | plurality | 98.28 | 226.6 | 0.7717 | 1.24 |
| 12 | capitalized | 19.23 | 298.7 | 0.8339 | 0.9329 |
| 12 | coarse_POS | 796.8 | 431.2 | 0.8328 | 0.5096 |

## Preregistered gate verdicts

| Gate | Passed / evaluated settings | Verdict |
|---|---:|---|
| 1 | 0/9 | FAIL to establish the requested advantage |
| 2 | 0/18 | FAIL to establish the requested advantage |
| 3 | 0/24 | FAIL to establish the requested advantage |

All individual pass/fail records are in gates.json, including leakage matching and the global-Fisher validation condition. Gate1 additionally checks numerical WᵀU=I for both linear arms. Gate2 requires the 1.5× criterion against both Full-Space and MANCE plus equal-or-better F1 on every frozen control. Gate3 uses paired token differences at matched leakage. These are exploratory per-setting gates, without a familywise error correction.

## Implementation choices and caveats

- The centered Fisher action is computed using a reference-shifted weighted mean to avoid cancellation for nearly deterministic MLM posteriors. No sum(p*v²)-sum(p*v)² implementation is used. Full-vocabulary T=1 KL uses a centered logit Bregman expression with a float32-accurate small-argument expm1 remainder; original and erased predictions always use T=1, including T=2 metric arms.
- MeanProj/LEACE/local Fisher solutions share the same concept subspace U and empirical Fit mean. Ridge is 1e-5 trace(Σ)/768. The multiclass Fisher solve uses the full constrained Schur/KKT system over 3072 variables. Measured Fit covariance residuals are saved. Unc-Affine uses 1024 Fit points, PCA-32 input/output complements orthogonal to u, and enforces wᵀu=1 and Bu=0.
- Guiding probes and frozen controls are 768→256→K ReLU/dropout0.1 MLPs. All probes standardize using their own training split only. Fresh audit logistic regression uses float32 L-BFGS with L2 coefficient1/N; audit MLPs use AdamW for a fixed 40 epochs. Macro-F1 uses the task’s fixed label set; unavailable coarse-POS control labels are excluded from that control only.
- Eta is calibrated jointly on the same 64 stratified Fit points using one common step size. A first-order scale is searched over fixed multiplicative factors in length-bounded batches. If the 5–15-step target cannot be reached, the step size stopping the greatest fraction is used and the miss is flagged. Censoring at21 is retained. No update rule, step budget or Audit/Eval data is used for tuning.
- MANCE recomputes 50 nearest neighbours and local rank32 SVD each step, with singular-value scaling and a 2× initial-neighbour-radius clip. For +LEACE, both the guiding probe and reference manifold are fitted/transformed on LEACE-erased Fit data.
- Curved-Fisher runs eight warm-started CG iterations and records residual distributions. Primary damping is 0.01 trace(Gbar)/768; layer10 also uses0.1. Const-Fisher uses the same damping. The damped inverse is precomputed once per damping/temperature.
- Frozen tokens remain unchanged after reaching max guiding probability ≤1/K+0.02. +LEACE main KL includes the initial LEACE change; the separate step1 local-reference check measures incremental KL from the actual nonlinear starting point.
- The requested Cramér–Rao quantity is reported as an approximate damped local reference. Damping, finite-step loss changes and an eight-CG inverse mean it is not a rigorous lower bound on exact finite-step MLM KL. Per-token observed KL, reference values and inverse residuals are saved in stage2/*/*/floor.pt; aggregate checks are in cramer_rao_checks.csv.
- Paired KL uncertainty treats each distinct sentence focal as a row. Bootstrap quantile SEs use200 sentence-row resamples with shared seeds. Probe seed variability is separate from row uncertainty. Ratios are ratios of means with paired delta-method SEs, not means of potentially unstable per-row ratios.
- MANCE follows the algorithm stated in the supplied specification ([Avitan et al., 2026](https://arxiv.org/abs/2607.03973)); this is not a claim of reproducing every detail of the authors’ training setup.
- Each layer/task and each nonlinear arm has restartable cached outputs. Resolved configs, raw snapshots, guide/control states, fresh audit predictions, numerical-check histories and stage/arm runtimes remain inside this directory. No previous project run or existing source was modified.

Wall-clock time: 5.01 hours. Detailed stage/arm times: runtimes.csv, stage_times.json.
