# Curved pullback-Fisher erasure pilot

The complete protocol is in `SPEC.md`. All new code, weights, configs, checkpoints
and outputs are confined to this directory. The only external data inputs are the
existing cached official CoNLL-2003 parquet files. The parent `.venv` and sibling
Forge installation supply dependencies; no previous experiment is imported.

Run from the project root:

```bash
bash fisher_erasure_pilot/run.sh
```

Forge/Hydra stages: `prepare`, `features`, `linear`, `nonlinear`, `report`.
Small changes use CLI overrides, e.g. `stage=nonlinear layers=[12]`.
Completed layer/task pairs and arm snapshots are reused on restart. The fixed
protocol is three tasks × layers6/10/12, Fit≤6000, Audit≤2000, Eval≤3000;
nonlinear audits use stratified600/400 and three fresh audit seeds.

Production calculations use eager BERT and float32 with TF32 disabled. On
2026-12-04 the user explicitly approved float64 **only for numerical validation**
and unit-norm random test directions. All183 mandatory reference checks passed;
original FP32 failures and diagnostics remain under `numerical_debug/` and in
`precision_diagnostic.csv`. The strict original thresholds were not relaxed.

Final deliverables: `report.md`, `stage0_telemetry.csv`, `stage1_linear.csv`,
`stage2_pareto.csv`, `stage2_matched.csv`, per-layer Pareto PNGs, gates and runtimes.
`run.log` shows progress. `exit_status.txt` is created when the job ends.

The proposed damped Cramér–Rao quantity is calculated and reported as a local
reference; it is not claimed as a rigorous lower bound on finite-step exact MLM KL.
The constant-Fisher matrix is the explicitly checked top32/top64 approximation.
An inaccurate approximation cannot establish a curvature-vs-anisotropy advantage.
