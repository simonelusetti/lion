# Experiments

Each experiment lives here as a self-contained bundle (specs, resolved configs, summary tables, plots, and reports; active experiments also hold their own `run.py`, YAML config, and `launch.sh`). Heavy intermediate artifacts live in `results/<name>/` (gitignored) and are pruned once finished.

## Active Retained Augmentation Artifacts (`results/`, gitignored)

Currently kept in `results/` while `exclusive_unused_words` is actively running (promote into `data/` once finished):
- `results/exclusive_unused_words/` — live long-running unused-word complete 4-cell XOR augmentation corpus (resumable via `experiments/exclusive_cells/run.py` / `experiments/exclusive_cells/launch.sh`).
- `results/exclusive_cells/` — completed 23,605-anchor sentence-level 4-cell XOR corpus (94,420 augmented examples).
- `results/crossfit_grid/` — 131,767-sentence `prepare/anchors.pt` and opposite-fold `teachers/` required by both exclusive-cell corpora.

## Experiment Index

### NER Augmentation & Diagnostics (Few-NERD + CoNLL / WNUT / WikiANN)

| Experiment | Summary | Primary Report |
|---|---|---|
| `matched_regime` | Fixed 2,400-original regime: ALL/FLIP/AGREED/FLIP_full + MENTION, ELECTRA judge certificates, planned controls (`PLANNED.md`) | [RESULTS.md](matched_regime/RESULTS.md) |
| `paradigm_swaps` | Scorer-free paradigm span/token swaps vs MENTION and LWTR on 2,400 originals | [RESULTS.md](paradigm_swaps/RESULTS.md) |
| `variance_decomposition` | Ambiguity, frequency, coverage, departure, and Shapley gain attribution on cached logits | [RESULTS.md](variance_decomposition/RESULTS.md) |
| `language_checks` | Paradigm voting (H_A), Zipfian tail gains (H_B), and frequency-ambiguity trends (H_C) | [RESULTS.md](language_checks/RESULTS.md) |
| `crossfit_grid` | Full 131,767-sentence cross-fitted 6-cell corpus generation (`CROSSFIT_GRID.md`) | [RESULTS.md](crossfit_grid/RESULTS.md) |
| `crossfit_comparison` | Full-train baseline vs size-matched MENTION vs deduplicated cross-fitted CELLS | [RESULTS.md](crossfit_comparison/RESULTS.md) |
| `crossfit_cell_ablation` | Matched-dose individual-cell ablation across all 6 cells + MENTION | [RESULTS.md](crossfit_cell_ablation/RESULTS.md) |
| `exclusive_cells` | Complete-only 4-cell XOR corpus (sentence anchors) + resumable runner `run.py` / `launch.sh` | [RESULTS.md](exclusive_cells/RESULTS.md) |
| `exclusive_classification` | Full 23,605-group XOR cell classification vs RANDOM_LABEL & MENTION (supersedes Dec 1 partial snapshot) | [RESULTS.md](exclusive_classification/RESULTS.md) |
| `exclusive_dose` | Fixed-budget exposure sweep (2.84% vs 10% vs 20%) on complete XOR pool | [RESULTS.md](exclusive_dose/RESULTS.md) |
| `exclusive_lexical_analysis` | Novel-word focal/context lexical exposure slices on the Dec 1 complete-cell snapshot | [RESULTS.md](exclusive_lexical_analysis/RESULTS.md) |

### Mechanistic Subspaces, Pullback Fisher Geometry & Probability-Matrix Inversion

| Experiment | Summary | Primary Report |
|---|---|---|
| `causal_subspaces` | Inward/outward causal-subspace decomposition, masked lenses, mid-layer swaps & NER projections | [RESULTS.md](causal_subspaces/RESULTS.md) |
| `fisher_erasure_pilot` | Curved pullback-Fisher linear & nonlinear concept erasure (0/3 gates passed) | [report.md](fisher_erasure_pilot/report.md) |
| `form_meaning_fisher_scaled` | Scaled unsupervised discourse-Fisher geometry across 6 benchmarks + `control_check/` (rank/scale/MLP controls) | [report.md](form_meaning_fisher_scaled/report.md) · [control_check/report.md](form_meaning_fisher_scaled/control_check/report.md) |
| `prob_matrix_inversion` | Layer-0 continuous & simplex probability-matrix inversion of frozen BERT (0/35 joint geometric wins) | [report.md](prob_matrix_inversion/report.md) |
