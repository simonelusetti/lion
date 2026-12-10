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
| `distance_spectrum` | Signed-lag causal distance spectrum of `bert-base-cased` output distributions (G0–G5 + off-manifold, fold-stability & shuffled-lag controls) | [report.md](distance_spectrum/report.md) |
| `distance_selectivity` | Universal per-lag selectivity, near/far reach spectrum, direct-only/unconstrained variants (V2/V3), and CoarseWSD/SWORDS validations | [report.md](distance_selectivity/report.md) |
| `selectivity_diagnostics` | Far-lag instability diagnostics (Modules 0, A–E: tuning curves, gaps, sample-size curves, D1 minimax / D2 inner rivals, punctuation & +6 edge check) | [report.md](selectivity_diagnostics/report.md) |
| `coupling_distribution` | CPU analysis of weakening vs frequency routing on saved `sample_meta.pt` (quantile offsets, nested EM mixtures, within-edit profiles, corpus PMI regression) | [report.md](coupling_distribution/report.md) |
| `interaction_expansion` | Exact Möbius/Harsanyi expansion of off-focal BERT log-probabilities (`±4` & `±6` windows, Modules T1–T5: masking fidelity, low-order sufficiency, LOO interactions, stability, form/POS shifts) | [report.md](interaction_expansion/report.md) |
| `marginal_expansion` | Marginalised context-removal expansion (`U_d`, `I_dd'`, triples; Modules M1–M5 across both off-focal and masked-focal readouts) | [report.md](marginal_expansion/report.md) |
| `bidirectional_profiles` | Overnight bidirectional marginalised profiles: SWORDS form/meaning/pure-form switches (M1/3a), CoarseWSD-20 sense probing (M2/3b/3c), and filtered NER on CoNLL/NRB/WTS (M4/M5) | [report.md](bidirectional_profiles/report.md) |
| `semcor_factorial` | SemCor 2×2 factorial bidirectional profiles (Part A: REML + 2,000-perm test of near-form / far-sense + balance checks) & hidden-space filtered NER (`MLPTagger` layer 12, CoNLL/NRB/WTS/WNUT-17) | [report.md](semcor_factorial/report.md) |
| `meaning_far_classes` | Exp 1: Far-prediction equivalence classes — partition ARI (`farL`/`farR`, `odd`/`even`, 3 cutoffs vs null) & single-linkage meaning share `I_T / I` vs cutoff `c = 3..8` | [report.md](meaning_far_classes/report.md) |
| `meaning_swords` | Exp 2: SWORDS substitutability AUCs (`far`/`near`/`all`/`mlm`/`hid`), Spearman, far-class rates & WordNet antonym/synonym rates | [report.md](meaning_swords/report.md) |
| `meaning_coupling` | Exp 3: 2×2 form/meaning coupling matrix (`M_mm, M_mf, M_fm, M_ff`), diagonal ratio & 4×4 Gram matrix across distance `±1..±6` | [report.md](meaning_coupling/report.md) |
| `meaning_ner_form` | Exp 4: Hidden-space form-class removal (`ctx_form`, `own_form`) vs controls (`ctx_mean`, `rand_form`) & `semcor_factorial` near-band on CoNLL/NRB/WTS/WNUT-17 | [report.md](meaning_ner_form/report.md) |
| `range_spectrum` | L-infinity range classes `T_c` & spectrum `s(c)/I_0` vs distance-shuffle null (SemCor) and max range of difference `rho(w, s)` (SWORDS) | [report.md](range_spectrum/report.md) |
| `js_decay` | Threshold-free per-slot JS distance decay (power-law/exp/floor fits, `fp16` vs `fp32` numerical noise floor, and SWORDS decay shape AUCs by substitute type) | [report.md](js_decay/report.md) |
| `far_tail` | Characterization of the heavy tail of long-range (`6 <= |k| <= 20`) JS effects in SemCor & SWORDS: rankings, spaCy morph/parse feature separation, and recomputed top-5 filler shifts | [report.md](far_tail/report.md) |
| `swords_swap_spectrum` | Inflected SWORDS swaps: readout-free SVD/QR range basis `U_c`/`S_c`, swap separation spectra (`LR(c*)`, centroid, visible fraction), MixedLM plausibility control, and marginalised readout effect spectra | [report.md](swords_swap_spectrum/report.md) |
| `swords_spectrum_gated` | Strength-gated (`amp`, GPU shuffle-null `coh90/95/99`, `coh95 & amp`) and strength-weighted `(W)` range basis & sweep on reused SWORDS candidates | [report.md](swords_spectrum_gated/report.md) |
