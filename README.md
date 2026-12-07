# lion

Research toolkit for frozen-encoder representation geometry, pullback Fisher analysis, mid-layer causal interventions, probability-matrix inversion, and MLM sequence-labelling augmentation. Forge (`../forge`) and Hydra manage stages.

## Top-Level Layout

| Folder | Git-tracked? | Duty |
|---|---|---|
| `library/` | Yes | Reusable library code — core primitives, 4 active research pillars, and classifiers (`library/taggers/`) |
| `conf/` | Yes | Shared Hydra base defaults (`config.yaml`, `data/`, `encoder/`, `runtime/`, `tagger/`) |
| `experiments/` | Yes | Self-contained experiments: spec, config, thin runner/launcher (while active), and report/tables/plots ([index](experiments/README.md)) |
| `data/` | No | Shared immutable inputs: pretrained models (`models/`), `nltk_data/`, benchmark `assets/`, token caches (`cache/tokens/`) |
| `results/` | No | Heavy per-experiment runtime artifacts + Forge metadata (`results/forge/`). Currently holds the long-running cross-fitted exclusive-cell augmentation (`exclusive_unused_words/`, `exclusive_cells/`, `crossfit_grid/`). |

*(Note: a temporary `outputs/` directory remains only for the live `exclusive_unused_words` job's Forge run `outputs/xps/a1cc6dfb` and can be removed once that job finishes.)*

## Reusable Library (`library/`)

- **Core:** `library/io.py`, `library/runtime.py`, `library/labels.py`, `library/datasets.py` (HF/NLTK sequence datasets + SemCor/CoarseWSD/SWORDS/SCWS/NRB/WTS benchmark parsers), `library/data.py` (`pad_rows`, `TokenBank`, attention-budget batching, readout loaders), `library/encoder.py` (frozen BERT/ELECTRA, shared `attention_bias`/`continue_layers`, memmap `.bin` extraction), `library/train.py` (matched-budget `PairedSteps`, unified `_train_scheduled` for `fit_readouts`/`fit_feature_views`, `fit_mlp`, `encode_pool`), `library/metrics.py` (pure-tensor span/token/transfer/classification metrics, unified `midranks` for AUC/Spearman/bootstrap, geometry/lexical benchmarks, `stable_kl`).
- **Classifiers & Lenses (`library/taggers/`):** `model.py` (`LinearTagger`, `MLPTagger`), `ensemble.py` (`IndependentReadouts`, `load_readouts`), `linear.py` (multi-fold L2 L-BFGS + 1-NN), `masked_lens.py` (`MaskedLenses`).
- **Pillar 1 — Pullback Fisher & Spectral Geometry:** `library/fisher.py` (`LayerTail` exact JVP/VJP, unbiased MC score Fisher, `leace`, `curved_solver`) and `library/geometry.py` (`spectral`, `pca_remove`, `top_k_basis`, `random_basis`, `fisher_metric`, `generalized_fisher`, `ProjectionView`, `ConcatenatedView`).
- **Pillar 2 — Causal Subspace Interventions:** `library/interventions.py` (`BertInterventions`: outward MLM gradients, `continue_from`, mid-layer swaps).
- **Pillar 3 — Probability-Matrix Inversion:** `library/inversion.py` (`InversionEngine` for Layer-0 vector and candidate-vocab simplex optimization).
- **Pillar 4 — MLM Augmentation & Certificates:** `library/augmentation.py` (MLM vocab/probability helpers, parallel & sequential MLM fills, steering probabilities, duplicate/source-first sampling, cross-fitted word/context cells) and `library/certificates.py` (Clopper-Pearson bounds, bounded-simplex LP).

## Convention for New Experiments

Create `experiments/<name>/` with its own spec, config, runner, and launcher (importing strictly downward from `library/`, never sideways from another experiment). Write heavy checkpoints/caches to `results/<name>/` (gitignored); once finished, keep reports, specs, resolved configs, summary tables, and plots in `experiments/<name>/` and prune `results/<name>/` (or promote reusable generated datasets into `data/`).
