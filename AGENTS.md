# Working conventions

- Keep this a simple research project. Implement the requested experiment directly.
- Use the sibling Forge library (`../forge`) and Hydra configs for every pipeline stage.
- Do not add tests, defensive wrappers, speculative abstractions, or production infrastructure.
- Add guards sparingly, primarily at I/O boundaries. Let ordinary errors surface.
- Use PyTorch tensors for numerical work; vectorize over tokens, masks, and examples.
- Use DataLoaders and explicit collate functions. Configure devices and GPU parallelism through runtime configs.
- Keep representation processing separate from classifiers (`library/taggers/`).
- When asked to run an experiment, launch it in a tmux pane, report the pane, and stop watching. The user will report completion. Do not poll or tail it.
- When the user asks about completion and an experiment is confirmed finished, close its idle tmux pane automatically. On broader cleanup requests, remove stale experiment panes too; preserve running jobs and unrelated sessions.
- Do not modify `../exploration`, `../forge`, or `../old_lion` as part of work here.

# Project structure and designing each new experiment

- **Five top-level folders:**
  - `library/` — reusable primitives, pillar engines, and classifiers (`library/taggers/`). No experiment entry points, no hardcoded `results/` paths, no report prose.
  - `conf/` — shared Hydra base defaults (`config.yaml`, `data/`, `encoder/`, `runtime/`, `tagger/`).
  - `experiments/` — self-contained experiments (`experiments/<name>/` holds its own spec, config, runner/launcher while active, and report/summary tables/plots).
  - `data/` (gitignored) — shared immutable inputs (models, `nltk_data`, benchmark assets, token caches, promoted frozen corpora).
  - `results/` (gitignored) — heavy per-experiment runtime artifacts and Forge metadata (`results/forge/`).
- Experiments import **strictly downward** from `library/`, never sideways from another experiment.
- For each requested section (data, anchors, generation, filtering, representation, training, evaluation, analysis), first look for an existing module in `library/` and reuse it.
- If none exists, extract a module into `library/` only when there is a concrete reason to expect reuse; otherwise keep it local to `experiments/<name>/`. Do not build speculative frameworks, registries, or experiment base classes.
- Start new experiment configs from `conf/config.yaml` and CLI overrides; keep experiment-specific configs inside `experiments/<name>/`. Always save the resolved config alongside results.
- Once an experiment finishes, retain reports, specs, resolved configs, summary tables, and plots in `experiments/<name>/` and prune disposable heavy artifacts from `results/<name>/`.

# Methodological invariants

- Preserve MENTION/LWTR and ALL/FLIP/AGREED comparisons where relevant. Lexical or judge agreement is not ground-truth validity. Different statistical certificates must stay distinguished.
- Preserve the planned unused-natural-data-labelled-by-A control (see `experiments/matched_regime/PLANNED.md`): match labels, counts, and exposure to generated-data-labelled-by-A before attributing gains to generation.
- Information-audit correlations are historical, not an established explanation.
