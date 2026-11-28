# Working conventions

- Keep this a simple research project. Implement the requested experiment directly.
- Use the sibling Forge library and Hydra configs for every pipeline stage.
- Do not add tests, defensive wrappers, speculative abstractions, or production infrastructure.
- Add guards sparingly, primarily at I/O boundaries. Let ordinary errors surface.
- Use PyTorch tensors for numerical work; vectorize over tokens, masks, and examples.
- Use DataLoaders and explicit collate functions. Configure devices and GPU parallelism through runtime configs.
- Keep representation processing separate from classifiers in `tagger/`.
- When asked to run an experiment, launch it in a tmux pane, report the pane, and stop watching. The user will report completion. Do not poll or tail it.
- Do not modify `../exploration`, `../forge`, or `../old_lion` as part of work here.

These are the user's general preferences for their research projects.

# Designing each new experiment

- For each requested section (data, anchors, generation, filtering, representation,
  training, evaluation, analysis), first look for an existing module and reuse it.
- If none exists, extract a module when there is a concrete reason to expect reuse;
  otherwise implement that section in the experiment script. Do not build speculative
  frameworks, registries, or experiment base classes.
- Shared code belongs in ordinary `lion/` modules, not inside historical experiment
  entry points. Keep hypothesis-specific policies and reporting local.
- Reuse `lion/pools.py` for cached-feature training and MLM primitives, `lion/eval.py`
  for metrics and paired summaries, `lion/tasks.py` for training-word categories and fixed subsets, and
  `lion/io.py` for artifact I/O. Classifier implementations remain in `tagger/`.
- Apply the same rule to configs. Start new experiments from `conf/research.yaml`
  and a reusable `regime` profile; do not inherit a chain of previous experiments.
  Use CLI overrides for seeds, sizes, thresholds, devices and other small variants.
  Add a YAML only for a reusable component/regime or a substantial named protocol,
  not for every run. Always save the resolved config alongside results.
- Keep completed results and their saved configs intact. Retain old entry points
  needed for reproduction; migrate their shared machinery as it is reused.

# Active scope and archives

- Keep exactly four active experiment families: matched_regime, paradigm_swaps,
  variance_decomposition (gain/loss slices, not encoder geometry), language_checks.
- Information-audit correlations are historical, not an established explanation.
- Historical code/configs/reports are preserved in archive/2026-11-29. Do not
  reactivate an old framework just to call one helper; use the retained capability.
- Every new extraction needs a named current consumer or specific planned study.
- Preserve MENTION/LWTR and ALL/FLIP/AGREED comparisons. Lexical or judge agreement
  is not ground-truth validity. Different certificates must stay distinguished.
- Preserve the planned unused-natural-data-labelled-by-A control in matched_regime:
  A saw about 44x more fit sentences than students. Match labels, counts and
  exposure to generated-data-labelled-by-A before attributing gains to generation.
