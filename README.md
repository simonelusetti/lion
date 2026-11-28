# lion

Small sequence-labelling experiments with frozen encoders and MLP readouts.
Forge and Hydra manage stages; classifier implementations live in `tagger/`.

The active experiment surface has four families:

| Family | Scope |
|---|---|
| `matched_regime` | Matched pool size/exposure, seeds, judges, certificates and raw-test comparisons |
| `paradigm_swaps` | Replacement sources and label assignment; MENTION and LWTR baselines |
| `variance_decomposition` | Where gains/losses occur by frequency, ambiguity, coverage and domain; geometry archived |
| `language_checks` | Paradigm votes, lexical support, ambiguity, missing mass and label-risk measurements |

The next matched comparisons are specified in
[lion/matched_regime/PLANNED.md](lion/matched_regime/PLANNED.md).
They have not been run or implemented by the archival refactor.

## Run and configure

Use `.venv`, with the sibling Forge installation in `../forge`.
A new protocol starts from `conf/research.yaml` and a reusable regime, not an
inheritance chain of past experiments. Small variants use command-line overrides:

```bash
.venv/bin/python -B -m lion.paradigm_swaps.run \
  stage.experiment=generate paradigm_swaps.count=3000 \
  paradigm_swaps.seed=42 paradigm_swaps.results=results/swaps_3000
```

Four protocol configs remain in `conf/`. The generation preset contains only
knobs used by retained generator functions. Executed stages save resolved configs.
Launch experiments in tmux and report the pane; do not monitor them unasked.

## Reuse

For every requested section: reuse an existing implementation; extract a missing
component only for a named consumer or concrete planned comparison; otherwise
keep it in the experiment script. Avoid parallel implementations.

- `lion/pools.py`: word features, sequential MLM sampling and matched-budget fitting.
- `lion/eval.py`: cached span/token metrics, ambiguity-pair evaluation, paired summaries.
- `lion/tasks.py`: training-word categories and saved original-data subsets.
- `lion/io.py`: small artifact I/O helpers.
- `lion/components/`: retained generation, judging, statistical and data capabilities.
  Their exact origins, symbols and consumers are in
  [capabilities.json](archive/2026-11-29/capabilities.json).

Lexical agreement and judge agreement are measurements, not gold label validity.
Different statistical certificates retain their different assumptions.

## Historical work

23 experiment families, their grids and launch configs have left the active tree.
Reports, checkpoints, data and completed results remain intact.
A checksummed source/config/script/report snapshot preserves their implementations,
including the old encoder-geometry and information-audit analyses.

See [archive/2026-11-29/README.md](archive/2026-11-29/README.md) for the dependency
audit, reproduction instructions and limitations. Generic dataset/model configs
and baseline grids remain available; they are not extra experiment families.
