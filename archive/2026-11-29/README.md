# Archive and capability audit, 2026-11-29

Only matched_regime, paradigm_swaps, variance_decomposition and language_checks
remain active. `retired.json` lists the 23 retired families, configs and scripts.
Information_audit is archived; its correlations do not establish the proposed
mechanism. Geometry code/reporting was removed from active variance analysis.
Completed reports and results were not rewritten or recomputed.

## Reproduction

`source-before-archive.tar.gz` contains the complete pre-archive source, `tagger/`,
configs, launch scripts, grids and report tree, including the uncommitted cleanup
already present at archival time. `provenance.json` records its SHA-256, Git HEAD,
53 saved result-config paths/checksums and existing result directories.
`working-tree.patch` records the difference from that HEAD. Label orders, shared
mappings and pinned dataset revisions are included in the source/config snapshot.
`matched-resolved-before.yaml` records the resolved matched regime separately.

To inspect or rerun a historical pipeline without restoring retired code into the
active checkout, from the project root:

```bash
mkdir -p /tmp/lion-history
tar -xzf archive/2026-11-29/source-before-archive.tar.gz -C /tmp/lion-history
ln -s "$PWD/results" /tmp/lion-history/results
ln -s "$PWD/data" /tmp/lion-history/data
# Then cd /tmp/lion-history and use the project's existing .venv Python,
# the archived module/config and saved resolved config for the desired run.
# Use a separate output path if executing, to preserve completed results.
```

The historical source snapshot restores the old import paths and Hydra inheritance
chains. Historical commands and implementation links in old reports refer to that
restored tree. It is not necessary to keep those entry points active.

Large arrays, checkpoints and data remain in the project, not duplicated in the
archive. Reproduction depends on retaining them (or fetching the pinned datasets
and models). The snapshot references the existing Python environment and sibling
Forge; it is source provenance, not a container or environment lock.

## What was retained and why

`capabilities.json` records every extracted symbol's original module and actual
consumers. Local functions were copied with their dependency closure; unrelated
stage runners, grids, training selectors and historical analyses were excluded.

| Capability | Current or specific planned consumer |
|---|---|
| Uniform finite-pool refinement, local/full-context generation, fraction masking, steering probabilities | matched_regime generation and planned swaps/flips/both |
| Frozen features, focal pooling, scorer loading | both active training families |
| ELECTRA word-aligned representations and A/B comparisons | matched_regime judge_flip, judge_matched and certificates |
| Joint-error CP intervals and bounded group-mass optimization | matched_regime.certificate |
| Exact non-padding input key and source/global/focal duplicate counts | planned unused-natural-data exclusions; retained from sampling audit |
| Source preparation including EWT, base-deprel mapping, retained-word alignment | planned matched-regime EWT extension and unused-natural-data source preparation |
| Task-appropriate accuracy, macro-F1, cross-entropy; spans only for span tasks | shared readout evaluation, including the retained EWT route |
| Same-word/different-label, distinct-sentence pair accuracy | existing lion/eval.py; no copied evaluator |
| Lexical counts, majority, ambiguity and unseen/missing-mass baselines | language_checks and variance_decomposition; old diagnostics copies archived |
| Protected focal pieces, source identity, exact reconstruction, raw token IDs, supervised-position selection | retained proposal/steering masks, saved pools and encode_pool; no new filtering rules |

The historical duplicate/edit-distance/restoration reports remain archived. Their
raw IDs and source/focal alignment remain available for reanalysis; no fluency,
label-validity or reconstruction claim was added. MENTION and LWTR implementations
and unchanged MENTION checkpoints/results remain usable in paradigm_swaps.

Certificate distinctions: the active calculation is **A–B joint-error transfer**,
with CP reference/group-mass bounds and explicit support/dependence caveats.
Historical selector Learn-then-Test/CLT loss certificates and population-correctness
bin-transfer/DKW studies are archived separately. They are not renamed as the
active certificate or silently interchanged. Their exact calculations and sampling
audits are reproducible from the snapshot; no present consumer justified another
active implementation of each historical study.

ALL/FLIP/AGREED and full-FLIP comparisons remain in conf/matched_regime.yaml and
its recorded pools/checkpoints. Historical independent_judge configurations are
preserved in the snapshot and saved run configs rather than a separate framework.

## Planned controls and reproduction limits

The natural-unused-data-labelled-by-A control is essential and still **planned**:
see lion/matched_regime/PLANNED.md. This refactor did not generate its pool or train
its students. Source preparation, scorer access, identity exclusions, matched
training and metrics were retained for it.

No important completed comparison loses its source or artifacts. Historical
commands require the restored archive tree, not the reduced active package.
The active matched runner still consumes existing historical pools/checkpoints
for comparison; archiving code does not make those artifacts disposable.
The NER-specific generator/student orchestration is not claimed to be an already
implemented end-to-end EWT augmentation experiment. Its EWT preparation, alignment,
base labels and non-span metrics are retained; a new EWT protocol must wire them.

Validation: active imports/config composition, semantic AST comparison of extracted
functions with their archived definitions, matched config parameter parity, and
cached numerical checks. No new training, generation or encoder forwards.
