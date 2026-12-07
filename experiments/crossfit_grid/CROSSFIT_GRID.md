# Fresh full-train cross-fitted word/context cells

Run `bash scripts/run_crossfit_grid.sh`; Forge/Hydra protocol `crossfit_grid`.
Stages: prepare → teachers → benchmark → generate → report. This is a
matched_regime protocol, not a fifth experiment family.

Full Few-NERD coarse native train, one uniformly sampled focal per sentence,
random sentence-row 50/50 split. Existing BERT features are reused; both MLP
scorers are trained afresh on their respective full halves. Opposite teacher
argmax is compared with source gold, with confidence ≥0.5. No source-correctness,
old scorer-fold, selector, agreement or certificate filter. Shared raw native-dev
token macro-F1 selects the two teacher checkpoints. Test data are not used.

Word-only/context-only/both × same/flip = six modified cells. Context masks cover
round-half-up 50% of non-focal words across the sentence. Selected spans collapse
to one MLM mask each; sample whole non-continuation, non-special round-trip tokens
(punctuation retained), temperature 1, no top-k/p, one parallel pass. Unmasked
word pieces are preserved. No sequential/refinement/steering rule is inherited.
Actual changes on required axes are checked, not just selected masks.

Masking, piece compaction, eight completion draws, cell acceptance and scoring are
tensorized. Batches are length-bucketed with attention/masked-position budgets.
At most 64 draws per transformation, shared across its two label targets; a
six-hour generation limit protects against unreachable/rare cells. First accepted
example per cell is saved. Missing and unprocessed cells remain explicit.
Exact strings may repeat across randomly split training rows; the shared-string
count is reported, rather than silently changing the requested split unit.

GPU 0 only, allocator limited to 8 GiB, small batches, no DataParallel. No other
process is changed. Benchmark output includes measured GPU throughput and budget
projections. Packed token IDs/alignment, source/focal references, pseudo-labels,
confidence, teacher and attempts are stored in shards. Rejected examples and the
whole pool's frozen features are not stored. The focal-example multiplier is not
a multiplier of fully supervised tokens: augmented rows supervise only one word.

The entity-swap vs diverse size-matched cell-subset comparison comes next. Its
original-data inclusion and finite entity-swap budget must be explicit; this
launch does not quietly reuse the previous 2400-original student regime.

## Classification comparison

`bash scripts/run_crossfit_comparison.sh` runs prepare → selected frozen features
→ train → raw-test evaluation → report, with three paired student seeds.
Full original train and gold labels are common to baseline, MENTION and CELLS.
No corpus generation is resumed. MENTION uses one draw per eligible full-train
entity mention, with a different-string same-type occurrence donor; overlength
swaps are skipped. Sample its replaced-word labels uniformly to the common size.
CELLS deduplicates exact input plus focal span, then samples source-first random
passes to maximize source coverage at equal size. Its partial generation and
label/source distributions are reported rather than hidden. Matched size is the
smaller of the finite mention-token pool and distinct saved cell examples.
Only replaced/focal positions receive augmented loss. Same initialization,
original ordering, optimizer steps and total supervised-token budgets; ten epochs,
raw native-dev token macro-F1 checkpoint selection. Native Few-NERD and shared
CoNLL/WNUT/WikiANN raw tests use existing metric/mapping code. No scorer filters
are added to MENTION and its labels are not claimed verified in their new context.
Outputs: results/crossfit_comparison. GPU allocator cap remains 8 GiB; frozen
encoding and optimizer batches yield briefly to the colleague's GPU workload.

## Complete-only exclusive corpus (CPU)

`bash scripts/run_exclusive_cells.sh` starts the CPU-only search. It reuses the
same original anchors, two half-trained scorers, threshold .5 and 50% context
masking. Only four cells are allowed: word-only × same/flip and context-only ×
same/flip. A retained group is its original focal gold example plus exactly those
four augmented focal examples. Partial groups and both-changed cells are excluded.

Compatible cached cells are reused first, including all previously complete
four-cell groups. Search fills only missing cells, up to 512 total proposals per
transformation including prior attempts. Word-only failures are discarded before
spending additional context-search compute. A ring of 128 anchors replenishes
finished/discarded slots; length-compatible candidate batches are tensorized.
Fixed-context MLM distributions and repeated word-filler scorer results are
cached, preserving the original IID sampler. Reconstructed inputs are not scored;
identical context candidates within a batch are encoded once.

Progress logs: once per minute. Checkpoints: every two minutes and at group/
admission boundaries. Stops: 45 minutes without a completed group or 12 cumulative
active hours, both configurable. `touch results/exclusive_cells/STOP`, SIGINT or
SIGTERM requests a graceful save after the current small chunk. On resume remove
the STOP file and run the same command; in-flight tensors, counters and RNG resume
from checkpoint.pt. Completed groups are already in parts/*.pt. Originals and
source labels are referenced by corpus.json; final summaries are written on exit.

This conditions on finding all four outcomes. It does not claim representative
coverage of all anchors or verified true-label flips. No new student training is
launched by this command.

## Individual-cell matched-size ablation

`bash scripts/run_cell_ablation.sh` trains six separate cell-specific students
plus MENTION, each with N equal to the smallest earlier cell (16,824 labels).
The full-originals baseline and cached raw-test logits are reused from the
three-seed crossfit_comparison; only seven new readout heads are trained. No new
MLM generation, scorer training or encoder passes. The running exclusive CPU
search is independent and is not read or modified.

Exact source-first seeded selection indices, source coverage and label counts are
saved. Original full train, paired seeds 0/1/2, initialization, token schedule,
optimizer limits and native-dev token macro-F1 checkpoint selection match the
previous comparison. This is about 0.52% augmented supervision, versus 9.29% in
the earlier pooled comparison. It measures cell utility at equal small dose, not
the causal contribution of each cell to the earlier pooled improvement. Counts
are matched; source and label composition are not forced to match. F1 deltas on
raw native Few-NERD and shared CoNLL/WNUT/WikiANN tests are saved per seed and as
mean ± paired seed SE. Output: results/crossfit_cell_ablation/RESULTS.md and CSVs.
The cached-feature-only GPU job uses a 2 GiB allocator cap and inter-step pauses.

## Classification on the complete-only XOR corpus

`bash scripts/run_exclusive_classification.sh` compares original-only baseline,
ALL four new cells, each of the four cells separately, RANDOM_LABEL and MENTION.
Uses only results/exclusive_cells/parts (complete groups, no both-changed cells).
All original 131767 sentences and gold labels are common to every arm. ALL has
63692 augmented focal labels; each cell has 15923; RANDOM_LABEL uses the exact
same ALL inputs/order with one independent uniform draw from all nine labels per
row, seed20261205, fixed across epochs and student seeds. Original labels are not
randomized; chance matches with source/pseudo-label are allowed. MENTION reuses
same-type replacement features and is subsampled to 63692 labels. No new MLM
sampling, scorer training or source-correctness filters.

Three paired student seeds; same frozen block12+MLP and existing token-budget
schedule, raw native-dev token macro-F1 checkpoints, raw native Few-NERD and
shared CoNLL/WNUT/WikiANN span metrics. The identical full-original baseline is
reused. Individual cells share the 15923 source anchors and use one quarter of
ALL's augmentation dose; MENTION source/label composition can differ. The report
records absolute metrics, F1 changes, ALL-minus-random and ALL-minus-MENTION,
actual exposures and label distributions. Output: results/exclusive_classification.

Resume without a global wall limit:

```bash
bash scripts/run_exclusive_cells.sh exclusive.wall_hours=null
```

This restores saved candidates, caches, counters and RNG, keeps the 512-proposal
per-transformation exhaustion rule, and stops after 45 minutes without a new
complete group (or after all anchors are exhausted). Manual graceful stops and
periodic checkpoints remain enabled. The completed 12-hour summary is preserved
in results/exclusive_cells/history/2026-12-02_resume/.
