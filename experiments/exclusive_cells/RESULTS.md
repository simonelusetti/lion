# Complete-only exclusive word/context augmentation

Retained **23,605 complete groups**: 23,605 original focal examples plus 94,420 augmented focal examples = **118,025 examples**, exactly 5× within the retained anchor population.

Every retained anchor has exactly one word-only/same-label, word-only/flip, context-only/same-label and context-only/flip example. No both-changed examples and no partial groups are exported. Originals are referenced through the unchanged source anchors file.

Stop reason: all_anchors_finished. Additional CPU proposals: 55,389,600; unique newly encoded candidates: 13,330,250; cumulative active runtime: 22.59 hours.

Same original one-focal-per-sentence anchors, two half-trained scorers, source-gold comparison and top confidence ≥0.5 as crossfit_grid. Compatible saved word/context cells are reused; additional search runs on CPU. Context masks sample 50% of non-focal words; word-only changes only the focal word. Same parallel whole-word MLM distribution and identity rejection, no steering or extra source-correctness filter.

At most 512 proposals per transformation including cached prior attempts. Word-only failure discards the anchor before spending context-search work. Completed/discarded slots are replenished with new anchors. Word-only MLM distributions and scorer outputs for repeated filler words are cached, without changing IID sampling. Context reconstructions are skipped and within-batch identical context candidates are scored once.

This corpus conditions on finding all four outcomes: it is a selected subset, not representative of every training word. Opposite-scorer outcomes are pseudo-labels, not verified label validity. Text duplicates across halves remain as documented in the original source run.

Progress: progress.json; resumable in-flight state and RNG: checkpoint.pt; completed groups: parts/*.pt; source split/IDs/gold: source_anchors in summary.json; anchor statuses: anchor_status.pt. Touch STOP or send SIGINT/SIGTERM to save and stop after the current small scoring chunk. Remove STOP before resuming the same command. Existing outputs are resumed, not overwritten.
