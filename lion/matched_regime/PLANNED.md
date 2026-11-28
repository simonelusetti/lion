# Planned matched comparisons — not yet implemented or run

1. **Unused natural data labelled by A vs generated data labelled by A.**
   Use natural sentences from A's fit pool outside the 2400 student originals.
   Preserve source identities and exact-input exclusions against student originals,
   validation, calibration and test inputs; document duplicates and sampling units.
   Use A's assigned labels in both arms, the same selected labelled-token count,
   student exposure/optimizer budget, initialization, seeds and checkpoint rule.
   Specify source-correctness eligibility consistently rather than changing it
   silently between arms. Focal-only natural supervision is the direct counterpart
   of generated focal-only supervision. Do not substitute full-sentence supervision
   without an explicit different comparison.

   A saw about 105414 / 2400 = 43.9 times as many fit sentences as the students.
   This control distinguishes generated-context benefits from transferring A's
   additional training supervision. It does not turn A's labels into verified gold.
   Retained prerequisites: `components/frozen_data`, `components/readouts`,
   `components/sampling.key`/`duplicate_counts`, `pools.fit_readouts` and existing raw-test evaluation.

2. **Swaps / flips / both.** Reuse paradigm pools and matched-regime generated
   pools. Specify the mixture before running; keep the total labelled count and
   training exposure equal, with focal/replaced positions as the only augmented
   loss positions. Keep MENTION and LWTR as substantive baselines. Evaluate using
   the same raw tests and word-type slices, without test-based arm selection.

Choose the remaining sampling/mixture settings with the experiment prompt; this
file records the control, not a fabricated implementation or completed result.
