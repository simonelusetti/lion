# Cross-fitted word/context cell corpus

Full Few-NERD train; one focal per sentence. 330,710 augmented focal examples from 131,767 source sentences. 7,233 anchors filled all six cells. Effective focal-example multiplier 3.510×; not a guarantee of label validity.

| Cell | Found | Coverage |
|---|---:|---:|
| word_same | 67886 | 51.52% |
| word_flip | 20520 | 15.57% |
| context_same | 84768 | 64.33% |
| context_flip | 16824 | 12.77% |
| both_same | 84521 | 64.14% |
| both_flip | 56191 | 42.64% |

Processed anchors: 86709; unprocessed: 45058. Total proposals: 13,059,272. Saved pool: 0.160 GiB.

Opposite-half teacher top class ≥0.5; same/flip relative to source gold. No source-correctness filter. Candidate labels are pseudo-labels, not verified true changes. Missing cells remain missing; original rows and all their gold labels are retained in prepare/anchors.pt.

Generated rows: packed input_ids, word_ids, offsets, anchor, focal, cell, assigned y, confidence, opposite teacher and acceptance attempt. Only the focal label is supervised. Runtime and budget are recorded in each stage. Benchmark is separate from generation.

The entity-swap versus diverse size-matched subset comparison remains next; it has not been silently run with the old 2400-sentence student regime.
