# Full-originals entity-swap vs cross-fitted cell comparison

## Question and comparison

Does augmentation constructed to cover different word/context and label outcomes help a tagger more than ordinary same-type entity replacement, at the same number of augmented training labels? We first built a reusable, cross-fitted word/context corpus, then trained three students: originals only (**baseline**), originals plus entity replacements (**MENTION**), and originals plus a size-matched selection from that corpus (**CELLS**). There is no method called “cell swaps”: **CELLS − MENTION** is the difference between the two augmented students.

## Data, representations and scorers

- Dataset: **Few-NERD, supervised split, coarse labels**, using all **131,767 native training sentences / 3,227,562 retained gold-labelled words**. Labels are O, art, building, event, location, organization, other, person and product. Dataset revision: `205f3e9c9f3577ea2561d43f2f62dc249ab92d5b`. The pipeline uses coarse IO labels; evaluation derives BIO by merging contiguous same-type words.
- Encoder: frozen **bert-base-cased, block 12**, with mean pooling over a word’s WordPieces. Head: **MLP 768→256→9**, ReLU and dropout 0.1. Previously cached frozen representations were reused; previous scorer weights and the old 2,400-sentence student subset were not reused.
- Fresh random **sentence-row** split of the complete training split: **65,883 / 65,884 sentences**, containing **1,609,679 / 1,617,883 words**. Split seed: 20261129. Train a fresh scorer on each half, with seeds 0 and 1. Both use their half’s original gold labels and raw native-dev token macro-F1 for checkpoint selection.
- Every source sentence receives **one uniformly sampled focal word**, including O words; focal seed 20261130. Candidates from half 0 are judged only by the scorer trained on half 1, and vice versa. No requirement that the scorer correctly predict the original input is imposed.
- Splits are disjoint by sentence-row identity, not deduplicated text: **3,279 exact model-input strings occur in both halves**. Therefore opposite-half scoring does not ensure that every source text is unseen by its scorer. Native test sets are not used for generation, model fitting or checkpoint selection.

## Building the six-cell corpus

For source focal word W, its surrounding sentence context C and original gold label Y, vary word identity and context identity. For each modified pattern, seek one candidate with the same predicted label as Y and one with any different predicted label:

| Input modification | Same-label target | Flip target |
|---|---|---|
| Different focal word, original context | word_same | word_flip |
| Original focal word, different context | context_same | context_flip |
| Different focal word and different context | both_same | both_flip |

Both unchanged-input cases are excluded. Thus the target is **six augmented focal examples plus one original anchor = 7× in focal-example units**. It is not seven fully labelled versions of every sentence.

Each proposal starts from the original sentence. Context-changing patterns randomly select **50% of non-focal word slots across the sentence**, using round-half-up and a minimum of one when context exists. Word-changing patterns also replace the focal span. Each selected word span is collapsed to one [MASK], then sampled using the frozen BERT MLM in **one parallel pass**. Fillers are whole, single-WordPiece vocabulary entries: no special/continuation tokens, exact tokenizer round-trip, punctuation retained; temperature 1, no top-k/top-p. Unselected words retain every original WordPiece. Context-only edits preserve the original focal pieces. No iterative scorer steering or learned selector is used.

Up to eight independent completions share a masked-input MLM distribution; the next round resamples the context mask. A required changed axis must **actually change**, not merely have been masked. A candidate is accepted into its target cell when the **opposite scorer’s top-class probability is ≥0.5** and its argmax is either equal to Y (same) or unequal to Y (flip). For flips, no particular alternative class is targeted, and probabilities are not summed over all alternative classes. The assigned augmented label is that argmax; only the focal position receives a training label. These are scorer-defined outcomes, not verified changes or preservation of true labels.

The first accepted candidate per cell is retained. Search is capped at **64 proposals per anchor/input-modification pattern**, shared by its same/flip targets, and stops searching a pattern once both targets are filled. There is also a **six-hour generation limit**. Anchors lacking context cannot fill context-changing patterns; budget-exhausted and unprocessed cases remain missing rather than being silently filled or retried indefinitely. Generation uses length-batched, tensorized masks/sampling/scoring on one shared GPU, with an 8 GiB PyTorch allocator cap.

### Actual corpus obtained

Generation hit the six-hour limit after **13,059,272 proposals**, processing **86,709 / 131,767 anchors** and leaving **45,058 unprocessed. It saved **330,710 focal examples**; **7,233 anchors** filled all six cells. This is a partial corpus, not the intended complete sevenfold corpus.

| Modified input | Same-label cell found | Flip cell found |
|---|---:|---:|
| Word only | 67,886 | 20,520 |
| Context only | 84,768 | 16,824 |
| Both | 84,521 | 56,191 |

## Building the two matched augmentation pools

**MENTION (entity swaps).** Enumerate all **340,180 gold entity mentions** in the full training split, using the coarse IO span convention. For each mention, draw one training-mention occurrence of the same type, conditioned on having a different exact token-ID string. Replace that entire mention and inherit its entity type for the donor words. Donor length may differ; sentence overflow beyond 512 WordPieces would be skipped. In this run, every mention was eligible and no swap was skipped for length or unavailable donors. This finite one-pass construction yielded **681,417 labelled replacement-word occurrences**. It is not an exhaustive enumeration of all possible donor combinations. No scorer/confidence/agreement filter is applied to these swaps. Inherited same-type labels are an augmentation assumption, not newly annotated gold in the modified sentence.

**CELLS.** Reuse the finished partial corpus without further MLM generation or scorer training. Deduplicate by exact non-padding input token IDs plus focal-span position: **330,710 → 330,420 distinct focal examples**, with **zero duplicate-label disagreements**. The selection procedure uses seeded randomized passes over source anchors, selecting one item per anchor before second items, etc., to favour source diversity if subsampling is necessary. **Here all 330,420 distinct examples fit and were used**; no additional balanced random cell subset was taken.

**Equal size.** Set N to the smaller available pool: **N=330,420 augmented labelled tokens per arm**. Uniformly subsample that many replacement-word occurrences from MENTION without replacement, using selection seed 20261202. A multiword replaced span can consequently contribute several selected focal losses, or only some of its replaced positions; other positions receive no augmented loss.

| Pool property | MENTION | CELLS |
|---|---:|---:|
| Selected augmented labels | 330,420 | 330,420 |
| Distinct source sentences | 100,804 | 86,675 |
| Assigned O labels | 0 | 219,960 (66.57%) |

Equal token counts do **not** imply equal source coverage, label distributions, edit types or label quality. MENTION contains entity labels only; CELLS includes O and uses cross-fitted pseudo-labels. These differences are part of the compared designs and limit attribution of any result to a single mechanism. Full per-label and per-cell counts are in `prepare/selection.json`.

## Student training and evaluation

All three students receive the **same complete original training pool and its original gold labels**. Both augmentation arms additionally have their selected N-item pool available; original sentences are not cleaned, relabelled or selected using a scorer. Only replaced/focal positions are labelled on augmented inputs.

- Same frozen encoder and MLP recipe as above. AdamW, learning rate 0.001, weight decay 0.01, gradient clip 1.0; 10 scheduled epochs, batch size 64 original sentences for defining the common step/token schedule.
- **Three paired seeds: 0, 1, 2.** Identical initial head weights, common dropout masks, original-example stream and training schedule across arms for a given seed. Each augmented batch mixes originals and variants in proportion to the pool’s labelled-token counts.
- **20,590 optimizer steps and 32,275,620 labelled-token presentations per arm and seed.** Baseline: all 32,275,620 are original tokens. Each augmented arm: **29,278,272 original + 2,997,348 augmented presentations** (9.2867% augmented). Thus total training budget is equal, while the augmented arms see fewer original-token presentations than baseline. The underlying original pool is the same; original exposure is equal between MENTION and CELLS.
- Select each head’s checkpoint independently on **raw native Few-NERD dev token macro-F1**, not span F1, and never on a test set. All arms use the same selection criterion.
- Evaluate untouched raw **Few-NERD native test**, plus **CoNLL-2003, WNUT and WikiANN** transfer tests using the existing span-F1/BIO/shared-label mapping. Shared transfer labels are O/PER/ORG/LOC; person→PER, organization/corporation/group→ORG, location/building→LOC, other unsupported types→O. No augmented inputs are used for evaluation.
- Previously cached raw-test frozen features are reused. All three full-data student heads are newly trained; this is not a comparison against the old small-data baseline.

## Classification results

Absolute test span F1 below is on a 0–100 scale, **mean ± seed SD**:

| Test | Baseline | MENTION | CELLS |
|---|---:|---:|---:|
| fewnerd | 69.100 ± 0.040 | 68.607 ± 0.163 | 68.838 ± 0.084 |
| conll2003 | 70.456 ± 0.792 | 68.774 ± 1.598 | 70.779 ± 0.411 |
| wnut | 47.004 ± 0.739 | 45.261 ± 2.550 | 49.040 ± 0.243 |
| wikiann | 40.851 ± 1.138 | 41.946 ± 0.360 | 42.070 ± 1.035 |

The following differences are **percentage points, mean ± paired seed SE**. Positive means the first method outperforms the second:

| Test | MENTION − baseline Δspan F1 | CELLS − baseline Δspan F1 | CELLS − MENTION |
|---|---:|---:|---:|
| fewnerd | -0.493 ± 0.081 | -0.262 ± 0.030 | +0.231 ± 0.094 |
| conll2003 | -1.682 ± 1.287 | +0.323 ± 0.654 | +2.005 ± 0.938 |
| wnut | -1.742 ± 1.090 | +2.036 ± 0.388 | +3.779 ± 1.371 |
| wikiann | +1.096 ± 0.796 | +1.220 ± 0.364 | +0.124 ± 0.795 |

CELLS has higher mean span F1 than MENTION on all four tests. Both augmented arms reduce native Few-NERD F1. CELLS improves mean transfer F1 over baseline on all three transfer sets, with the clearest gain relative to seed SE on WNUT. These are three-seed descriptive comparisons; the displayed SE is not a corpus-sampling confidence interval or a multiple-comparison significance test.

## Artifacts and runtime

- Classification comparison wall time: **2,820 seconds (47.0 minutes)**, including pool preparation, selected-feature encoding, training and evaluation. Earlier corpus generation consumed its separate six-hour limit; fresh half-scorer training took about 133 seconds.
- Corpus provenance, split/focal/generation seeds and teacher checkpoints: `../crossfit_grid/prepare/`, `../crossfit_grid/config.yaml`, `../crossfit_grid/teachers/`. Packed candidates and teacher/confidence/cell records: `../crossfit_grid/generate/parts/`.
- Selected pools, exact counts and source/label distributions: `prepare/MENTION.pt`, `prepare/CELLS.pt`, `prepare/selection.json`, `prepare/sizes.csv`.
- Training exposure: `train/budgets.csv`; selected epochs/dev scores: `train/dev_selection.csv`; student checkpoints: `train/seed*/model.pt`.
- Per-seed absolute span F1/precision/recall: `test/seqeval_per_seed.csv`. Absolute means/SD and paired baseline differences: `test/paired_summary.csv`. Direct CELLS−MENTION differences: `report/cells_vs_mention.csv`. Full resolved settings: `config.yaml`.

No new training, generation, rescoring or result selection was performed while expanding this description.
