# Fixed implementation choices

SPEC.md is the full requested protocol. Everything new is contained here; prior
experiments are unchanged. Score-gradient estimation, matched exact Fisher actions,
pooling and the word-disjoint oracle adapt the completed pilot's implementation.
Forge/Hydra tracks every stage; checkpoints allow stages to resume independently.

- All six datasets are available. SemCor has 1,969 eligible polysemous lemmas under
  the written rule, rather than the approximate 300–400 expectation. Consider all
  eligible lemmas, draw at most100 pairs per word/cell, and report how many words
  have the four cells required for a comparable Rlex. Do not manufacture missing SYN.
- CoarseWSD uses raw author files and released WordNet mappings. Pool native train
  and test instances for the requested stratified five-fold CV, shared across every
  method. Fit nouns in length buckets of5 x five multinomial logistic heads jointly
  on CPU in float32; C=1, free
  intercept, loss = mean CE + ||W||²/(2*C*n_fit). Cosine1-NN uses those same folds.
  Rare senses remain present. Report maximum gradient and iteration counts.
- The 4,096-sentence Fisher population reads ONLY CoNLL token strings, filters length
  >=6, and selects single-piece alphabetic non-stopwords using sklearn's fixed
  English stopword lexicon. No CoNLL POS, NER or sense labels select/fit Fisher.
  All evaluation input token-ID sequences are excluded before sampling.
- Far masks use ORIGINAL WORD distance>=2; exactly three separate single-position
  masks and sixteen full-vocabulary independent score samples. All/form use the
  specified first2,048 corpus sentences. Validation compares matched256/256 at
  layers4/6, using every one of the same three masks; no full/subset corpus mismatch.
  Report misses at5%/10% and continue the complete protocol without retuning S.
- Generic PCA uses ALL mean-pooled word-token vectors in those4,096 sentences;
  type means use the same raw corpus. Unseen types are unchanged. This matches the
  pilot's word-level representation convention. No Sigma_type metric is fitted.
- FisherTopK returns actual k-dimensional coordinates. The weighted256 control
  combines this with sqrt(eigenvalue+epsilon). The GenFisher map is precisely the
  new symmetric PSD expression, not the pilot's V lambda^a V^-1 mapping. Ridge in
  its form denominator is1e-4 trace(G_form)/768. No magnitude standardization undoes
  Fisher weighting, so fixed C genuinely interacts with its scale.
- Oracle training uses within-synset lemma-mean differences from the fit half of
  SemCor's lemma vocabulary, with BOTH endpoints in that half. Oracle and unsupervised
  held-word metrics share identical pairs, both endpoints outside the fit vocabulary.
  Held endpoints additionally exclude actual BERT token IDs used in oracle fit
  pairs, preventing inflected-form leakage across distinct lemma identities.
- SWORDS uses full dev AND test and all single-piece scored candidates; binary
  evaluation uses score>0.5 versus score0, while target-macro Spearman includes
  intermediate scores. Its MASK same-frame similarity is mathematically1; use that
  exact value, avoiding spurious discrimination from roundoff. Constant-target
  Spearman is undefined. Preserve all filtered/source counts and split-specific rows.
- SCWS retains all2,003 pairs and mean-pools target pieces; also report both-single-
  piece pairs. A target-centered510-piece window plus boundaries is available for
  contexts exceeding BERT's limit. Same-word means case-folded equality. Inflation
  matches each same-word pair to20 nearest-rated different-word pairs, with fixed
  source-order ties. Rho CIs use500 row bootstraps; SemCor CIs resample target words.
- Local L6:62 complete SemCor word quadruplets plus2 extra distinct pairs =250;
  one human-good and one human-bad candidate from125 SWORDS targets =250. Select
  only targets supporting three far masks. Store48x768 score factors per token;
  concatenating both tokens' factors computes exactly cosine under (G_a+G_b)/2.
  Compare Raw/global/local on precisely those saved pairs, with centered sensitivity.
- Downstream: all CoNLL train entity spans (mean of their pieces) plus individual O
  words, fixed five-class inventory. NRB/WTS only their annotated focal spans, NOT
  their surrounding O placeholders. Report three-class macro-F1 on NRB/WTS and
  five-class macro-F1 on CoNLL/WNUT, plus all5 as a secondary CSV metric. WNUT maps
  person/loc/corporation+group/product+creative-work to PER/LOC/ORG/MISC.
  These are gold-boundary typing results, not end-to-end NER span F1.
- Students are float32 L2 multinomial linear classifiers, C=1 and0.1, three seeds;
  maximum500 L-BFGS iterations and maximum-gradient tolerance1e-4. No class balancing,
  feature-wise whitening, or test-based choice of C/checkpoint/method. Save every
  model/prediction and optimization diagnostics. A shared mean shift is exactly
  absorbed by the free intercept, so centered linear rows reuse a reparameterized
  solution; centered cosine/1-NN results are computed separately.
- The optimizer subtracts a common mean as an EXACT coordinate preconditioner,
  then converts the free intercept back. Penalties and classifier functions are
  unchanged. Returned gradient diagnostics are in original coordinates. This is
  separate from the centered geometric-similarity sensitivity.
- Every covariance, encoder activation, score gradient and classifier parameter is
  float32, with TF32 disabled and eager attention. The GPU allocator is capped at
  6GiB and CPU threads at4; ongoing augmentation and colleague jobs are untouched.
  Features are memory-mapped by layer. Estimated storage is~14GiB for features,
  with~109GiB free before launch. The supplied archive has5,257 English NRB rows
  (counted from release) and5,192 WTS rows; the paper's stated NRB5,275 is not silently
  substituted for the actual release count.

Run all remaining stages: `bash form_meaning_fisher_scaled/launch.sh`.
Resolved configs, dataset sources and counts, stage/mode/layer checkpoints and raw
CSV outputs remain in this folder. This is a fixed exploratory grid; table-specific
best settings are descriptive and have no multiplicity-adjusted discovery claim.
