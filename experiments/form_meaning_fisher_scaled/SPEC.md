# Task: Scaled-Up Unsupervised Discourse-Fisher Metric Experiment on BERT (6-Dataset Suite)

Create a fresh, self-contained experiment directory `form_meaning_fisher_scaled/` (do not modify any existing files or previous pilot directories; you may reuse cached `bert-base-uncased`, `conll2003`, `semcor`, `wordnet`, and `swords` assets if already present on disk).

**Execution rule:** Run all stages end-to-end autonomously without pausing for confirmation. Save per-stage checkpoints so runs are resumable. Expected runtime: ~15–35 minutes on a single GPU.

---

## Objective
Scale up our unsupervised non-adjacent discourse-Fisher metric ($\bar{G}_{\text{disc,far}}^\ell$) on frozen `bert-base-uncased` with tight numerical estimation, test how strongly it separates **contextual meaning** from **surface spelling** across our **6 locked-in datasets** (`SemCor`, `CoarseWSD-20`, `SWORDS`, `SCWS`, `NRB`, `WTS`), and check:
1. Whether tighter estimation + stronger spectral scaling ($\alpha \in \{0.25, 0.5, 0.75, 1.0\}$) or hard dimension truncation (`FisherTopK`) pushes spelling bias ($R_{\text{lex}}$) much lower without hurting human-judged synonym discrimination (`SWORDS`) or contextual similarity (`SCWS`),
2. Whether **local per-token** discourse Fisher $G_{\text{disc,far}}^\ell(h)$ beats the **global averaged** matrix $\bar{G}_{\text{disc,far}}^\ell$, and
3. Whether the unsupervised Fisher representation improves downstream **WSD (`CoarseWSD-20`)** and **ambiguous entity typing (`NRB` vs. `WTS`, plus `CoNLL -> WNUT` fallback/complement)**.

---

## 1. Model, Layers, and Scaled-Up Unsupervised Fisher Estimation

- **Model:** Frozen `bert-base-uncased` (`BertForMaskedLM`), `eval()` mode, `float32` everywhere, TF32 disabled, `attn_implementation="eager"`.
- **Layers:** $\ell \in \{2, 4, 6, 8, 10\}$ (1-indexed encoder outputs `bert.encoder.layer[ell - 1]`).
- **Unlabeled Fisher estimation corpus (zero sense/task labels!):**
  - Sample **4,096 distinct sentences** from CoNLL-2003 `train` (filtering to length $\ge 6$ words; verify zero exact sentence overlap with every evaluation dataset). Pick 1 single-WordPiece content focal token $i$ per sentence.
- **High-precision unbiased Monte Carlo score estimation (fixing Pilot 3's 17% noise):**
  - For each layer $\ell \in \{2, 4, 6, 8, 10\}$:
    1. **`G_disc_far` (Primary — non-adjacent $|j - i| \ge 2$ original words):** For each sentence, separately mask $m = 3$ non-punctuation tokens $j$ with $|j - i| \ge 2$. Run BERT from layer $\ell \to 12$ + frozen MLM head at position $j$ ($T = 1.0$). Draw **$S = 16$** i.i.d. full-vocabulary samples $y^{(s)} \sim p_j$ and accumulate $\bar{G}_{\text{disc,far}}^\ell = \frac{1}{N m S} \sum g g^\top$ ($4096 \times 3 \times 16 = 196{,}608$ unbiased rank-1 score outer products per layer!).
    2. **`G_disc_all` (Adjacent-included ablation, Layers 4, 6, 8 only):** Same with any $j \neq i$ (on 2,048 sentences × $m=3$ × $S=16$) to verify `far > all` at high precision.
    3. **`G_form_mlm` (Self-identity Fisher ablation, $T = 3.0$, Layers 4, 6, 8 only):** Unmasked position $i$ logits at $T = 3.0$, $S = 16$ draws on 2,048 sentences.
    4. **`Sigma_total`:** Empirical covariance of all unlabeled tokens on the same 4,096 sentences (for `PCA-Removed` anisotropy control).
- **Mandatory numerical validation (same-sample comparison, no corpus-mismatch confound):**
  - On a **matched 256-sentence subset** at Layer 4 and Layer 6, compare $w^\top \bar{G}_{\text{disc,far}}^{(256,\text{MC})} w$ against exact matrix-free JVP+VJP $\frac{1}{256}\sum_{n=1}^{256} w^\top G_{\text{disc,far}}(h_n) w$ across 16 random unit vectors $w$. Log exact pass count within 5% and 10%, median error, and max error. (With $256 \times 3 \times 16 = 12{,}288$ draws, expect $< 5\%$ median error; full 4,096-sentence variance is $4\times$ smaller still.)
  - Log eigenvalue spectra (`trace`, `effective_rank`, `top10_share`, `top100_share`, `top384_share`) for every layer.

---

## 2. Methods Compared (Drop Failed `OursC / Sigma_type`!)

For every layer $\ell \in \{2, 4, 6, 8, 10\}$ (evaluate both **uncentered** [primary] and **eval-pool mean-centered** [sensitivity in CSVs]):

**Baselines:**
1. **`Raw`:** Untouched $h_i^\ell$.
2. **`[MASK]`:** Focal token replaced by `[MASK]`.
3. **`PCA-Removed` (Anisotropy control — All-But-The-Top):** Project out top-$k$ eigenvectors of $\Sigma_{\text{total}}^\ell$, for $k \in \{3, 10, 20\}$.
4. **`TypeMeanSub`:** Subtract unlabeled corpus word-type mean $\bar{h}_w^\ell$ (computed on CoNLL train + non-eval occurrences; log unseen coverage).
5. **`Supervised-LIS` (Word-disjoint ceiling, `Ait Hou & Hwa 2026`):** On `SemCor`, strictly 50/50 word-disjoint fit/eval split (fit top-$k$ PCA of WordNet synonym mean-differences on fit words only, $k \in \{10, 20, 50\}$, evaluate on held-out words).

**Our Unsupervised Discourse-Fisher Methods (zero labels!):**
6. **`FisherMetric_a{alpha}` (Smooth reweighting):**
   $$
   \tilde{h} = \big(\bar{G}_{\text{disc,far}}^\ell + \epsilon I\big)^{\alpha} h, \qquad \alpha \in \{0.25, 0.5, 0.75, 1.0\}, \quad \epsilon = 10^{-4}\operatorname{tr}(\bar{G}_{\text{disc,far}}^\ell)/768.
   $$
   *(Also evaluate `FisherMetric_all_a0.5` at Layers 4, 6, 8 for the `far` vs. `all` comparison.)*
7. **`FisherTopK_k{k}` (Hard dimension truncation — physically deletes the bottom $768 - k$ lowest-discourse-Fisher dimensions!):**
   Project $h$ orthogonally onto the span of the top-$k$ eigenvectors of $\bar{G}_{\text{disc,far}}^\ell$, for $k \in \{128, 256, 384, 512\}$ (no reweighting inside the kept subspace, AND also test `FisherTopK_weighted_k256` combining top-256 truncation with $\alpha=0.5$!).
8. **`GenFisher_a0.5` (Generalized Fisher ratio ablation, Layers 4, 6, 8 only):** Properly whitened generalized Fisher mapping $M = (G_{\text{form}} + \epsilon I)^{-1/2} \big[(G_{\text{form}} + \epsilon I)^{-1/2} G_{\text{disc,far}} (G_{\text{form}} + \epsilon I)^{-1/2}\big]^{1/2} (G_{\text{form}} + \epsilon I)^{-1/2}$ (symmetric PSD, zero non-orthogonal eigenvector blowup!).
9. **`LocalFisher_L6` (Curvature check — Layer 6 only, on a 250-pair stratified subset of `SemCor` + 250 `SWORDS` pairs):**
   For each target token $h_n$ in that subset, estimate its **own local** $G_{\text{disc,far}}^6(h_n)$ (3 far masks × 16 MC draws), and compare pairwise similarity using the **local symmetrized metric** $G_{\text{pair}} = \frac{1}{2}\big(G(h_1) + G(h_2)\big)$ (i.e., $\frac{h_1^\top G_{\text{pair}} h_2}{\sqrt{h_1^\top G_{\text{pair}} h_1}\sqrt{h_2^\top G_{\text{pair}} h_2}}$) directly against `Raw` and global `FisherMetric_a0.5` on the **exact same 250 pairs**.

---

## 3. All 6 Locked-In Datasets & Evaluation Protocols

Download/load all 6 datasets cleanly (fixed seed `42`; if any external URL fails, try mirrors cleanly, log the exact reason, and continue all remaining datasets without aborting):

1. **`SemCor` (Full Polysemous Cross-Sentence $2 \times 2$):**
   - Load full `nltk.corpus.semcor` + `wordnet`. Keep **all** eligible polysemous single-WordPiece content lemmas ($\ge 2$ distinct senses with $\ge 3$ occurrences each — aim for full coverage, ~300–400 words; cap per-word pairs at 100 per cell).
   - Report word-macro `SL`, `PS`, `SYN`, `CL`, `PS - SYN`, and **$R_{\text{lex}} = (\mathrm{PS} - \mathrm{SYN}) / (\mathrm{SL} - \mathrm{CL})$** with 95% word-level bootstrap CIs (500 resamples).
   - Also run the strict **50/50 word-disjoint** comparison vs. `Supervised-LIS` across all held-out words.

2. **`CoarseWSD-20` (Modern Wikipedia — Raw GitHub Files, NOT HuggingFace script):**
   - Clone `https://github.com/danlou/bert-disambiguation.git` (or fetch its `CoarseWSD-20` data directory directly) to load the 20 modern Wikipedia polysemous nouns with gold sense labels.
   - **Evaluation A (Geometry):** Compute within-dataset `SL` vs. `PS` separation (`SL - PS`, sense-clustering silhouette / 1-NN WSD accuracy) AND, for CoarseWSD-20 nouns whose senses map to WordNet synsets with synonym occurrences in the corpus/SemCor, compute modern-text $R_{\text{lex}}$.
   - **Evaluation B (Downstream WSD):** **5-fold cross-validated linear probe (L2 logistic regression) AND 1-NN WSD accuracy** per word (macro-averaged across all 20 nouns, mean ± SE across words), comparing `Raw`, `[MASK]`, `PCA-Removed`, `TypeMeanSub`, `FisherMetric_a{alpha}`, and `FisherTopK_k{k}`!

3. **`SWORDS` (Full Human Lexical Substitution — Anti-`[MASK]` Test):**
   - Clone/reuse `https://github.com/p-lambda/swords.git` and load **all** `dev` AND `test` instances (no 200-target cap!) with single-WordPiece target and candidate substitutions.
   - Report:
     - **Binary AUROC** and **per-target paired rank accuracy** separating human-approved synonyms (`score > 0.5`) from human-rejected meaning-changing substitutes (`score == 0`),
     - **Spearman $\rho$** between cosine similarity and continuous human substitution scores across all scored candidates (mean across targets ± SE).

4. **`SCWS` (Stanford Contextual Word Similarities — All 2,003 Human-Rated Pairs):**
   - Download `http://www-nlp.stanford.edu/~ehhuang/SCWS.zip` (fallback: `http://ai.stanford.edu/~ehhuang/SCWS.zip` or GitHub mirrors of `SCWS/ratings.txt`) and parse all 2,003 sentence pairs + human mean 0–10 ratings (mean-pool subwords if multi-piece; report both all-2003 pairs and single-piece subset).
   - Report **Spearman $\rho$** against human meaning ratings:
     - **Overall** (all 2,003 pairs, with 95% bootstrap CI),
     - **Same-word subset** (homonym/polysemy pairs — ~241 pairs!),
     - **Different-word subset** (synonyms/related/unrelated — ~1,762 pairs!),
     - **Spelling-inflation gap:** mean predicted similarity residual on same-word pairs minus different-word pairs matched at similar human ratings (tests directly whether `FisherMetric` stops over-scoring same-spelling homonyms!).

5. **`NRB` + `WTS` (Downstream Ambiguous Entity Typing — Ghaddar et al., TACL 2021):**
   - Attempt to download `NRB` and `WTS` from RALI (`http://rali.iro.umontreal.ca/rali/?q=en/wikipedia-annotated-data`) or `ghaddarAbs` GitHub repos / HuggingFace search.
   - **Protocol (frozen-encoder downstream classification — beyond distances!):**
     - Train a standard **L2-regularized linear classifier** (`C = 1.0`, plus `C = 0.1` check so weight decay interacts cleanly with `FisherMetric`, AND test `FisherTopK` hard truncation which blocks surface-form dimensions even without strong regularization!) on **CoNLL-2003 `train`** entity mentions (`PER`, `LOC`, `ORG`, `MISC`, `O`, 3 seeds) using frozen BERT Layer $\ell \in \{6, 8, 10\}$ transformed by each method (`Raw`, `[MASK]`, `PCA-Removed`, `FisherMetric_a{0.5, 1.0}`, `FisherTopK_k{128, 256, 384}`).
     - Evaluate entity-typing **macro-F1 & accuracy** on **`NRB`** (surface name fights context!) and **`WTS`** (normal entity control!), **PLUS** always also evaluate on **CoNLL-2003 `test`** (in-domain) and **`WNUT-17` `test`** (unseen/emerging entities, `datasets.load_dataset("wnut_17")` or local cache) so we get clean downstream entity-typing results even if NRB/WTS external links are offline!

---

## 4. Deliverables

Write all outputs inside `form_meaning_fisher_scaled/`:
- `report.md` — concise, publication-grade summary with:
  1. Dataset download status & exact counts (all 6 datasets + CoNLL/WNUT), Fisher MC validation check (exact vs. MC on matched 256 sentences), and eigenvalue spectra across Layers 2, 4, 6, 8, 10.
  2. **Table 1 (`SemCor` full + word-disjoint vs. `Supervised-LIS`):** $R_{\text{lex}}$ ± 95% CI, `PS`, `SYN`, `PS - SYN` across layers & methods (including $\alpha$ sweep and `FisherTopK` sweep).
  3. **Table 2 (`CoarseWSD-20`):** Modern-text WSD 1-NN accuracy & 5-fold linear-probe accuracy (plus `SL - PS` / $R_{\text{lex}}$) across methods & layers.
  4. **Table 3 (`SWORDS` full):** Good vs. bad AUROC, paired rank accuracy, and continuous Spearman $\rho$ across methods & layers.
  5. **Table 4 (`SCWS` all 2,003 pairs):** Overall Spearman $\rho$, Same-Word $\rho$, Different-Word $\rho$, and same-vs-different spelling-inflation bias across methods & layers.
  6. **Table 5 (`NRB`, `WTS`, `CoNLL`, `WNUT` downstream entity typing):** Entity-typing macro-F1 & accuracy (3 seeds, mean ± SE) comparing `Raw`, `[MASK]`, `PCA-Removed`, `FisherMetric`, and `FisherTopK`.
  7. **Table 6 (Ablations):** `G_disc_far` vs. `G_disc_all`, `GenFisher` vs. pure `FisherMetric`, and **Local per-token $G_{\text{disc,far}}(h)$ vs. Global $\bar{G}_{\text{disc,far}}$** at Layer 6.
  8. Wall-clock runtimes per stage and clear summary of which methods win or fail across the 6 datasets.
- Raw CSVs (`semcor_full.csv`, `semcor_disjoint.csv`, `coarsewsd20.csv`, `swords_full.csv`, `scws.csv`, `downstream_ner_nrb.csv`, `local_vs_global_l6.csv`, `fisher_spectra.csv`) and summary plots (`alpha_sweep.png`, `rlex_vs_swords_scws.png`).