# Task: Large-Scale Explorative Study — Sentence-Level Probability-Matrix Inversion for Form–Meaning Disentanglement in BERT

Create a fresh, self-contained experiment directory `prob_matrix_inversion/` (do not modify any existing project files or previous experiment directories; reuse cached HuggingFace `bert-base-uncased` and previously downloaded `SemCor`, `WordNet`, `CoarseWSD-20`, `SWORDS`, `SCWS`, `CoNLL-2003`, `NRB`, `WTS` assets from disk wherever present).

**Execution rule:** Run all stages end-to-end autonomously without pausing for confirmation. Save checkpoints after every stage/variant so the run is fully resumable. Cap GPU allocator cleanly (respecting shared GPU usage if applicable). Target total wall-clock runtime: **1.5–3.0 hours** (auto-measure throughput in Stage 0 and only downscale sentence caps if projected total runtime would exceed 4.0 hours; never stall).

---

## Core Hypothesis
In a frozen contextual encoder (`bert-base-uncased`), a sentence $X = (x_1, \dots, x_i, \dots, x_n)$ induces a $|V| \times n$ matrix of token probability distributions:
- **Column $i$ (signifier / self):** the unmasked focal token distribution $p_i(\cdot \mid X)$, strongly peaked on the literal surface spelling $x_i$.
- **Columns $j \neq i$ (signified / discourse effect):** the leave-one-out masked distributions $p_j(\cdot \mid X_{\setminus j})$ for other positions $j \neq i$, capturing how word $x_i$ constrains the rest of the sentence.

Instead of assuming a global linear subspace or single-layer locality, we optimize a continuous **Layer-0 replacement input vector** $\tilde{e}_i \in \mathbb{R}^{768}$ for the focal token (keeping all BERT weights and all other words $x_{j \neq i}$ frozen) by backpropagating the divergence to a **form-ignorant target probability matrix**:
$$
\mathcal{L}(\tilde{e}_i)
\;=\;
\underbrace{\frac{1}{|J|}\sum_{j \in J} D_{\mathrm{KL}}\!\Big(p_j\big(\cdot \mid X_{\setminus j}\big)\;\Big\|\; p_j\big(\cdot \mid \tilde{e}_i,\, X_{\setminus \{i,j\}}\big)\Big)}_{\mathcal{L}_{\text{other}}: \text{ preserve exact discourse effect on other tokens}}
\;+\;
\lambda_{\text{self}}\,\underbrace{D_{\mathrm{KL}}\!\Big(p_i\big(\cdot \mid \tilde{e}_i,\, X_{\setminus i}\big)\;\Big\|\; p_i^{\text{ign}}\Big)}_{\mathcal{L}_{\text{self}}: \text{ make column } i \text{ spelling-ignorant}}
\;+\;
\gamma\,\underbrace{\|\tilde{e}_i - e_{\text{anchor}}\|_2^2}_{\text{mild trust regularization}}.
$$
Propagating $\tilde{e}_i^*$ forward through frozen BERT yields a coherent **whole-network trajectory** $\tilde{h}_i^0, \tilde{h}_i^2, \tilde{h}_i^4, \tilde{h}_i^6, \tilde{h}_i^8, \tilde{h}_i^{10}, \tilde{h}_i^{12}$ with zero word-sense labels and zero global linear subspace assumptions.

---

## 1. Model, Unigram Prior, and Dataset Construction

- **Model:** Frozen `bert-base-uncased` (`BertForMaskedLM`), `eval()` mode, `float32`, TF32 disabled. (Standard attention is fine here — only standard reverse-mode autograd through $\tilde{e}_i$ is needed, so fast SDPA / eager whichever is cleanest and numerically exact in `float32`.)
- **Empirical corpus unigram prior $q_0 \in \Delta^{|V|-1}$:** Compute smoothed WordPiece unigram probabilities over `CoNLL-2003 train` (+ `SemCor` non-eval tokens if helpful; add Laplace smoothing $\alpha = 1.0$ across all 30,522 WordPieces so $\log q_0$ is finite everywhere; save `unigram_q0.pt`).
- **Focal-token convention:** Single-WordPiece focal words (exact match; for multi-piece spans in `NRB`/`WTS`, restrict to single-WordPiece entities—which `NRB`/`WTS` already predominantly are—and log exact kept counts).
- **Other-token target set $J$ per sentence:**
  - Primary: up to **$M = 4$ non-adjacent** ($|j - i| \ge 2$ original words) non-punctuation, non-special positions $j$ per sentence, chosen deterministically (fixed seed `42`, preferring content / non-stopword positions first so $p_j$ carries genuine semantic signal; if a short sentence has $< 2$ far content positions, fall back to any $|j - i| \ge 2$, then $|j - i| \ge 1$, and record `n_far_targets` and sentence length for stratification!).
  - Target distributions $p_j^{\text{orig}} = p_j(\cdot \mid X_{\setminus j})$ (each with **only** position $j$ masked at input, focal token $i$ unmasked) and $p_i^{\text{mask}} = p_i(\cdot \mid X_{\text{mask } i})$ (with **only** position $i$ masked) are precomputed once per sentence under `torch.no_grad()`.
- **Five Evaluation Benchmarks (fixed seed `42`, strict zero overlap with any classifier training split):**
  1. **`SemCor` ($2 \times 2$ cross-sentence form vs. meaning):** Select **120 polysemous single-WordPiece target lemmas** that have complete 4-cell coverage (`SL`, `PS`, `SYN`, `CL`), sampling up to 12 occurrences per lemma across its senses (~1,200–1,400 unique focal sentences; ensure synonym partners for `SYN` are included in the inverted sentence pool!).
  2. **`SWORDS` (Anti-`[MASK]` same-sentence human synonym vs. meaning-change):** Select **150 targets** from `SWORDS` dev+test having both human-good (`score > 0.5`) and human-bad (`score == 0`) single-WordPiece substitutes. For each target, invert the original sentence + up to 2 good substitutes + up to 2 bad substitutes (~650–750 unique focal sentences, yielding ~1,500+ binary pairs + continuous scores).
  3. **`SCWS` (Human 0–10 contextual meaning ratings):** Select **400 sentence pairs** = **ALL single-WordPiece same-word pairs** (~200 pairs) + stratified different-word pairs across the full 0–10 human rating range (~750–800 unique focal sentences).
  4. **`NRB` + `WTS` (Zero-retraining downstream entity typing when names lie vs. normal text):** Stratified **400 single-WordPiece `NRB` sentences** + **400 single-WordPiece `WTS` sentences** (800 unique focal sentences, balanced across `PER`, `LOC`, `ORG`).
  5. **`CoarseWSD-20` (Modern Wikipedia WSD & sense clustering):** **10 diverse nouns** (*apple, bank, bass, crane, java, mouse, plant, spring, trunk, club* — or first 10 alphabetical single-WordPiece nouns) × **60 stratified occurrences each** (600 unique focal sentences).
  - Deduplicate exact `(sentence, focal_index)` pairs across datasets before running inversion (total pool $\approx 3{,}800\text{–}4{,}200$ unique focal sentences).

---

## 2. All Inversion Variants & Built-In Confound Controls

Every single method produces representations $\tilde{h}_i^\ell$ across **all 7 inspected layers** $\ell \in \{0, 2, 4, 6, 8, 10, 12\}$ on the **exact same sentences**!

### A. Cheap / Non-Inversion Confound Controls (Mandatory — must be beaten!)
1. **`Raw`:** Untouched BERT forward pass with $e_{x_i}$.
2. **`[MASK]`:** Untouched BERT forward pass with $e_{\text{[MASK]}}$ at position $i$.
3. **`Interp-0.5` (Trivial linear blend control):** $\tilde{e}_i = 0.5\, e_{x_i} + 0.5\, e_{\text{[MASK]}}$ (zero backprop — directly tests whether inversion does anything beyond sliding linearly from `[MASK]` toward $e_{x_i}$!). Also test **`Interp-0.25`** ($0.25\, e_{x_i} + 0.75\, e_{\text{[MASK]}}$).
4. **`Drop-0.3` (Zhou et al., ACL 2019 baseline):** Apply 30% random coordinate dropout to $e_{x_i}$ (averaged over 4 draws).
5. **`Random-Matched` (Matched step-norm control):** $\tilde{e}_i = e_{\text{[MASK]}} + r$, where $r$ is a random vector matched to the exact L2 norm $\|\tilde{e}_i^* - e_{\text{[MASK]}}\|_2$ of `Inv-MaskPrior` (verifies gains aren't generic noise away from `[MASK]`).
6. **`FisherTopK_k256` (Prior best linear baseline at Layers 6, 8, 10):** Load directly from `form_meaning_fisher_scaled/` if present (else skip with note) for head-to-head comparison against global linear subspace pruning.

### B. Five Explorative Probability-Matrix Inversion Variants (Full Suite)
Optimize $\tilde{e}_i$ per sentence (batched in mini-batches of 16 sentences $\times$ ($M+1$) masked/unmasked copies for fast GPU throughput) using Adam with cosine LR decay (`lr = 0.08 -> 0.008`, `T_steps = 40` — verify/adjust `lr` and $\lambda_{\text{self}}$ once in Stage 0 on 64 held-out sentences before launching the full pool!):

1. **`Inv-MaskPrior` (Primary — Grammar-preserving spelling ignorance):**
   - Init: $\tilde{e}_i^{(0)} = e_{\text{[MASK]}}$.
   - Column-$i$ target: $p_i^{\text{ign}} = p_i^{\text{mask}}$ (contextual `[MASK]` distribution — suppresses literal spelling spike without breaking syntax).
   - Objective: $\mathcal{L}_{\text{other}} + \lambda_{\text{self}} D_{\mathrm{KL}}(p_i(\tilde{e}_i) \| p_i^{\text{mask}}) + \gamma \|\tilde{e}_i - e_{\text{[MASK]}}\|_2^2$.
2. **`Inv-Unigram` (Your exact corpus-unigram ignorance proposal):**
   - Init: $\tilde{e}_i^{(0)} = e_{\text{[MASK]}}$.
   - Column-$i$ target: $p_i^{\text{ign}} = q_0$ (empirical corpus unigram distribution).
   - Objective: $\mathcal{L}_{\text{other}} + \lambda_{\text{self}} D_{\mathrm{KL}}(p_i(\tilde{e}_i) \| q_0) + \gamma \|\tilde{e}_i - e_{\text{[MASK]}}\|_2^2$.
3. **`Inv-OtherOnly` (Critical ablation — $\lambda_{\text{self}} = 0$!):**
   - Init: $\tilde{e}_i^{(0)} = e_{\text{[MASK]}}$.
   - Objective: $\mathcal{L}_{\text{other}} + \gamma \|\tilde{e}_i - e_{\text{[MASK]}}\|_2^2$ (ZERO penalty on column $i$! Tests whether simply reconstructing $p_{-i}$ from `[MASK]` naturally avoids spelling, OR whether BERT re-invents the spelling unless explicitly penalized!).
4. **`Inv-Simplex` (Critical anti-adversarial on-manifold control!):**
   - Parameterize $\tilde{e}_i = \sum_{v \in \mathcal{C}_i} \alpha_v E[v]$ as an **exact convex combination** ($\alpha = \mathrm{softmax}(a)$) over real BERT vocabulary embeddings!
   - To keep this fast and expressive, let $\mathcal{C}_i$ be the union of `[MASK]` + the **top-512 highest-probability vocabulary tokens** from $p_i^{\text{mask}}$ + the **top-128 nearest embedding neighbors** of $e_{x_i}$ (explicitly **excluding the exact token $x_i$** in a clean `Simplex-ExclSelf` variant, OR allowing full $\mathcal{C}_i$ with $\mathcal{L}_{\text{self}}$ toward $p_i^{\text{mask}}$ — run **`Inv-Simplex` with full $\mathcal{C}_i$ + $\mathcal{L}_{\text{self}}(p_i \| p_i^{\text{mask}})$** as the strict on-manifold counterpart to `Inv-MaskPrior`, plus report `Simplex-ExclSelf` in Stage 0 ablation!).
   - Directly tests whether `Inv-Free` relies on off-manifold adversarial directions or genuine semantic interpolation!
5. **`Inv-FromRaw` (Initialization-invariance check!):**
   - Identical loss to `Inv-MaskPrior`, EXCEPT initialized at $\tilde{e}_i^{(0)} = e_{x_i}$ (raw word embedding) with anchor $e_{\text{[MASK]}}$.
   - Directly measures cosine similarity between $\tilde{h}_i^\ell(\text{from } \text{[MASK]})$ and $\tilde{h}_i^\ell(\text{from Raw})$: high convergence proves an intrinsic fixed point; low convergence exposes path/initialization dependence!

### C. Stage 0 Calibration & Focused Ablations (Before Full Run, ~5–10 min)
On a disjoint **64-sentence calibration sample** (20 `SemCor`, 20 `SWORDS`, 24 `NRB`):
- Sweep $\lambda_{\text{self}} \in \{0.05, 0.2, 1.0\}$ and $\gamma \in \{0.0, 0.01, 0.1\}$ for `Inv-MaskPrior` and `Inv-Unigram` to confirm:
  1. $\mathcal{L}_{\text{other}}$ drops by $\ge 60\text{–}80\%$ from `[MASK]`'s baseline $\mathcal{L}_{\text{other}}$ (proving $\tilde{e}_i^*$ actually restores the word's effect on surrounding tokens!),
  2. Column-$i$ self-probability $p_i(x_i)$ drops sharply relative to `Raw` (proving surface-form erasure at column $i$!),
  3. Optimization converges smoothly within 40 steps without NaNs or exploding norms.
- Fix ONE clean $(\lambda_{\text{self}}, \gamma)$ pair per variant from Stage 0 (never tuned on evaluation scores!) and log the entire Stage 0 sweep table.
- Also run a quick **`all` ($|j - i| \ge 1$) vs. `far` ($|j - i| \ge 2$)** target-mask ablation on 200 `SemCor` + 100 `SWORDS` sentences to verify whether non-adjacent masks still outperform all masks under nonlinear inversion.

---

## 3. Comprehensive Multi-Angle Evaluation (Across Layers $\ell \in \{0, 2, 4, 6, 8, 10, 12\}$)

### Evaluation 1 — Internal Physics, Anti-Adversarial Audit & Qualitative Decoding
For every inversion variant (aggregated across the full pool):
- **Optimization fidelity:** Initial (`[MASK]`) vs. Final $\mathcal{L}_{\text{other}}$ (exact KL on target columns $j \in J$, PLUS **held-out validation columns** $j' \notin J$ on 200 sentences — **critical check** proving $\tilde{e}_i^*$ didn't just overfit the 4 chosen masked positions $J$, but generalizes to *unseen* masked words in the same sentence!!).
- **Column-$i$ spelling suppression:** Mean $p_i(x_i)$, top-1 self-echo rate (`argmax p_i == x_i`), entropy $H(p_i)$, and $D_{\mathrm{KL}}(p_i \| p_i^{\text{ign}})$.
- **Manifold & step geometry:** Mean $\|\tilde{e}_i^* - e_{\text{[MASK]}}\|_2$, $\|\tilde{e}_i^* - e_{x_i}\|_2$, cosine$(\tilde{e}_i^*, e_{x_i})$, distance to nearest real BERT token embedding, and **initialization convergence** cosine between `Inv-MaskPrior` and `Inv-FromRaw` at every layer.
- **Residual Lexical-Identity Probe (can a fresh probe still decode the literal word $x_i$?):** On the 120 `SemCor` lemmas (split 70/30 by sentence), train a fresh L2 logistic regression and 2-layer MLP to predict the **exact surface word ID $x_i$** from $\tilde{h}_i^\ell$ (at layers 0, 6, 10, 12) for every arm (`Raw`, `[MASK]`, `Interp-0.5`, `Drop-0.3`, `Inv-*`). Lower = more genuinely spelling-ignorant!
- **Qualitative Examples Table (`qualitative_examples.md` + excerpt in `report.md`):** Print **15 real examples** (5 `SemCor` polysemous pairs, 5 `SWORDS` swaps, 5 `NRB` lying-name sentences like *"Obama is located in..."*) showing: sentence, original word, top-5 MLM predictions at column $i$ for `Raw` vs. `[MASK]` vs. `Inv-MaskPrior` vs. `Inv-Unigram` vs. `Inv-Simplex`, and top-5 nearest vocabulary embeddings to $\tilde{e}_i^*$!

### Evaluation 2 — All 5 External / Geometric Benchmarks (Every Layer $\ell \in \{0, 2, 4, 6, 8, 10, 12\}$)
1. **`SemCor` ($2 \times 2$ cross-sentence form vs. meaning):** Word-macro `SL`, `PS`, `SYN`, `CL`, `PS - SYN`, and **`R_lex` ± 95% word-bootstrap CI** (500 resamples). Also report **`R_lex` stratified by context richness** (short/low-$\mathcal{L}_{\text{other}}$ gap vs. rich/high-$\mathcal{L}_{\text{other}}$ gap sentences, splitting at the median of $\mathcal{L}_{\text{other}}(\text{[MASK]})$ — directly testing our theoretical prediction about short neutral sentences!).
2. **`SWORDS` (Anti-`[MASK]` same-sentence human swaps):** Binary AUROC (`score > 0.5` vs `score == 0`), per-target paired rank accuracy, and continuous Spearman $\rho$ — plus stratified by $\mathcal{L}_{\text{other}}(\text{[MASK]})$!
3. **`SCWS` (400 human-rated pairs):** Overall Spearman $\rho$ (± 95% CI), Same-Word $\rho$, Different-Word $\rho$, and spelling-inflation gap!
4. **`NRB` + `WTS` (Zero-Retraining Downstream Entity Typing — Both Linear AND Nonlinear MLP!):**
   - Train standard **raw-BERT** entity-typing heads (both L2 linear `C=1.0` AND 2-layer MLP `768 -> 256 -> 5`, ReLU, dropout 0.1, 3 seeds) on full `CoNLL-2003 train` **raw** features at Layers $\ell \in \{6, 8, 10, 12\}$.
   - **Without retraining or touching those classifiers**, evaluate them directly on the **inverted representations** $\tilde{h}_i^\ell(\tilde{e}_i^*)$ (and all confound controls: `Raw`, `[MASK]`, `Interp-0.5`, `Interp-0.25`, `Drop-0.3`, `Random-Matched`, `Inv-MaskPrior`, `Inv-Unigram`, `Inv-OtherOnly`, `Inv-Simplex`, `Inv-FromRaw`) on the 400 `NRB` and 400 `WTS` sentences!
   - Report macro-F1 & accuracy (mean ± seed SE) on `NRB` and `WTS`, plus **flip analysis** on `NRB` (what % of `Raw`'s surface-name mistakes flip to the right contextual entity type under `Inv-*`, vs. how many correct `WTS` predictions break!).
5. **`CoarseWSD-20` (10 modern Wikipedia nouns × 60 occurrences):** 5-fold linear WSD accuracy, 1-NN WSD accuracy, `SL - PS`, and cosine silhouette score across layers!

---

## 4. Deliverables

Write all outputs inside `prob_matrix_inversion/`:
- `report.md` — clear, sober, exhaustive summary containing:
  1. Stage 0 calibration sweep, runtime breakdown, and exact dataset counts.
  2. **Table 1 (Internal Physics & Generalization to Held-Out Columns $j' \notin J$):** $\mathcal{L}_{\text{other}}$ on target vs. held-out columns, column-$i$ self-echo rate & entropy, step norms, `Inv-MaskPrior` vs. `Inv-FromRaw` convergence, and **Lexical-Identity Probe accuracy**!
  3. **Table 2 (`SemCor` + Context-Richness Stratification):** `PS`, `SYN`, `R_lex` ± 95% CI across key layers (0, 4, 6, 8, 10, 12) for all controls & inversion variants.
  4. **Table 3 (`SWORDS` & `SCWS`):** Human synonym AUROC / paired rank / Spearman + `SCWS` overall / same-word / diff-word $\rho$ & spelling-inflation gap.
  5. **Table 4 (`NRB` & `WTS` Zero-Retraining Downstream Entity Typing — Linear AND Nonlinear MLP!):** Macro-F1 ± seed SE, accuracy, and mistake-flip rates across Layers 6, 8, 10, 12.
  6. **Table 5 (`CoarseWSD-20`):** 1-NN accuracy, 5-fold linear WSD accuracy, and silhouette score.
  7. **Table 6 (Key Ablations):** `Inv-MaskPrior` vs. `Inv-Unigram` vs. `Inv-OtherOnly` vs. `Inv-Simplex` vs. `Inv-FromRaw`, plus `far` vs. `all` mask ablation.
  8. **Qualitative Excerpt:** 8–10 concrete examples (including `NRB` lying names & `SemCor` homonyms) showing top-5 decoded MLM tokens before vs. after inversion and nearest vocab embeddings to $\tilde{e}_i^*$.
  9. **Honest Synthesis:** Clearly state whether probability-matrix inversion beats ALL cheap confound controls (`[MASK]`, `Interp-0.5`, `Drop-0.3`, `Random-Matched`), whether `Inv-Free` turns adversarial compared to `Inv-Simplex`, and where it genuinely succeeds vs. fails.
- Full CSVs (`stage0_calib.csv`, `internal_physics.csv`, `semcor_layers.csv`, `swords_layers.csv`, `scws_layers.csv`, `nrb_wts_zero_retrain.csv`, `coarsewsd_layers.csv`, `ablations.csv`), `qualitative_examples.md`, and clean plots (`layer_trajectories.png`, `rlex_vs_swords_inversion.png`, `nrb_vs_wts_mlp.png`).