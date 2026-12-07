# Experiment Spec: Inward vs. Outward Causal Subspace Decomposition of Unmasked Encoder Layers

## Scientific Objective & Hypothesis

In a frozen bidirectional masked language model (MLM) such as BERT with layers $\ell \in \{1, \dots, L\}$ and hidden dimension $d$, an **unmasked** token representation $H_i^\ell(X) \in \mathbb{R}^d$ at an intermediate layer $\ell < L$ is not trained to decode $X_i$ directly. Its pretraining gradient flows exclusively through layers $> \ell$ to help predict **other** masked tokens $X_j$ ($j \neq i$).

We hypothesize that $H_i^\ell(X)$ mixes distinct linear subspaces corresponding to:
1. **Lexical identity** ($U_{\text{lex}}^\ell$): static word-type information invariant to context.
2. **Inward context** ($U_{\text{in}}^\ell$): information from $X_{-i}$ describing *what token $i$ is in this context*.
3. **Outward broadcast / relay** ($U_{\text{out}}^\ell$): information in $H_i^\ell$ causally read by layers $> \ell$ to predict *other* masked tokens $X_j$ ($j \neq i$).

This experiment tests **(a)** whether $U_{\text{out}}^\ell$ and $U_{\text{in}}^\ell$ geometrically and causally separate inside unmasked BERT layers $\ell = 1, \dots, L$, and **(b)** whether removing the **outward-only overhang** ($U_{\text{out}}^\ell \setminus U_{\text{in}}^\ell$) preserves or improves a frozen-encoder NER head (especially out-of-domain), while degrading BERT's predictions of other tokens.

---

## General Protocol & Split Hygiene

- Use the frozen pretrained MLM encoder $h$ across layers $\ell \in \{1, \dots, L\}$ (keep $\ell = L$ as a boundary control where outward gradients vanish).
- Use a consistent word-to-subword convention for focal position $i$. For layer-$\ell$ forward-pass interventions in Stage 2, apply the subspace intervention to all subword pieces of the focal word $i$ (or state clearly if restricting to single-piece words for the causal verification).
- **Strict split separation:** Estimate all subspaces, means, and lenses strictly on an **unlabeled** estimation split (no NER labels, no test/validation sentences). Evaluate causal MLM verification on a separate unlabeled held-out split, and train/evaluate NER heads on the standard train/in-domain/OOD splits already in the pipeline.

---

## Stage 1: Label-Free Estimation of the Subspaces (Per Layer $\ell = 1, \dots, L$)

### 1.1 Lexical vs. Context Variance Decomposition (Baseline)
On the unlabeled estimation split, group unmasked focal-word representations $H_i^\ell(X)$ by surface word form $W_i = w$ (using words with sufficient frequency to estimate within-word covariance reliably). Define:
- Word mean: $\mu_w^\ell = \mathbb{E}[H_i^\ell \mid W_i = w]$.
- Centered context shift: $\tilde{H}_i^\ell(X) = H_i^\ell(X) - \mu_{W_i}^\ell$.
- Global mean & total covariance: $\bar{H}^\ell = \mathbb{E}[H_i^\ell]$, $\Sigma_H^\ell = \mathrm{Cov}(H_i^\ell)$.
- Lexical covariance: $\Sigma_{\text{lex}}^\ell = \mathrm{Cov}(\mu_W^\ell)$.
- Context-variance covariance: $\Sigma_{\text{ctx}}^\ell = \mathbb{E}_W[\mathrm{Cov}(H_i^\ell \mid W)]$.

Let $U_{\text{PCA}}^\ell(r)$ denote the top-$r$ eigenvectors of $\Sigma_H^\ell$, and $U_{\text{lex}}^\ell(k)$ the top-$k$ eigenvectors of $\Sigma_{\text{lex}}^\ell$.

### 1.2 Inward Subspace ($U_{\text{in}}^\ell$) via the Inward Masked Lens
For each sentence $X$ and focal word $i$, compute the **pure inward contextual target** by masking *only* focal word $i$ (all its subword pieces) and taking BERT's final-layer MLM probability distribution:
$$
p_i^{\text{mask}} = p_{\mathrm{MLM}}(\cdot \mid X_{-i}, \text{[MASK]}_i) \in \Delta^{|\mathcal{V}| - 1}.
$$
(For multi-piece words, either restrict the lens to single-piece words or target the first piece's masked distribution—be consistent and report the choice.)

For each layer $\ell$, fit an affine translator $(A_\ell \in \mathbb{R}^{d \times d}, b_\ell \in \mathbb{R}^d)$ plugged into BERT's frozen final LayerNorm and unembedding matrix $W_U$:
$$
\hat{p}_\ell(v) = \mathrm{softmax}\!\Big(\mathrm{LN}\big(A_\ell v + b_\ell\big)\, W_U\Big),
\qquad
\min_{A_\ell, b_\ell}\; \mathbb{E}_X\!\Big[\mathrm{KL}\big(p_i^{\text{mask}} \,\|\, \hat{p}_\ell(v)\big)\Big].
$$
Fit two versions:
- **Centered Inward Lens (primary):** $v = \tilde{H}_i^\ell(X) = H_i^\ell(X) - \mu_{W_i}^\ell$. Subtracting $\mu_w^\ell$ prevents the lens from guessing $p_i^{\text{mask}}$ via the focal word's own lexical identity.
- **Raw Inward Lens (reference):** $v = H_i^\ell(X)$.

Extract the **inward subspace** $U_{\text{in}}^\ell(k)$ as the top-$k$ right singular vectors of the linear readout operator $W_U^\top A_\ell$ (computed on the centered lens; also check covariance-weighted $W_U^\top A_\ell (\Sigma_{\text{ctx}}^\ell)^{1/2}$). Report held-out KL loss $\mathbb{E}[\mathrm{KL}(p_i^{\text{mask}} \| \hat{p}_\ell)]$ for both lenses across all layers $\ell = 1, \dots, L$.

### 1.3 Outward Subspace ($U_{\text{out}}^\ell$) via Outward MLM Attribution
For each sentence $X$ and **unmasked** focal position $i$, draw random MLM mask sets $M \subset \{1, \dots, n\} \setminus \{i\}$ (standard MLM masking rate on non-focal tokens, never masking $i$). Let $\tilde{X}$ be the resulting masked sentence and define the scalar **outward MLM log-likelihood**:
$$
m_{-i}(X, M) = \sum_{j \in M,\; j \neq i} \log p_{\mathrm{MLM}}(X_j \mid \tilde{X}).
$$
Compute the exact backpropagated gradient with respect to the unmasked focal vector at layer $\ell$:
$$
g_i^\ell(X, M) = \frac{\partial\, m_{-i}(X, M)}{\partial H_i^\ell} \in \mathbb{R}^d.
$$
Form the **outward active-subspace matrix**:
$$
\Sigma_{\text{out}}^\ell = \mathbb{E}_{X, M \not\ni i}\!\Big[g_i^\ell(X, M)\, g_i^\ell(X, M)^\top\Big] \in \mathbb{R}^{d \times d}.
$$
Because $g_i^\ell$ lives in the dual space of $H_i^\ell$ (so raw gradient magnitude ignores activation scale along each direction), compute **both**:
1. **Raw outward basis:** top-$r$ eigenvectors of $\Sigma_{\text{out}}^\ell$.
2. **Variance-matched outward basis (primary):** top-$r$ eigenvectors of $(\Sigma_H^\ell)^{1/2}\, \Sigma_{\text{out}}^\ell\, (\Sigma_H^\ell)^{1/2}$ mapped back to activation coordinates (or equivalently, the directions maximizing realized first-order outward variance $\mathbb{E}[((H' - H)^\top P_U g)^2]$).

Sanity check: confirm $g_i^L \equiv 0$ identically at the final layer $\ell = L$.

---

## Stage 2: Geometric Alignment & Causal Verification (Falsification Gate)

Run Stage 2 across all layers $\ell = 1, \dots, L$ and subspace ranks $r, k \in \{16, 64, 128, 256\}$.

### 2.1 Spectral & Geometric Diagnostics
1. **Effective rank** (normalized spectral entropy $\exp(H(\tilde{\lambda}))$ and cumulative variance explained at $r \in \{16, 64, 128, 256\}$) of $\Sigma_H^\ell$, $\Sigma_{\text{lex}}^\ell$, $\Sigma_{\text{ctx}}^\ell$, $W_U^\top A_\ell$, and $\Sigma_{\text{out}}^\ell$.
2. **Subspace overlap** across all pairs among $\{U_{\text{in}}^\ell, U_{\text{out}}^\ell, U_{\text{lex}}^\ell, U_{\text{PCA}}^\ell\}$: for orthonormal bases $Q_1 \in \mathbb{R}^{d \times k}$ and $Q_2 \in \mathbb{R}^{d \times r}$, compute principal angles $\cos \theta_m = \sigma_m(Q_1^\top Q_2)$ and the normalized overlap score
   $$
   \mathrm{Overlap}(Q_1, Q_2) = \frac{1}{\min(k, r)} \|Q_1^\top Q_2\|_F^2 \in [0, 1],
   $$
   comparing against the analytical random-subspace baseline $\max(k, r) / d$.
3. **Outward-only overhang subspace ($U_{\text{out}\setminus\text{in}}^\ell$):** Project the outward basis onto the orthogonal complement of the inward subspace:
   $$
   \tilde{Q}_{\text{over}} = (I - Q_{\text{in}} Q_{\text{in}}^\top)\, Q_{\text{out}},
   $$
   and take its orthonormalized top-$r_{\text{over}}$ left singular vectors (keeping singular values above a clear threshold, e.g. $> 0.5$, and recording the effective overhang dimension $r_{\text{over}}$).

### 2.2 Causal Forward-Pass Verification (Counterfactual Subspace Swap)
For any candidate subspace $U$ with orthonormal basis $Q \in \mathbb{R}^{d \times r}$ and orthogonal projector $P_U = Q Q^\top$, perform an **on-manifold counterfactual swap** at layer $\ell$ on held-out sentences $(X, M \not\ni i)$:
$$
\tilde{H}_i^\ell = P_U\, H_{i'}^\ell(X') \;+\; (I - P_U)\, H_i^\ell(X),
$$
where $H_{i'}^\ell(X')$ is an unmasked token representation sampled independently from another held-out sentence $X'$. Continue BERT's frozen forward pass from layer $\ell + 1$ to $L$ using $\tilde{H}_i^\ell$ at position $i$, and measure the **outward causal effect**:
$$
\Delta m_{-i}(U) = \mathbb{E}_{X, X', M \not\ni i}\!\Big[m_{-i}(X, M) - m_{-i}\big(X, M;\, \mathrm{do}(H_i^\ell = \tilde{H}_i^\ell)\big)\Big].
$$
Compare $\Delta m_{-i}(U)$ at matched rank $r$ across:
- $U_{\text{out}}^\ell$ (variance-matched and raw),
- $U_{\text{out}\setminus\text{in}}^\ell$ (the outward-only overhang),
- $U_{\text{in}}^\ell$ (inward subspace),
- $U_{\text{PCA}}^\ell$ (dominant variance / anisotropy control),
- $U_{\text{rand}}^\ell$ (random orthogonal subspace control, averaged over multiple draws).

Also measure the **inward causal effect** of the same swaps: how much does swapping $U$ increase the held-out KL of the Inward Masked Lens $\hat{p}_\ell(\tilde{H}_i^\ell)$ relative to $p_i^{\text{mask}}$?

**Falsification gate:** Before interpreting Stage 3, check two conditions:
1. $\Delta m_{-i}(U_{\text{out}}^\ell)$ is substantially larger than both $\Delta m_{-i}(U_{\text{rand}}^\ell)$ and $\Delta m_{-i}(U_{\text{PCA}}^\ell)$ at the same rank $r$ (confirming genuine outward causal localization, not just anisotropy/rogue dimensions).
2. $U_{\text{out}\setminus\text{in}}^\ell$ has nontrivial residual rank and produces a substantially larger $\Delta m_{-i}$ than matched-rank $U_{\text{rand}}^\ell$ and $U_{\text{PCA}}^\ell$ (confirming a real outward-only subspace orthogonal to inward identity).

---

## Stage 3: Downstream Frozen-Encoder NER Tests & Per-Token Diagnostics

Select a representative set of layers spanning early, middle, upper-middle, and final depth (e.g. $\ell \in \{3, 6, 9, 11, 12\}$, plus whichever layer has peak baseline NER F1). Keep the encoder, head architecture, training data, seeds, and evaluation protocol identical across all arms.

### 3.1 Representation-Projection Arms
Train and evaluate the frozen-encoder NER head $g$ on in-domain and OOD test sets (e.g. Few-NERD $\to$ CoNLL, WNUT, WikiANN; report Span-F1, Precision, Recall, and paired seed SEs) using:
1. **Baseline:** raw $H_i^\ell$.
2. **Outward-only erased:** $(I - P_{U_{\text{out}\setminus\text{in}}^\ell})\, H_i^\ell$.
3. **Full outward erased (ablation):** $(I - P_{U_{\text{out}}^\ell})\, H_i^\ell$.
4. **Inward + lexical kept:** $P_{\mathrm{span}(U_{\text{lex}}^\ell, U_{\text{in}}^\ell)}\, H_i^\ell$.
5. **PCA-erased control:** $(I - P_{U_{\text{PCA}}^\ell})\, H_i^\ell$ (matched to the exact erased rank of Arm 2).
6. **Random-erased control:** $(I - P_{U_{\text{rand}}^\ell})\, H_i^\ell$ (matched to the exact erased rank of Arm 2).
7. **Boundary reference (at $\ell = L$ only):** concatenated $[H_i^L(X),\; H_i^L(X_{-i}, \text{[MASK]}_i)]$ (tests whether adding the pure inward layer-$L$ representation recovers missing contextual signal).

### 3.2 Per-Token Diagnostic ("Receiver vs. Broadcaster" Hypothesis)
On held-out in-domain and OOD (especially WNUT / unseen-mention) test tokens, compute two label-free per-token scores at the best middle layer $\ell^*$ and at $\ell = L$:
- **Outward broadcast strength:** $B_i^\ell = \mathbb{E}_{M \not\ni i}\big[\|g_i^\ell(X, M)\|_2\big]$ (how strongly token $i$ influences other masked tokens).
- **Inward contextual deficit:** $D_i^\ell = \mathrm{KL}\big(p_i^{\text{mask}} \,\|\, \hat{p}_\ell(\tilde{H}_i^\ell)\big)$ (how poorly unmasked $H_i^\ell$ linearly reflects the masked contextual posterior) and $H(p_i^{\text{mask}})$ (how strongly the context constrains slot $i$).

Check whether baseline NER errors—especially on **unseen/rare entities** vs. seen entities—correlate with low outward broadcast strength $B_i^\ell$ (the "outward blind spot" prediction) or high inward deficit $D_i^\ell$, reporting binned error rates and AUROC / Spearman correlations.

---

## Required Report Outputs

1. **Layerwise curves ($\ell = 1, \dots, L$):**
   - Effective ranks of $\Sigma_H^\ell$, $\Sigma_{\text{lex}}^\ell$, $\Sigma_{\text{ctx}}^\ell$, $W_U^\top A_\ell$, and $\Sigma_{\text{out}}^\ell$.
   - Held-out KL of Centered and Raw Inward Masked Lenses.
   - Subspace overlap $\mathrm{Overlap}(U_{\text{in}}^\ell, U_{\text{out}}^\ell)$ vs. $U_{\text{lex}}^\ell$, $U_{\text{PCA}}^\ell$, and random baseline, plus overhang rank $r_{\text{over}}$.
2. **Stage 2 causal verification table** across layers and ranks $r \in \{16, 64, 128, 256\}$: $\Delta m_{-i}(U)$ and inward-KL shift for $U_{\text{out}}^\ell$, $U_{\text{out}\setminus\text{in}}^\ell$, $U_{\text{in}}^\ell$, $U_{\text{PCA}}^\ell$, and $U_{\text{rand}}^\ell$, with standard errors and explicit pass/fail readout on the falsification gate.
3. **Stage 3 NER results table** across selected layers and arms (in-domain + OOD): Span-F1, Precision, Recall, and seed-paired deltas against Baseline and against the matched-rank PCA/random controls.
4. **Per-token receiver-vs-broadcaster diagnostics:** error rates stratified by $B_i^\ell$, $D_i^\ell$, and seen vs. unseen focal words.