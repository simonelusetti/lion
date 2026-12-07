# Task: Diagnostic Pilot — Curved Pullback-Fisher Concept Erasure on BERT

Create a fresh, self-contained experiment directory `fisher_erasure_pilot/` (do not modify any existing project files or previous runs; you may reuse cached HuggingFace `bert-base-uncased` and `conll2003` data if already on disk). Implement, run, verify, and report the two-stage diagnostic pilot below.

## Objective
Test whether replacing flat input-space geometry (`MeanProj`, `LEACE`, `Full-Space MLP`, `MANCE`) with BERT's **point-dependent pullback MLM Fisher metric** $G_{\text{MLM}}^\ell(h)$ improves the **concept-erasure leakage vs. exact functional collateral damage (MLM output $D_{\mathrm{KL}}$ & control-concept preservation)** frontier, and isolate how much gain comes from **global Fisher anisotropy** ($\bar{G}_\ell$) vs. **point-dependent curvature** ($G_\ell(h)$).

---

## 1. Model, Data, Splits, and Concepts

- **Model:** Frozen `bert-base-uncased` (`BertForMaskedLM`), `eval()` mode, **`float32` everywhere** (no fp16/bf16, to avoid softmax variance underflow), loaded with **`attn_implementation="eager"`** so exact forward-mode `torch.func.jvp` works natively through all self-attention layers.
- **Layers:** $\ell \in \{6, 10, 12\}$ (1-indexed encoder outputs: output of `bert.encoder.layer[ell - 1]`).
- **Dataset:** CoNLL-2003 official `train`, `validation`, and `test` splits (via `datasets.load_dataset("conll2003")` / `eriktks/conll2003` or local cache).
- **Focal token selection:** Keep **single-WordPiece words** only (words whose BERT WordPiece tokenization has length 1), preserving the **full unmasked sentence** for BERT forward passes. To keep sequence batching clean and avoid within-sentence correlation, sample **at most 1 focal token per sentence** per task (or if a task like `plurality` needs more tokens from `validation`/`test`, allow multiple tokens per sentence while always tracking sentence IDs and verifying zero sentence overlap across `Fit`, `Audit-Train`, and `Eval`).
- **Three target concepts $Z$ (and built-in control tasks):**
  1. **`plurality` (binary, $K=2$):** CoNLL POS tag `NNS` ($Z=1$) vs. `NN` ($Z=0$) only. *Controls:* `chunk` (4-way: `NP`, `VP`, `PP`, `OTHER`) and `NER` (5-way BIO-stripped: `O`, `PER`, `ORG`, `LOC`, `MISC`).
  2. **`capitalized` (binary, $K=2$):** `word[0].isupper() and word.isalpha()` ($Z=1$) vs. lowercase alphabetic word ($Z=0$), **strictly excluding sentence-initial words (word index 0)**. *Controls:* `coarse_POS` (5-way) and `chunk`. *Downstream causal head:* `NER`.
  3. **`coarse_POS` (multi-class, $K=5$):** Map PTB POS tags to `{0: NOUN (NN*), 1: VERB (VB*, MD), 2: ADJ (JJ*), 3: ADV (RB*, WRB), 4: FUNC (DT, IN, CC, PRP*, TO, WDT, WP*, EX, PDT, RP)}` (drop punctuation/symbols). *Controls:* `chunk` and `NER`.
- **Disjoint splits (fixed seed `42`, zero leakage):**
  - **`Fit`** (from CoNLL `train`, up to 6,000 focal tokens per task): fits all linear erasers (`MeanProj`, `LEACE`, `Curved-Fisher LEACE`), average Fisher $\bar{G}_\ell$, `MANCE`'s $k$-NN manifold, the **guiding MLP probe** $q_\phi(Z \mid h)$, and all **frozen raw control probes / frozen NER head**.
  - **`Audit-Train`** (from CoNLL `validation`):
    - Stage 1: up to 2,000 focal tokens per task.
    - Stage 2: stratified **600 focal tokens** per task (balanced across classes of $Z$ as far as available).
    - Used **exclusively** to train fresh post-erasure audit probes (L2 logistic regression + 2-layer ReLU MLP, 3 seeds) on erased representations. Never evaluate leakage with the guiding probe $q_\phi$.
  - **`Eval`** (from CoNLL `test`):
    - Stage 1: all eligible test focal tokens (up to 3,000 per task).
    - Stage 2: stratified **400 focal tokens** per task.

---

## 2. Exact Pullback MLM Fisher Operator & Mandatory Unit Tests

For an unmasked sentence $X$ and focal token index $i$ at layer $\ell$, define $f_{>\ell}(h_i^\ell) \in \mathbb{R}^{|V|}$ as the MLM logits at position $i$ obtained by holding $H^\ell_{j \neq i}$ fixed, propagating through `bert.encoder.layer[ell:]` (no-op when $\ell=12$), and applying the frozen MLM head `cls.predictions` (dense -> GELU -> LayerNorm -> decoder + bias). Let $p = \mathrm{softmax}(z) \in \mathbb{R}^{|V|}$.

The exact pullback Fisher matrix is $G_\ell(h) = J_\ell(h)^\top (\mathrm{diag}(p) - p p^\top) J_\ell(h)$.

**Numerically stable centered implementation (mandatory — never use $\sum p v^2 - (\sum p v)^2$):**
- **Directional curvature $u^\top G_\ell(h) u$ (1 JVP):**
  1. Compute $v = J_\ell(h) u \in \mathbb{R}^{|V|}$ via `torch.func.jvp`.
  2. Center: $v_c = v - (p^\top v)\mathbf{1}$.
  3. Return $s(h) = \sum_{w=1}^{|V|} p_w v_{c,w}^2$.
- **Exact Fisher-vector product $G_\ell(h) w$ (1 JVP + 1 VJP):**
  1. Forward-mode JVP: $v = J_\ell(h) w$.
  2. Softmax Fisher action: $q = p \odot (v - (p^\top v)\mathbf{1})$.
  3. Reverse-mode VJP: $G_\ell(h) w = J_\ell(h)^\top q$ via `torch.autograd.grad(z, h, grad_outputs=q)`.
- Note: At $\ell=12$, $f_{>12}$ is strictly token-wise and can be batched across large token mini-batches (e.g., 256). At $\ell \in \{6, 10\}$, batch sentences by padded length (batch size 16–32) and differentiate only w.r.t. the focal token slice `h_focal`.

**Mandatory Unit Tests (must pass before Stage 1; abort and fix if any fail):**
1. **JVP accuracy:** Compare `jvp` against central finite difference `(f(h + eps*w) - f(h - eps*w)) / (2*eps)` ($\varepsilon = 10^{-4}$) on 5 tokens at $\ell=6, 10, 12$; require relative error $< 10^{-3}$.
2. **FVP symmetry & PSD:** On 5 tokens × 5 random pairs $(w_1, w_2)$ at $\ell=6, 10, 12$, verify $|w_1^\top (G_\ell w_2) - w_2^\top (G_\ell w_1)| / (|w_1^\top G_\ell w_2| + 10^{-12}) < 10^{-5}$ and $w^\top G_\ell w \ge -10^{-7}$.
3. **Second-order KL match:** Verify exact $D_{\mathrm{KL}}(p(\cdot \mid h) \| p(\cdot \mid h + \alpha w))$ matches $\frac{1}{2}\alpha^2 w^\top G_\ell(h) w$ for $\alpha = 10^{-3}$ within $1\%$ relative error.
4. **Curved-Fisher LEACE reduces to LEACE:** Verify that replacing local curvature matrices $S_n$ with $I_r$ in the Stage 1 solver recovers `LEACE`'s $W$ to $< 10^{-5}$ max abs diff.

**Stage 0 Curvature Telemetry (log first on Fit split for each layer & task):**
Report quantiles (`p5, p10, p25, p50, p75, p90, p95, p99`), `p90/p10` ratio, and fraction $< 10^{-8}$ of:
- Unmasked MLM entropy $H(p)$,
- Directional curvature $s(h) = u^\top G_\ell(h) u$ (for binary tasks; $\operatorname{tr}(S_n)/r$ for `coarse_POS`).
If $> 25\%$ of tokens have $s(h) < 10^{-8}$ at $T=1$, flag this clearly in `report.md` and also run a $T=2$ Fisher-metric arm (still always evaluating **exact $T=1$ MLM $D_{\mathrm{KL}}$**).

---

## 3. Stage 1 — Linear Erasure (All 3 Layers × All 3 Tasks)

On the `Fit` split, compute $\mu = \mathbb{E}[H]$, $\tilde{h} = h - \mu$, $\Sigma_{HH} = \mathrm{Cov}(H)$, $U_Z = \mathrm{Cov}(H, Y_Z) \in \mathbb{R}^{d \times K}$, and an orthonormal basis $U \in \mathbb{R}^{d \times r}$ ($r = K-1$) for $\mathrm{col}(U_Z)$. Fit all erasers of the form $r(h) = h - U W^\top (h - \mu)$ with $W^\top U = I_r$ (enforcing exact linear guardedness $\mathrm{Cov}(r(H), Y_Z) = 0$ on `Fit`), using ridge $\epsilon = 10^{-5}\operatorname{tr}(\Sigma)/d$ where needed:

1. **`MeanProj`:** $W = U$.
2. **`LEACE`:** $W = (\Sigma_{HH} + \epsilon I)^{-1} U \big(U^\top (\Sigma_{HH} + \epsilon I)^{-1} U\big)^{-1}$.
3. **`Curved-Fisher LEACE` (ours):**
   - For every `Fit` token $h_n$, compute $V_n = J_\ell(h_n) U \in \mathbb{R}^{|V| \times r}$ ($r$ JVPs), center columns $V_{n,c} = V_n - \mathbf{1}(p_n^\top V_n)$, and form $S_n = V_{n,c}^\top \mathrm{diag}(p_n) V_{n,c} \in \mathbb{R}^{r \times r}$.
   - **Binary ($r=1$):** $\Sigma_G = \frac{1}{N}\sum_n s_n \tilde{h}_n \tilde{h}_n^\top$, $w^* = (\Sigma_G + \epsilon I)^{-1} u / (u^\top (\Sigma_G + \epsilon I)^{-1} u)$.
   - **Multi-class ($r=4$):** Assemble $\mathcal{Q} = \frac{1}{N}\sum_n S_n \otimes (\tilde{h}_n \tilde{h}_n^\top) \in \mathbb{R}^{rd \times rd}$ ($3072 \times 3072$), and solve the exact KKT linear system minimizing $\frac{1}{2}\mathrm{vec}(W)^\top (\mathcal{Q} + \epsilon I)\mathrm{vec}(W)$ s.t. $W^\top U = I_r$.
   - Also check one mild clipping variant if heavy outliers dominate $s_n$: log `Curved-Fisher LEACE (raw)` as primary, and report `Curved-Fisher LEACE (p99-winsorized)` in CSV/appendix if `p99/p50 > 100`.
4. **`Unc-Affine Curved-Fisher` (binary tasks at $\ell \in \{10, 12\}$ only):** Parameterize $r(h) = h - u w^\top \tilde{h} + B \tilde{h}$ with $B = V_\perp C P_\perp^\top$ ($B u = 0$, where $P_\perp \in \mathbb{R}^{d \times 32}$ are the top-32 PCA directions of $\tilde{h}$ orthogonal to $u$, and $V_\perp \in \mathbb{R}^{d \times 32}$ are the top-32 PCA directions orthogonal to $u$ or learned freely with $u^\top$-projection), optimizing $\frac{1}{2N}\sum_n \delta_n^\top G_\ell(h_n)\delta_n$ on `Fit` (using L-BFGS / Adam on 1,024 `Fit` tokens) to test whether breaking rank-1 yields additional KL savings.

**Stage 1 Evaluation (on `Eval` split, mean ± paired SE over tokens):**
- Post-erasure audit **linear** probe accuracy/macro-F1 and **MLP** probe accuracy/macro-F1 (trained on erased `Audit-Train`, 3 seeds).
- **Exact full-vocab MLM $D_{\mathrm{KL}}(p_{\text{MLM}}(\cdot \mid h^\ell) \| p_{\text{MLM}}(\cdot \mid \tilde{h}^\ell))$** (mean, median, p90, and paired difference + t-stat vs. `LEACE`), computed by running $\tilde{h}^\ell$ through BERT layers $\ell+1 \dots 12$ + MLM head.
- MLM top-1 prediction agreement (`argmax p_erased == argmax p_orig`).
- Frozen control-probe macro-F1 / accuracy retention (`chunk`, `coarse_POS`, `NER`), plus frozen NER head $D_{\mathrm{KL}}(p_Y(\cdot \mid h) \| p_Y(\cdot \mid \tilde{h}))$.

---

## 4. Stage 2 — Pointwise Nonlinear Erasure (All 3 Layers × All 3 Tasks)

Run on the `Audit-Train` (600 tokens) and `Eval` (400 tokens) splits for each `(layer, task)`.

- **Guiding probe $q_\phi(Z \mid h)$:** 2-layer MLP (`768 -> 256 -> K`, ReLU, dropout 0.1, AdamW) trained on `Fit` raw activations (and a second guiding probe trained on `LEACE`-erased `Fit` activations for the `+LEACE` variants).
- **Erasure objective:** $\mathcal{L}_{\text{erase}}(h) = -\frac{1}{K}\sum_{k=1}^K \log q_\phi(k \mid h)$, gradient $g_Z(h) = \nabla_h \mathcal{L}_{\text{erase}}(h)$.
- **Compare 4 iterative nonlinear arms**, each run **standalone** and **`+LEACE` prepended** (`LEACE` applied before iterative stepping), recording snapshots at step counts $T \in \{1, 3, 5, 10, 20\}$ (freeze individual tokens once $\max_k q_\phi(k \mid h_t) \le \frac{1}{K} + 0.02$ so already-erased tokens stop incurring KL):
  1. **`Full-Space MLP`:** $h_{t+1} = h_t - \eta_{\text{euc}}\, g_Z(h_t) / (\|g_Z(h_t)\|_2 + 10^{-8})$. Pick $\eta_{\text{euc}}$ so typical tokens reach stopping in ~5–15 steps (e.g., calibrate on 64 `Fit` tokens so median steps to stop $\approx 10$).
  2. **`MANCE` (Avitan, Goldberg & Elazar, 2026):** Using `Fit` activations as reference manifold, find $k=50$ Euclidean nearest neighbors of $h_t$, center them, take top-$m=32$ SVD directions $U_{\text{loc}}$ and singular values $\sigma_1 \ge \dots \ge \sigma_m$, project $\tilde{g}_t = U_{\text{loc}}\operatorname{diag}(\sigma / \sigma_1) U_{\text{loc}}^\top g_Z(h_t)$, normalize and step with calibrated $\eta_{\text{mance}}$, clipping $\|h_t - h_0\|_2 \le 2.0\, r_i$ where $r_i$ is the mean distance to the $k$ neighbors of $h_0$.
  3. **`Const-Fisher` (curvature ablation):** Precompute the **constant averaged Fisher** $\bar{G}_\ell = \frac{1}{512}\sum_{n=1}^{512} G_\ell(h_n) \in \mathbb{R}^{768 \times 768}$ on 512 stratified `Fit` tokens by accumulating exact top-$K_{\text{top}}=32$ vocabulary-logit Jacobian outer products $\sum_{k=1}^{32} p_{(k)} (g_k - \bar{g})(g_k - \bar{g})^\top$. **Verify** $\bar{G}_\ell$ accuracy against exact matrix-free $\frac{1}{512}\sum_n w^\top G_\ell(h_n) w$ on 16 random unit vectors $w$ (log top-32 probability mass and relative error; increase $K_{\text{top}}$ to 64 if relative error $> 5\%$). Precompute $(\bar{G}_\ell + \lambda I)^{-1}$ once and step along $d_t = (\bar{G}_\ell + \lambda I)^{-1} g_Z(h_t)$, trust-normalized by $\sqrt{d_t^\top (\bar{G}_\ell + \lambda I) d_t}$.
  4. **`Curved-Fisher` (ours):** At every step $t$, solve $(G_\ell(h_t) + \lambda I)\, d_t = g_Z(h_t)$ matrix-free via **8 Conjugate Gradient iterations** (warm-started from $d_{t-1}$ when $t > 1$, tracking relative CG residual), and take the trust-normalized step:
     $$
     h_{t+1} = h_t - \eta_{\text{fish}}\,\frac{d_t}{\sqrt{d_t^\top (G_\ell(h_t) + \lambda I)\, d_t + 10^{-12}}}.
     $$
     - Set primary damping $\lambda = 10^{-2} \cdot \operatorname{tr}(\bar{G}_\ell)/d$ (logged explicitly). Also run a damping sensitivity check $\lambda = 10^{-1} \cdot \operatorname{tr}(\bar{G}_\ell)/d$ at Layer 10 across all 3 tasks.
     - Calibrate $\eta_{\text{fish}}$ (and `Const-Fisher`'s $\eta$) on 64 `Fit` tokens so median steps to stop $\approx 10$ (matching the step resolution of `Full-Space` and `MANCE` so Pareto curves overlap cleanly!).

**Stage 2 Evaluation (at every snapshot $T \in \{1, 3, 5, 10, 20\}$):**
- Fresh post-erasure **audit MLP** and **audit logistic** accuracy/macro-F1/AUROC (trained on erased `Audit-Train`, 3 seeds, evaluated on erased `Eval`).
- **Exact full-vocab MLM $D_{\mathrm{KL}}(p_{\text{MLM}}(\cdot \mid h^\ell) \| p_{\text{MLM}}(\cdot \mid \tilde{h}^\ell))$** (mean, median, p90 ± paired SE) + MLM top-1 agreement.
- **Matched-leakage comparison table:** For each `(layer, task)`, select the snapshot $T$ of each arm closest to complete erasure (and/or linearly interpolate exact MLM $D_{\mathrm{KL}}$ at matched held-out audit MLP accuracy — e.g., within $\pm 1$ pp of `MANCE`/`Curved-Fisher`'s converged leakage) and report paired MLM $D_{\mathrm{KL}}$ ratios (`MANCE / Curved-Fisher`, `Full-Space / Curved-Fisher`, `Const-Fisher / Curved-Fisher`) with paired SEs.
- **Cramér–Rao floor check (step $T=1$):** Compare observed first-step exact MLM $D_{\mathrm{KL}}$ across all arms against the theoretical local lower bound $\Delta_i^2 / (2\, g_Z(h_i)^\top (G_\ell(h_i) + \lambda I)^{-1} g_Z(h_i))$ where $\Delta_i = |\mathcal{L}_{\text{erase}}(h_0) - \mathcal{L}_{\text{erase}}(h_1)|$.
- **Control-concept preservation & non-circular NER causal check:** Accuracy/macro-F1 of frozen raw-trained control probes (`chunk`, `coarse_POS`, `NER`) and exact frozen NER head $D_{\mathrm{KL}}(p_Y(\cdot \mid h) \| p_Y(\cdot \mid \tilde{h}))$ (especially comparing `plurality` vs. `capitalized`!).

---

## 5. Pre-Registered Gates & Deliverables

Save checkpoints after each `(layer, task)` so runs are resumable. Produce:
- `fisher_erasure_pilot/report.md` — concise summary report containing:
  1. Unit-test pass/fail status & Stage 0 curvature telemetry table ($H(p)$ and $s(h)$ quantiles + `Const-Fisher` $\bar{G}_\ell$ approximation error).
  2. **Stage 1 table** (all layers × tasks × linear arms: audit linear/MLP acc, exact MLM $D_{\mathrm{KL}}$ mean/median/p90 ± paired SE, paired diff vs. `LEACE`, MLM top-1 agreement, control-probe F1, NER $D_{\mathrm{KL}}$).
  3. **Stage 2 matched-leakage table** (all layers × tasks × nonlinear arms, standalone and `+LEACE`: audit MLP/linear acc, exact MLM $D_{\mathrm{KL}}$ mean/median/p90 ± paired SE, ratios vs. `Curved-Fisher`, control-probe F1, NER $D_{\mathrm{KL}}$), plus the Layer 10 $\lambda$-sensitivity check and Cramér–Rao step-1 check.
  4. **Explicit Pass/Fail verdict on the 3 pre-registered gates:**
     - **Gate 1 (Linear Theory):** `Curved-Fisher LEACE` beats `LEACE` on exact MLM $D_{\mathrm{KL}}$ by $> 1.96$ paired SE and $\ge 15\%$ reduction at matched linear guardedness.
     - **Gate 2 (Nonlinear SOTA):** At matched held-out audit MLP leakage ($\pm 1$ pp), `Curved-Fisher` achieves $\ge 1.5\times$ lower exact MLM $D_{\mathrm{KL}}$ than both `Full-Space MLP` and `MANCE` with equal-or-better control-probe F1.
     - **Gate 3 (Curvature vs. Anisotropy):** `Curved-Fisher` ($G_\ell(h_t)$) beats `Const-Fisher` ($\bar{G}_\ell$) on exact MLM $D_{\mathrm{KL}}$ by $> 1.96$ paired SE at matched leakage.
  5. Wall-clock runtimes per stage/arm and any numerical/implementation caveats observed.
- Raw CSVs (`stage0_telemetry.csv`, `stage1_linear.csv`, `stage2_pareto.csv`, `stage2_matched.csv`) and Pareto plots (`pareto_layer6.png`, `pareto_layer10.png`, `pareto_layer12.png` showing Audit MLP Leakage vs. Exact MLM $D_{\mathrm{KL}}$ on log scale).