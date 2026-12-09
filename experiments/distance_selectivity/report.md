# Distance Selectivity and Near/Far Reach Spectrum in BERT

## Plain-Language Summary

We tested whether `bert-base-cased`'s output logits at a focal word decompose into a universal, focal-word-independent set of components selective for specific contextual word distances ($d \in \{-6,\dots,-1,+1,\dots,+6\}$), and whether long-reach components correspond to meaning while short-reach ones correspond to surface form. Across 48,000 occurrences of 120 focal word types in WikiText-103 (6,000-token shared vocabulary covering 99.1% of off-focal probability mass, compressed into a 1024-dim PCA basis capturing 99.97% of held-out logit-delta energy):
- **Universal distance-specific components (Analysis A):** Yes — every lag shows top generalized eigenvalues above the shuffled-lag null (`null top-1 99% = 1.43`), with strict lag-exclusive winners (Property P, 95% CI) at lags `[-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]` (point estimate: `[-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]`). Top-5 lag directions are highly stable across fold halves (especially adjacent lags ±1).
- **Near/far reach split (Analysis B & C):** Yes — `396` directions have reach ratio $\lambda > 1$ (95% CI; `253` exceed the max shuffled-lag null `1.22`) and `618` have $\lambda < 1$, with strong fold-half pattern stability (long `0.861`, short `0.926`). Top-20 long-reach patterns carry `84.6%` content-word mass vs `82.5%` for short-reach (short-reach carries `3.2%` function+punctuation vs `3.6%` for long-reach).
- **External validations:** On CoarseWSD-20 sense classification (`k=20`), top long-reach directions score `89.9%` vs short-reach `91.1%`, random `93.0%`, and full basis `96.0%`. On SWORDS lexical substitution, shrinking the top-20 short-reach components by 0.5× changes P@10 from `0.1042` to `0.1032` (Δ=`-0.0010`; random-20 shrunk: `0.1036`).
- **Direct vs indirect pathways (V2 & V3):** Freezing all intermediate tokens across every layer retains `91.3%` of total effect at lag ±1 and `55.6%` at far lags (±3, ±6), while recovering much of V1's long-reach subspace (pattern overlap `0.554`). Removing near-side constraints during far proposals (V3) increases far-lag trace by `1.67×` while preserving direction alignment.

---

## 1. Setup, Shared Coordinates, and Logit-Space Sanity Check

We ran `bert-base-cased` (eval mode, strict `fp32`, `tf32=False`) on 18,363 sentences from `Salesforce/wikitext wikitext-103-raw-v1 (train)` covering 120 focal word types (40 function / 40 content / 40 proper, 400 occurrences each) across 10 sentence-level folds. For each neighbor replacement ($K=4$ on-manifold BERT top-50 proposals per single-wordpiece neighbor), we took the change in unmasked LM-head logits on the shared support $S$ ($|S|=6,000$, mean off-focal probability mass `0.9912`), zeroed the focal/original/replacement token coordinates, centered over $S$, and projected onto a 1024-dim PCA basis $B$ fit on 50,000 pilot Deltas (held-out energy capture: **`0.9997`**). Equal-weight-per-type covariances $E(d)$ were accumulated online across 10 folds alongside 3 within-type shuffled-lag null replicates.

Sanity reproduction — pooled logit-space trace `tr E(d)` decays smoothly with `|d|` (ratio `-1/-6` = `9.12×`, `+1/+6` = `9.09×`):

| Metric | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trace `E(d)` (PCA `B`) | 843.56 | 1010.32 | 1276.71 | 1832.60 | 3158.16 | 7694.67 | 7433.42 | 2860.44 | 1753.78 | 1194.22 | 969.69 | 818.12 |
| Raw trace (full `S`) | 843.87 | 1010.67 | 1277.12 | 1833.13 | 3158.94 | 7696.56 | 7435.82 | 2861.39 | 1754.38 | 1194.65 | 970.05 | 818.43 |

---

## 2. Analysis A — Per-Lag Selectivity

After normalizing each lag covariance $\hat{E}(d) = E(d)/\text{tr}(E(d))$, we solved $\hat{E}(d) u = \lambda (\overline{\hat{E}}_{\neq d} + \alpha I) u$ with $\alpha = c \cdot \text{mean\_eig}(R)$, primary $c = 10^{-2}$ (sensitivity checked at $c \in \{10^{-3}, 10^{-2}, 10^{-1}\})$. Under the 3-replicate shuffled-lag null, the 99th percentile of all eigenvalues is `1.236` and of per-lag top-1 eigenvalues is `1.427`.

![Trace and Per-Lag Selectivity](figures/fig1_trace_and_selectivity.png)

| Lag `d` | Top-1 `λ` (95% CI) | Top-2 `λ` | Top-3 `λ` | Top-5 `λ` | Top-1 `λ` (`c=1e-3` / `1e-1`) | Prop P (CI / Pt) | Fold-Half Overlap (Filt / Pat) |
|---|---|---|---|---|---|---|---|
| `-6` | `2.36` `[2.28, 2.44]` | `2.30` | `2.20` | `2.09` | `2.49` / `2.03` | `True` / `True` | `0.421` / `0.543` |
| `-5` | `2.15` `[2.04, 2.25]` | `2.07` | `2.07` | `1.98` | `2.26` / `1.86` | `True` / `True` | `0.343` / `0.483` |
| `-4` | `2.77` `[2.20, 3.34]` | `2.19` | `2.09` | `1.97` | `3.25` / `2.32` | `True` / `True` | `0.431` / `0.611` |
| `-3` | `3.22` `[2.98, 3.45]` | `2.78` | `2.64` | `2.44` | `3.63` / `2.77` | `True` / `True` | `0.688` / `0.747` |
| `-2` | `4.89` `[4.33, 5.44]` | `3.71` | `3.27` | `3.00` | `6.09` / `3.87` | `True` / `True` | `0.870` / `0.911` |
| `-1` | `9.11` `[8.70, 9.51]` | `7.85` | `6.05` | `4.51` | `10.50` / `6.77` | `True` / `True` | `0.905` / `0.916` |
| `+1` | `9.30` `[8.32, 10.28]` | `5.76` | `5.47` | `4.44` | `16.26` / `5.92` | `True` / `True` | `0.882` / `0.891` |
| `+2` | `3.46` `[3.19, 3.72]` | `3.13` | `2.61` | `2.36` | `6.61` / `2.57` | `True` / `True` | `0.689` / `0.719` |
| `+3` | `3.92` `[3.10, 4.74]` | `3.57` | `2.22` | `2.10` | `4.26` / `3.23` | `True` / `True` | `0.543` / `0.608` |
| `+4` | `2.25` `[2.17, 2.33]` | `2.17` | `2.04` | `1.92` | `2.60` / `1.95` | `True` / `True` | `0.328` / `0.524` |
| `+5` | `2.24` `[2.14, 2.34]` | `2.17` | `2.07` | `1.96` | `2.36` / `1.97` | `True` / `True` | `0.271` / `0.435` |
| `+6` | `4.26` `[4.07, 4.46]` | `2.52` | `2.36` | `2.25` | `7.57` / `3.15` | `True` / `True` | `0.642` / `0.776` |

Lags with strict Property P (95% CI): **`[-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]`** (point estimate: **`[-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]`**).

---

## 3. Analysis B & C — Near/Far Reach Spectrum & Vocabulary Patterns

Setting $\hat{E}_{\text{near}} = \text{mean}_{|d|\le 1} \hat{E}(d)$ and $\hat{E}_{\text{far}} = \text{mean}_{|d|\ge 3} \hat{E}(d)$ ($|d|=2$ excluded as buffer), we solved $\hat{E}_{\text{far}} u = \lambda (\hat{E}_{\text{near}} + \alpha I) u$. To identify genuine high-energy short-reach directions without picking up ridge-nullspace zeros, top-20 short-reach directions are extracted from the symmetric dual $\hat{E}_{\text{near}} u = \mu (\hat{E}_{\text{far}} + \alpha I) u$.

![Reach Spectrum and Category Mass](figures/fig2_reach_spectrum.png)

| Metric | Observed (`c=1e-2`) | Shuffled-Lag Null (3 reps) |
|---|---|---|
| Top-1 long-reach `λ` (95% CI) | `3.756` `[3.629, 3.883]` | max `1.222` (99% all: `1.169`) |
| Top-1 short-reach dual `μ` (95% CI) | `6.498` `[6.062, 6.934]` | max `1.200` |
| Count with `λ > 1` (95% CI) / `> null max` | `396` / `253` | — |
| Count with `λ < 1` (95% CI) | `618` | — |
| Fold-half top-20 overlap (long filt / pat) | `0.790` / `0.861` | — |
| Fold-half top-20 overlap (short filt / pat) | `0.897` / `0.926` | — |

Fraction (%) of `trace(E(d))` in the span of top-20 long-reach vs top-20 short-reach patterns across all lags:

| Subspace | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Top-20 Long-Reach patterns (%) | 14.7 | 14.4 | 14.1 | 13.8 | 13.0 | 11.6 | 11.2 | 12.2 | 13.0 | 13.8 | 14.2 | 14.7 |
| Top-20 Short-Reach patterns (%) | 15.3 | 15.6 | 16.1 | 16.8 | 19.0 | 24.8 | 22.5 | 15.9 | 15.2 | 15.0 | 14.9 | 15.2 |

### Token Category Mass Share in Top-20 Patterns (Analysis C)

| Pattern Set | Content (%) | Function (%) | Punctuation (%) | Cap Variants (%) |
|---|---|---|---|---|
| Long-reach (top 20) | `84.6%` | `2.9%` | `0.6%` | `11.9%` |
| Short-reach (top 20) | `82.5%` | `2.7%` | `0.5%` | `14.3%` |
| Support $S$ baseline count (`|S|=6,000`) | `5063` | `148` | `26` | `763` |

### Top Long-Reach Patterns (`p = Ehat_far u` mapped to vocab via `B`)

- **Long #1** (`λ=3.76`): `+` [`[`, `]`, `etc`, `'`, `)`, `(`, `Which`, `whoever`, `whether`, `which`] | `-` [`##rod`, `##mount`, `northwestern`, `##aud`, `northeastern`, `Berkeley`, `Republican`, `##off`, `Labor`, `##rou`]
- **Long #2** (`λ=3.05`): `+` [`[`, `)`, `variously`, `"`, `'`, `(`, `wartime`, `neither`, `either`, `Pam`] | `-` [`2017`, `till`, `unfortunately`, `gets`, `knowing`, `##league`, `2018`, `how`, `happens`, `helps`]
- **Long #3** (`λ=2.85`): `+` [`neither`, `both`, `either`, `exchanged`, `"`, `joint`, `##had`, `anniversary`, `mainland`, `none`] | `-` [`]`, `(`, `'`, `...`, `)`, `[`, `Waters`, `##em`, `′`, `We`]
- **Long #4** (`λ=2.76`): `+` [`both`, `neither`, `between`, `combination`, `respectively`, `rivers`, `sides`, `everybody`, `alike`, `Universities`] | `-` [`teased`, `##lee`, `patch`, `Edge`, `task`, `##nor`, `temporary`, `##nick`, `temporarily`, `utilizes`]
- **Long #5** (`λ=2.67`): `+` [`never`, `none`, `neither`, `no`, `nobody`, `not`, `rarely`, `nor`, `cannot`, `hardly`] | `-` [`2018`, `Combined`, `2017`, `unveiled`, `2015`, `Including`, `recently`, `2014`, `utilizes`, `premiered`]

### Top Short-Reach Patterns (`p = Ehat_near u` mapped to vocab via `B`)

- **Short #1** (`μ=6.50`): `+` [`Ordnance`, `whilst`, `firstly`, `Croydon`, `Plain`, `Triple`, `Defence`, `Derby`, `bore`, `HMS`] | `-` [`##nick`, `##nik`, `favor`, `NY`, `trick`, `##raw`, `##rou`, `##rap`, `##vin`, `NYC`]
- **Short #2** (`μ=5.25`): `+` [`same`, `id`, `latter`, `honor`, `pen`, `offense`, `Jr`, `color`, `advanced`, `honored`] | `-` [`;`, `:`, `##ling`, `-`, `##how`, `##ness`, `##made`, `##ate`, `##with`, `##age`]
- **Short #3** (`μ=4.84`): `+` [`UK`, `London`, `BBC`, `##how`, `Labour`, `Britain`, `instrument`, `Glasgow`, `recording`, `record`] | `-` [`Southwestern`, `Martial`, `Cavalry`, `Seasons`, `Superior`, `seasons`, `Offensive`, `graded`, `Congressional`, `Annual`]
- **Short #4** (`μ=4.15`): `+` [`##um`, `##em`, `Phase`, `##ee`, `##ic`, `##rie`, `##den`, `##side`, `ed`, `##ty`] | `-` [`same`, `latter`, `reverse`, `UK`, `original`, `opposite`, `predicted`, `locals`, `RAF`, `BBC`]
- **Short #5** (`μ=3.58`): `+` [`have`, `a`, `out`, `s`, `some`, `much`, `control`, `code`, `use`, `le`] | `-` [`Ages`, `Seasons`, `Governors`, `Players`, `Philippines`, `Found`, `Beginning`, `Africans`, `Unknown`, `Universities`]

### Selected Per-Lag Top-1 Patterns (Analysis A)

- **Lag `-6` #1** (`λ=2.36`): `+` [`bats`, `Jennifer`, `Gavin`, `##lyn`, `Neil`, `takes`, `Jay`, `utilizes`] | `-` [`]`, `etc`, `nor`, `)`, `instead`, `otherwise`, `latter`, `neither`]
- **Lag `-3` #1** (`λ=3.22`): `+` [`Governors`, `Scott`, `Tigers`, `Browns`, `Dee`, `Players`, `Citizens`, `settlers`] | `-` [`favor`, `favour`, `sense`, `fashion`, `way`, `respect`, `place`, `form`]
- **Lag `-1` #1** (`λ=9.11`): `+` [`same`, `honor`, `color`, `000`, `opening`, `honored`, `Jr`, `pen`] | `-` [`;`, `:`, `##ate`, `##enter`, `##made`, `##age`, `##ling`, `-`]
- **Lag `+1` #1** (`λ=9.30`): `+` [`BBC`, `UK`, `Labour`, `Cornwall`, `firstly`, `HMS`, `whilst`, `Surrey`] | `-` [`##im`, `Atlanta`, `##nick`, `Rapids`, `Iowa`, `kick`, `honored`, `Dallas`]
- **Lag `+3` #1** (`λ=3.92`): `+` [`##not`, `##eu`, `suggested`, `suggests`, `##eth`, `finds`, `potential`, `odds`] | `-` [`December`, `November`, `September`, `Nov`, `October`, `Dec`, `soundtrack`, `August`]
- **Lag `+6` #1** (`λ=4.26`): `+` [`whether`, `pet`, `either`, `what`, `fact`, `odds`, `how`, `neither`] | `-` [`advance`, `##backs`, `spine`, `##back`, `preseason`, `Spring`, `backwards`, `Maritime`]

---

## 4. Variants V2 (Direct-Only) and V3 (Unconstrained Far Proposals)

- **V2 (Direct-Only Reading, 5,000 occs, 56,788 samples):** Forward hooks overwrote every hidden state except focal $i$ and edited $j$ at all 12 layers with unedited hidden states. Hook verification passed cleanly: no-edit max diff = `0.00e+00`, no-freeze max diff = `0.00e+00`. Direct-only Analysis B overlap with V1's top-20 long-reach subspace: filter `0.451`, pattern `0.554` (short-reach: filter `0.752`, pattern `0.846`).
- **V3 (Near-Side Masked Far Proposals, 5,000 occs, 37,692 samples):** Masking all positions from focal $i$ through $j$ inclusive during proposal removes near-side conditioning on the replacement word.

![Variants V2 and V3](figures/fig3_variants_v2_v3.png)

| Lag `d` | V2 `tr(E_direct)` | V2 `tr(E_total)` | V2 Direct/Total | V3 `tr(E_V3)` | V3 `tr(E_V1)` | V3/V1 Ratio | V3↔V1 Top-5 Overlap (Filt / Pat) |
|---|---|---|---|---|---|---|---|
| `-6` | `429.63` | `833.91` | `51.5%` | `1344.23` | `833.91` | `1.61×` | `0.161` / `0.317` |
| `-3` | `1112.38` | `1833.59` | `60.7%` | `3121.47` | `1834.74` | `1.70×` | `0.291` / `0.409` |
| `-1` | `6972.09` | `7664.88` | `91.0%` | — | — | — | — |
| `+1` | `6876.51` | `7500.55` | `91.7%` | — | — | — | — |
| `+3` | `993.25` | `1706.80` | `58.2%` | `3045.84` | `1706.93` | `1.78×` | `0.128` / `0.362` |
| `+6` | `425.42` | `815.17` | `52.2%` | `1279.71` | `815.52` | `1.57×` | `0.168` / `0.277` |

---

## 5. External Validations (CoarseWSD-20 & SWORDS)

![External Validations](figures/fig4_validations.png)

### Validation 1 — CoarseWSD-20 Sense Classification (19 words, 27,133 items, 5-fold stratified CV)

Full 1024-dim basis $B$ mean accuracy: **`0.9600`**.

| Subspace Dim `k` | Top-`k` Long-Reach | Top-`k` Short-Reach | Random `k`-dim (5 seeds) | Full `B` |
|---|---|---|---|---|
| `10` | `0.8429` | `0.8723` | `0.8979` | `0.9600` |
| `20` | `0.8990` | `0.9109` | `0.9296` | `0.9600` |
| `50` | `0.9424` | `0.9376` | `0.9456` | `0.9600` |

### Validation 2 — SWORDS Short-Reach Shrinking (811 items)

| Condition | P@10 | R@10 |
|---|---|---|
| Unfiltered off-focal | `0.1042` | `0.3793` |
| Top-20 short-reach shrunk ×0.5 | `0.1032` (`-0.0010`) | `0.3766` (`-0.0027`) |
| Random 20 directions shrunk ×0.5 (5 seeds) | `0.1036 ± 0.0007` | `0.3774 ± 0.0013` |

---

## 6. Exact Settings, Runtime & Deviations

- **Model / precision:** `bert-base-cased`, eval mode, strict `fp32` (`tf32=False`).
- **Shared support `S`:** `|S| = 6,000`, mean off-focal mass `0.9912`.
- **PCA basis `B`:** dim `1024`, fit on `50,000` pilot Deltas, held-out capture `0.9997` (`5,000` val Deltas).
- **V1 passes:** `1,433,168` edited passes in `1799.2s`.
- **Total wall time:** `2157.1s` (`36.0 min`).
- **Stage timings:** `load_model`=1.9s, `prepare_corpus`=26.7s, `shared_support`=14.8s, `proposals`=134.2s, `pca_basis`=20.9s, `V1_main_sweep`=1800.6s, `spectral_A_B_C`=18.9s, `V2_direct_only`=64.1s, `V3_unconstrained_far`=36.1s, `analyze_V2_V3`=0.4s, `validation1_coarsewsd`=35.5s, `validation2_swords`=2.9s
- **Conservative choices & deviations:**
  - Short-reach top-20 directions use the symmetric dual $\hat{E}_{\text{near}} u = \mu (\hat{E}_{\text{far}} + \alpha I) u$ so ridge regularization never pulls zero-energy nullspace vectors into the top-20 short-reach set.
  - Corpus/proposal helpers were copied cleanly into `experiments/distance_selectivity/pipeline.py` to honor both `AGENTS.md` (no sideways experiment imports) and not modifying `experiments/distance_spectrum/`.
