# Distance Spectrum of BERT's Output Distribution

## Executive Summary

We measured how `bert-base-cased`'s next-token output distribution at a focal word changes when individual surrounding words at signed word lags $d \in \{-6,\dots,-1,+1,\dots,+6\}$ are replaced with plausible in-context alternatives sampled from BERT itself (120 focal word types across function, content, and proper-noun strata; 48,000 occurrences; 4 edits per position; 513-coordinate Hellinger geometry).
- **G0 (Plumbing — PASS):** Off-focal softmax matched exact fp64 renormalization to `5.55e-16`, runs were bitwise deterministic (`0.0e+00`), all 20 word/wordpiece lag alignments verified, and precision was set to `fp32`.
- **G1 (Output validity on SWORDS — USE_OFF_FOCAL):** Off-focal P@10 = `0.1042` vs masked-column P@10 = `0.0614` (ratio `169.68%`) and unigram P@10 = `0.0001`; proceeding with **`off_focal`**.
- **G2 (Signal & echo — PASS):** Pooled interventional trace decays sharply from lag ±1 (`-1`: `0.2052`, `+1`: `0.2052`) to lag ±6 (`-6`: `0.0215`, `+6`: `0.0228`), all 95% jackknife CIs strictly > 0; max mean echo fraction is `3.10%` (flagged lags > 5%: `none`).
- **G3 (Information vs responsibility — PASS):** Normalized far-lag (|d|≥4) energy is `0.213` observationally (unbiased ANOVA) vs `0.131` interventionally — observational profiles are flatter as predicted.
- **G4 (Fourier prerequisites — FOURIER_JUSTIFIED):** Double-edit interaction share is `0.166` (sqrt-prob) and `0.076` (centered logits); position/length tercile mean spreads are `10.6%` and `10.1%`.
- **G5 (Spectral structure — PASS):** Mean normalized commutator is `0.169` (shuffled-lag null: `0.104 ± 0.000`), shared-basis off-diagonal energy is `0.163` (null: `0.053`), top-5 fold-half stability is `0.739` (direct |cos|; `0.805` matched), and `68/2400` (`2.8%`) total-energy directions show significant |d|≥2 peaks (null: `439.4 ± 26.7`).

---

## G0 — Plumbing Verification

**What was done:** Before running the main sweep, we checked four numerical and indexing invariants on 100 focal occurrences from the prepared corpus: (1) computing the off-focal distribution by masking the focal logit to `-inf` before softmax versus explicitly zeroing its probability and renormalizing in float64 (and float32), (2) comparing strict float32 (`tf32=False`) against `fp32+tf32`, `bf16`, and `fp16` via Hellinger distance (adopting reduced precision only if max Hellinger `< 1e-4`), (3) checking bitwise determinism across repeated passes, and (4) verifying exact word-to-wordpiece alignment and signed lag indexing on 20 diverse sentences.

**Result: PASS** — Selected precision: **`fp32`** (`tf32=False`), benchmark throughput `875` seq/s.

| Check | Value |
|---|---|
| Off-focal softmax vs fp64 explicit renorm (max abs diff, fp64) | `5.551e-16` |
| Off-focal softmax (fp32) vs fp64 explicit renorm (max abs diff) | `1.598e-07` |
| Naive fp32 zero-and-divide vs fp64 renorm (max abs diff) | `1.867e-07` |
| Determinism max abs diff (2 identical passes) | `0.000e+00` |
| 20-example word/wordpiece lag alignment valid | `True` |

Precision comparison vs strict fp32 (`tf32=False`) on 100 cases:

| Mode | Mean Hellinger | Max Hellinger | Passes `< 1e-4`? |
|---|---|---|---|
| `bf16` | `7.407e-03` | `1.755e-02` | `False` |
| `fp16` | `9.388e-04` | `2.154e-03` | `False` |
| `fp32_tf32` | `5.399e-04` | `1.330e-03` | `False` |

<details>
<summary>20 Verified Word/WordPiece Alignment & Lag Examples</summary>

1. **[function]** focal=`the` (word #18/32, wp #19/36, piece=`the`)
   - Lags sample: -6:Time(Time), -3:August(August), -1:,(,), +1:British(British), +3:'('), +6:and(and)
   - Sentence: `When Britain declared war on Germany at 23 : 00 Greenwich Mean Time on 4 August 1914 , the British Empire ' s dominions and colonies automatically became involved as well .`
2. **[function]** focal=`the` (word #7/34, wp #8/38, piece=`the`)
   - Lags sample: -6:company(company), -3:a(a), -1:of(of), +1:same(same), +3:to(to), +6:account(account)
   - Sentence: `The company then authorized a payment of the same amount to Clarke on account of expenses incurred by him on behalf of the company ; he used this payment to clear his overdraft .`
3. **[function]** focal=`the` (word #9/26, wp #12/30, piece=`the`)
   - Lags sample: -6:and(and), -3:remained(remained), -1:when(when), +1:Ministry(Ministry), +3:Supply(Supply), +6:flying(flying)
   - Sentence: `Both the second and third prototypes remained unflown when the Ministry of Supply ordered that flying be ceased and work on the aircraft be stopped .`
4. **[function]** focal=`the` (word #19/51, wp #24/63, piece=`the`)
   - Lags sample: -6:,(,), -3:that(that), -1:believed(believed), +1:essence(essence), +3:comedy(comedy), +6:depicted(depicted)
   - Sentence: `In the DVD audio commentary for " The Last Temptation of Krust " , Leno said that he believed the essence of comedy clubs was depicted very well in the episode and referred to Krus...`
5. **[function]** focal=`the` (word #13/21, wp #14/23, piece=`the`)
   - Lags sample: -6:designated(designated), -3:Historic(Historic), -1:by(by), +1:United(United), +3:Department(Department), +6:Interior(Interior)
   - Sentence: `Over a century later , it was designated a National Historic Landmark by the United States Department of the Interior .`
6. **[function]** focal=`the` (word #13/40, wp #14/42, piece=`the`)
   - Lags sample: -6:in(in), -3:quarter(quarter), -1:and(and), +1:score(score), +3:20(20), +6:in(in)
   - Sentence: `The Australian defence shut down their opportunities in the second quarter , and the score was 20 – 30 in Australia ' s favour at half time , and 29 – 40 by the end of the third qu...`
7. **[function]** focal=`the` (word #8/43, wp #9/47, piece=`the`)
   - Lags sample: -6:,(,), -3:on(on), -1:and(and), +1:General(General), +3:'('), +6:planning(planning)
   - Sentence: `His recommendations , largely based on his and the General Staff ' s military planning , not to build the line along the coast , or build it all the way to the Swedish - Finnish bo...`
8. **[content]** focal=`one` (word #12/39, wp #13/44, piece=`one`)
   - Lags sample: -6:digitally(digitally), -3:12(12), -1:page(page), +1:-(-), +3:comic(comic), +6:original(original)
   - Sentence: `Also in early October , Marvel digitally released a 12 - page one - shot comic by the original Alias creative team — Bendis , Gaydos , and Mack — set in the universe of the televis...`
9. **[content]** focal=`one` (word #8/37, wp #11/47, piece=`one`)
   - Lags sample: -6:is(is), -3:Shinji(<multi-wp>), -1:,(,), +1:of(of), +3:'('), +6:composers(composers)
   - Sentence: `The theme is composed by Shinji Orito , one of Key ' s signature composers , and is the longest of Kanon ' s five leitmotifs on the Kanon Original Soundtrack at 3 : 04 minutes .`
10. **[content]** focal=`one` (word #14/30, wp #15/34, piece=`one`)
   - Lags sample: -6:from(from), -3:19(19), -1:was(was), +1:shilling(<multi-wp>), +3:and(and), +6:5(5)
   - Sentence: `Entry for the match , which took place from 17 to 19 August was one shilling , and attracted over 5 , 000 people , raising around £ 400 .`
11. **[content]** focal=`one` (word #21/56, wp #23/59, piece=`one`)
   - Lags sample: -6:this(this), -3:fighting(fighting), -1:group(group), +1:-(-), +3:-(-), +6:ourselves(ourselves)
   - Sentence: `Christman told Morning Edition : " It feels like we ' ve been out in this desert , fighting this group one - on - one by ourselves , and all of a sudden this huge army came up with...`
12. **[content]** focal=`one` (word #18/35, wp #19/40, piece=`one`)
   - Lags sample: -6:purchased(purchased), -3:cemetery(cemetery), -1:a(a), +1:-(-), +3:-(-), +6:buried(buried)
   - Sentence: `In 1882 , a parcel of land southeast of the church was purchased for a cemetery ; a one - year - old child buried in September of that year became its first occupant .`
13. **[content]** focal=`one` (word #18/30, wp #20/33, piece=`one`)
   - Lags sample: -6:United(United), -3:25(25), -1:,(,), +1:year(year), +3:the(the), +6:had(had)
   - Sentence: `After sailing to Manila , Yancey received orders to proceed to the United States on 25 November , one year to the day she had sailed from San Francisco .`
14. **[content]** focal=`one` (word #23/37, wp #28/46, piece=`one`)
   - Lags sample: -6:,(,), -3:Army(Army), -1:and(and), +1:interpreter(interpreter), +3:boarded(boarded), +6:vessel(vessel)
   - Sentence: `After an 11 - day delay , 1 , 027 officers and men of the 471st Regiment , 62nd Chinese Army — and one interpreter — boarded the American vessel for passage to Takao , Formosa .`
15. **[proper]** focal=`United` (word #15/34, wp #21/41, piece=`United`)
   - Lags sample: -6:news(news), -3:particularly(particularly), -1:the(the), +1:States(States), +3:where(where), +6:number(number)
   - Sentence: `Interest in Salvia divinorum has been escalating in the news media , particularly in the United States , where an increasing number of newspaper reports have been published and tel...`
16. **[proper]** focal=`United` (word #23/39, wp #27/44, piece=`United`)
   - Lags sample: -6:19th(19th), -3:buildings(buildings), -1:the(the), +1:States(States), +3:with(with), +6:structures(structures)
   - Sentence: `Galveston is home to six historic districts containing one of the largest and historically significant collections of 19th - century buildings in the United States , with over 60 s...`
17. **[proper]** focal=`United` (word #35/42, wp #36/44, piece=`United`)
   - Lags sample: -6:they(they), -3:by(by), -1:Ham(Ham), +1:5(5), +3:1(1), +6:.(.)
   - Sentence: `Cardiff were appearing in their first League Cup final ; they had previously reached the semi - final of the competition in the 1965 – 66 season , when they were beaten by West Ham...`
18. **[proper]** focal=`United` (word #17/33, wp #18/39, piece=`United`)
   - Lags sample: -6:24(24), -3:)()), -1:a(a), +1:States(States), +3:Police(Police), +6:to(to)
   - Sentence: `Detective John Michael Gibson ( March 29 , 1956 – July 24 , 1998 ) was a United States Capitol Police officer assigned to the dignitary protection detail of Congressman Tom DeLay .`
19. **[proper]** focal=`United` (word #10/23, wp #11/25, piece=`United`)
   - Lags sample: -6:in(in), -3:Mountains(Mountains), -1:the(the), +1:States(States), +3:been(been), +6:"(")
   - Sentence: `Its frequency of appearance in the Appalachian Mountains of the United States has been described as " occasional to locally common " .`
20. **[proper]** focal=`United` (word #19/27, wp #22/32, piece=`United`)
   - Lags sample: -6:by(by), -3:party(party), -1:the(the), +1:States(States), +3:Service(Service), +6:)())
   - Sentence: `The first topographic mapping of Mount Jackson was carried out in November 1940 by a sledge party of the United States Antarctic Service ( USAS ) .`
</details>

---

## G1 — Is the Off-Focal Distribution Meaningful? (SWORDS)

**What was done:** On 811 SWORDS dev+test lexical-substitution items (single-wordpiece targets having ≥ 1 single-wordpiece gold substitute with annotator score > 0.5), we evaluated top-10 predictions from (a) the unmasked off-focal distribution (focal token logit dropped), (b) the classic masked column (target replaced with `[MASK]`), and (c) a corpus unigram frequency baseline. If off-focal P@10 fell below the unigram baseline or below 50% of the masked column's P@10, the pipeline was required to switch $Z$ to the masked column for all downstream gates.

**Result: USE_OFF_FOCAL** — Off-focal strict P@10 (`0.1042`) is `169.7%` of masked-column P@10 (`0.0614`) and `845.0×` the unigram baseline (`0.0001`). Downstream gates G2–G5 therefore use **`off_focal`**.

| Method | Strict P@10 (`>0.5`) | Strict R@10 (`>0.5`) | Lenient P@10 (`>0`) | Lenient R@10 (`>0`) |
|---|---|---|---|---|
| Off-focal (whole-word filtered) | `0.1042` | `0.3793` | `0.1829` | `0.1781` |
| Off-focal (raw vocab) | `0.1035` | `0.3769` | `0.1808` | `0.1758` |
| Masked column (whole-word filtered) | `0.0614` | `0.2177` | `0.1123` | `0.1059` |
| Masked column (raw vocab) | `0.0610` | `0.2172` | `0.1117` | `0.1056` |
| Corpus unigram baseline | `0.0001` | `0.0004` | `0.0004` | `0.0004` |

---

## G2 — Reading Profiles, Echo Check, and Off-Manifold Control

**What was done:** Across 18,363 sentences (48,000 focal occurrences across 120 types), each single-wordpiece neighbor within lags `±6` was replaced $K=4$ times with in-context alternatives sampled from BERT's top-50 masked predictions (filtered to whole-word single-wordpiece non-punctuation tokens excluding the original word). Each edited pass updated all affected focal occurrences in the sentence (`1,433,168` forward passes; `2,172,948` 513-dim responses; mean mass captured by the top-512 support $S_a$: `0.9884`). We also ran the **off-manifold control** on `2,000` stratified occurrences replacing neighbors with corpus unigram samples.

**Result: PASS** — All lag 95% jackknife CIs are strictly positive (`True`), and the reading profile decays sharply with distance (`tr E(-1)/tr E(-6) = 9.53×`, `tr E(+1)/tr E(+6) = 9.02×`). Echo fraction > 5% flags: **`NONE`**.

Figure: `figures/g2_reading_profiles.png`

![G2 Reading Profiles and Echo](figures/g2_reading_profiles.png)

### Reading Profiles — Pooled Trace `E(d)` (and 95% Jackknife CI / Off-Manifold Control)

| Group | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| Pooled trace | 0.0215 | 0.0257 | 0.0332 | 0.0472 | 0.0802 | 0.2052 | 0.2052 | 0.0781 | 0.0474 | 0.0325 | 0.0261 | 0.0228 |
| Pooled 95% CI lo | 0.0210 | 0.0248 | 0.0322 | 0.0460 | 0.0787 | 0.2028 | 0.2032 | 0.0767 | 0.0464 | 0.0315 | 0.0252 | 0.0219 |
| Pooled 95% CI hi | 0.0221 | 0.0266 | 0.0342 | 0.0484 | 0.0818 | 0.2077 | 0.2072 | 0.0794 | 0.0484 | 0.0334 | 0.0269 | 0.0236 |
| Function words | 0.0288 | 0.0339 | 0.0424 | 0.0556 | 0.0822 | 0.2188 | 0.2092 | 0.1040 | 0.0658 | 0.0446 | 0.0350 | 0.0293 |
| Content words | 0.0218 | 0.0266 | 0.0359 | 0.0515 | 0.0978 | 0.2323 | 0.2188 | 0.0802 | 0.0491 | 0.0355 | 0.0285 | 0.0249 |
| Proper nouns | 0.0141 | 0.0167 | 0.0213 | 0.0345 | 0.0608 | 0.1646 | 0.1877 | 0.0499 | 0.0273 | 0.0174 | 0.0147 | 0.0141 |
| **Off-manifold control (unigram)** | 0.0346 | 0.0432 | 0.0576 | 0.0817 | 0.1543 | 0.5100 | 0.4959 | 0.1559 | 0.0813 | 0.0540 | 0.0407 | 0.0319 |

### Neighbor-Copying Echo Fraction (`%` of `||Delta||^2` on original `w` and replacement `w'`)

| Metric | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| Mean sample echo frac (%) | 1.48 | 1.46 | 1.60 | 1.74 | 1.44 | 2.78 | 3.10 | 1.78 | 1.98 | 1.77 | 1.70 | 1.77 |
| Energy-weighted echo ratio (%) | 8.36 | 7.51 | 7.78 | 6.97 | 5.48 | 6.55 | 7.76 | 7.85 | 8.96 | 9.47 | 9.29 | 11.43 |

---

## G3 — Information vs Responsibility (Unbiased ANOVA vs Interventions)

**What was done:** On the exact same unedited occurrences, we grouped original $\sqrt{Z}$ vectors by the identity of the word sitting at lag $d$ and estimated the between-group covariance trace `obs(d)` using the unbiased ANOVA estimator ($\text{SSB}/N - \frac{G-1}{N}\frac{\text{SSW}}{N-G}$). We then compared normalized curves `obs(d)/obs(±1)` against the causal interventional curves `tr E(d)/tr E(±1)` (normalizing left lags by `-1` and right lags by `+1`). Because natural text has long-range lexical/topical correlations, observational profiles are predicted to be flatter than causal interventional profiles.

**Result: PASS** — Prediction confirmed: at far lags (`|d| ≥ 4`), pooled normalized observational trace is `0.213` vs interventional `0.131`.

Figure: `figures/g3_obs_vs_interv.png`

![G3 Observational vs Interventional](figures/g3_obs_vs_interv.png)

| Stratum & Profile | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 | Far-lag mean (`|d|≥4`) |
|---|--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|---|
| Pooled — Observational `obs(d)/obs(±1)` | 0.169 | 0.222 | 0.269 | 0.452 | 0.690 | 1.000 | 1.000 | 0.670 | 0.392 | 0.277 | 0.192 | 0.151 | `0.213` |
| Pooled — Interventional `tr E(d)/tr E(±1)` | 0.105 | 0.125 | 0.162 | 0.230 | 0.391 | 1.000 | 1.000 | 0.380 | 0.231 | 0.158 | 0.127 | 0.111 | `0.131` |
| Function — Observational `obs(d)/obs(±1)` | 0.104 | 0.153 | 0.155 | 0.335 | 0.459 | 1.000 | 1.000 | 0.718 | 0.287 | 0.197 | 0.122 | 0.124 | `0.142` |
| Function — Interventional `tr E(d)/tr E(±1)` | 0.131 | 0.155 | 0.194 | 0.254 | 0.376 | 1.000 | 1.000 | 0.497 | 0.314 | 0.213 | 0.167 | 0.140 | `0.167` |
| Content — Observational `obs(d)/obs(±1)` | 0.168 | 0.235 | 0.264 | 0.448 | 0.761 | 1.000 | 1.000 | 0.732 | 0.510 | 0.349 | 0.281 | 0.201 | `0.250` |
| Content — Interventional `tr E(d)/tr E(±1)` | 0.094 | 0.115 | 0.154 | 0.222 | 0.421 | 1.000 | 1.000 | 0.367 | 0.224 | 0.162 | 0.130 | 0.114 | `0.128` |
| Proper — Observational `obs(d)/obs(±1)` | 0.238 | 0.276 | 0.394 | 0.579 | 0.829 | 1.000 | 1.000 | 0.574 | 0.353 | 0.265 | 0.156 | 0.123 | `0.242` |
| Proper — Interventional `tr E(d)/tr E(±1)` | 0.085 | 0.101 | 0.129 | 0.210 | 0.369 | 1.000 | 1.000 | 0.266 | 0.146 | 0.093 | 0.078 | 0.075 | `0.094` |

---

## G4 — Are Fourier-Type Claims Allowed? (Superposition & Time Invariance)

**What was done:** Frequency-domain (Fourier) analysis of a spatial response operator requires approximate linearity (superposition) and shift/time invariance. On `5,000` stratified occurrences, we performed simultaneous double edits at four lag pairs `(-1,+1), (+1,+2), (-2,+3), (+1,+4)` and measured the nonlinear interaction share $\|\Delta_{12} - \Delta_1 - \Delta_2\|^2 / (\|\Delta_1\|^2 + \|\Delta_2\|^2)$ in both 513-dim $\sqrt{Z}$ coordinates and 512-dim centered-logit coordinates on $S_a$. For time invariance, we compared pooled traces across absolute focal-position terciles and sentence-length terciles. No Fourier transform was computed.

**Result: FOURIER_JUSTIFIED** — Criteria check: sqrt-prob interaction `< 0.20` (`True`: `0.166`), centered-logit interaction `< 0.20` (`True`: `0.076`), position variation `< 20%` (`True`: mean `10.6%`, max `23.0%`), length variation `< 20%` (`True`: mean `10.1%`, max `18.0%`).

Figure: `figures/g4_superposition_invariance.png`

![G4 Superposition and Time Invariance](figures/g4_superposition_invariance.png)

| Lag Pair | N | sqrt(Z) Mean (95% CI) | sqrt(Z) Median | sqrt(Z) Ratio-of-Means | Logit Mean (95% CI) | Logit Median | Logit Ratio-of-Means |
|---|---|---|---|---|---|---|---|
| `(-1,+1)` | 5,000 | `0.238` `[0.199, 0.278]` | `0.115` | `0.236` | `0.094` `[0.091, 0.096]` | `0.065` | `0.125` |
| `(+1,+2)` | 5,000 | `0.272` `[0.206, 0.339]` | `0.110` | `0.216` | `0.137` `[0.132, 0.142]` | `0.080` | `0.149` |
| `(-2,+3)` | 5,000 | `0.068` `[0.063, 0.072]` | `0.032` | `0.084` | `0.033` `[0.032, 0.034]` | `0.020` | `0.045` |
| `(+1,+4)` | 5,000 | `0.085` `[0.076, 0.094]` | `0.036` | `0.084` | `0.041` `[0.039, 0.042]` | `0.023` | `0.045` |

Time-invariance relative spread `(max_tercile - min_tercile) / mean_tercile` across lags:

| Binning | Tercile edges | Mean spread | Max spread | Per-lag spread (-6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6) |
|---|---|---|---|---|
| Absolute focal position | `[12.0, 20.0]` | `10.6%` | `23.0%` | 23.0 | 10.0 | 9.2 | 2.1 | 10.0 | 5.1 | 8.8 | 17.0 | 14.9 | 6.4 | 8.8 | 11.8% |
| Relative focal position (`i/W`) | `[0.38, 0.58]` | `10.8%` | `26.8%` | 9.9 | 1.2 | 9.9 | 4.4 | 8.3 | 5.3 | 7.7 | 11.8 | 13.6 | 9.1 | 21.4 | 26.8% |
| Sentence length (`W`) | `[31.0, 42.0]` | `10.1%` | `18.0%` | 16.5 | 18.0 | 12.9 | 3.3 | 7.6 | 3.6 | 5.8 | 14.4 | 5.9 | 5.8 | 13.3 | 14.0% |

---

## G5 — Structure of the Spectrum (Commutators, Shared Basis, Profiles, Markov Null, Champions, Controls)

**What was done:** For each focal type $a$, we formed exact float64 lag covariance operators $E_a(d)$ (513×513) across all 20 folds and computed: (1) normalized commutators $c_a(d,d')$ measuring whether different lags act along the same eigenbasis, (2) the shared-basis off-diagonal energy fraction of $E_a(d)$ in the eigenbasis of $S_a = \sum_d E_a(d)/\text{tr}(E_a(d))$, (3) profiles $\lambda_d(u) = u^T E_a(d) u$ for the top 20 directions $u$ (reported for both the total-energy basis $T_a = \sum_d E_a(d)$ and the equal-lag-weighted basis $S_a$) with 20-fold jackknife CIs for non-monotone peaks at $|d| \ge 2$, (4) per-side geometric Markov null fits $\lambda_d \approx c \rho^{|d|-1}$, (5) Champion property $P$ (whether each lag has a direction uniquely maximal at that lag), (6) fold-half eigenvector stability (top 5 directions), and (7) a **5-replicate shuffled-lag null control** permuting lag labels within each type.

**Result: PASS**

Figures: `figures/g5_commutators.png`, `figures/g5_example_profiles.png`

![G5 Commutator Heatmaps](figures/g5_commutators.png)

![G5 Example Profiles](figures/g5_example_profiles.png)

### Commutators, Shared-Basis Off-Diagonal Energy & Shuffled-Lag Null

| Stratum / Control | Mean Commutator `c(d,d')` | Max Commutator | Shared-Basis Off-Diag Energy |
|---|---|---|---|
| Pooled (All Types) | `0.1693` | `0.1822` | `0.1627` |
| Function Words | `0.1513` | `0.1748` | `0.1609` |
| Content Words | `0.1672` | `0.1849` | `0.1636` |
| Proper Nouns | `0.1894` | `0.2099` | `0.1634` |
| **Shuffled-lag null (5 reps)** | `0.1037 ± 0.0001` | — | `0.0525 ± 0.0002` |

### Top-20 Direction Profiles, Markov Null & Fold-Half Stability

| Basis | Total Dirs | Peaked (95% CI > 0) | Shuffled Null Peaked | Monotone Decaying | CV Peaked (Half0→Half1) | Markov Residual Peaked | Mean Markov $R^2$ (L / R) | Mean Markov $\rho$ (L / R) | Fold Stability Top-5 (Direct / Matched / Subspace) |
|---|---|---|---|---|---|---|---|---|---|
| Total energy $T = \sum_d E(d)$ | 2400 | `68` (`2.8%`) | `439.4 ± 26.7` | `251` (`10.5%`) | `2163` | `2073` | `0.906` / `0.904` | `0.505` / `0.488` | `0.739` / `0.805` / `0.902` |
| Shared basis $S = \sum_d E(d)/\text{tr}$ | 2400 | `52` (`2.2%`) | `434.0 ± 24.5` | `247` (`10.3%`) | `2179` | `2008` | `0.901` / `0.897` | `0.514` / `0.501` | `0.703` / `0.793` / `0.891` |

### Champion Property P (Number of Types with a Direction Uniquely Maximal at Lag `d`, 95% CI / Point Estimate)

| Basis & Stratum | -6 | -5 | -4 | -3 | -2 | -1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| Total-energy T — all | 0/2 | 0/1 | 0/2 | 0/1 | 0/15 | 82/111 | 83/107 | 0/31 | 0/5 | 0/1 | 0/1 | 0/2 |
| Total-energy T — function | 0/0 | 0/0 | 0/1 | 0/1 | 0/2 | 29/39 | 27/38 | 0/9 | 0/2 | 0/0 | 0/1 | 0/0 |
| Total-energy T — content | 0/0 | 0/0 | 0/0 | 0/0 | 0/6 | 30/37 | 23/31 | 0/9 | 0/1 | 0/1 | 0/0 | 0/0 |
| Total-energy T — proper | 0/2 | 0/1 | 0/1 | 0/0 | 0/7 | 23/35 | 33/38 | 0/13 | 0/2 | 0/0 | 0/0 | 0/2 |
| Shared S — all | 0/1 | 0/2 | 0/1 | 0/2 | 1/18 | 84/111 | 82/109 | 1/28 | 0/3 | 0/3 | 0/1 | 0/1 |
| Shared S — function | 0/0 | 0/0 | 0/1 | 0/1 | 0/2 | 30/39 | 28/38 | 1/9 | 0/1 | 0/2 | 0/0 | 0/1 |
| Shared S — content | 0/0 | 0/0 | 0/0 | 0/0 | 1/9 | 29/38 | 22/33 | 0/8 | 0/0 | 0/1 | 0/0 | 0/0 |
| Shared S — proper | 0/1 | 0/2 | 0/0 | 0/1 | 0/7 | 25/34 | 32/38 | 0/11 | 0/2 | 0/0 | 0/1 | 0/0 |

### Interpretability: Top 5 Most Peaked Directions (Vocabulary Contrasts)

1. **`London`** (proper, dir `u10`, fold |cos|=`0.54`, peak lag=`5`, rel jump=`4.44`)
   - `+` tokens: `British` (+0.21), `<REST>` (+0.20), `UK` (+0.13), `English` (+0.06), `Paris` (+0.05), `him` (+0.04), `Middlesex` (+0.04), `her` (+0.04)
   - `-` tokens: `"` (-0.57), `book` (-0.39), `Tower` (-0.26), `Royal` (-0.20), `'` (-0.19), `England` (-0.14), `the` (-0.13), `Sydney` (-0.11)
2. **`her`** (function, dir `u2`, fold |cos|=`0.88`, peak lag=`3`, rel jump=`4.07`)
   - `+` tokens: `"` (+0.52), `him` (+0.17), `herself` (+0.05), `them` (+0.04), `'` (+0.03), `me` (+0.02), `whose` (+0.01), `Clinton` (+0.01)
   - `-` tokens: `his` (-0.49), `she` (-0.46), `the` (-0.32), `their` (-0.26), `hers` (-0.21), `Her` (-0.12), `its` (-0.08), `my` (-0.05)
3. **`like`** (content, dir `u1`, fold |cos|=`0.94`, peak lag=`5`, rel jump=`1.95`)
   - `+` tokens: `"` (+0.66), `as` (+0.26), `love` (+0.01), `want` (+0.00), `[` (+0.00), `'` (+0.00), `)` (+0.00), `because` (+0.00)
   - `-` tokens: `Like` (-0.58), `unlike` (-0.26), `of` (-0.14), `about` (-0.08), `<REST>` (-0.07), `##like` (-0.07), `into` (-0.07), `with` (-0.06)
4. **`million`** (content, dir `u6`, fold |cos|=`0.91`, peak lag=`-2`, rel jump=`1.58`)
   - `+` tokens: `##M` (+0.22), `millions` (+0.22), `m` (+0.13), `##m` (+0.10), `thousand` (+0.09), `billion` (+0.08), `)` (+0.07), `(` (+0.06)
   - `-` tokens: `Million` (-0.86), `%` (-0.27), `percent` (-0.14), `share` (-0.03), `households` (-0.03), `##6` (-0.02), `min` (-0.01), `##9` (-0.01)
5. **`who`** (function, dir `u6`, fold |cos|=`0.70`, peak lag=`-4`, rel jump=`1.48`)
   - `+` tokens: `they` (+0.83), `Who` (+0.19), `,` (+0.15), `<REST>` (+0.14), `which` (+0.13), `as` (+0.11), `where` (+0.10), `both` (+0.10)
   - `-` tokens: `"` (-0.23), `(` (-0.03), `she` (-0.02), `he` (-0.02), `and` (-0.02), `[` (-0.00), `)` (-0.00), `City` (-0.00)

### Interpretability: Top 5 Most Persistent Directions (Vocabulary Contrasts)

1. **`at`** (function, dir `u15`, fold |cos|=`0.57`, far/near=`1.87`, Markov $\bar\rho$=`0.78`)
   - `+` tokens: `,` (+0.26), `measuring` (+0.11), `the` (+0.03), `by` (+0.03), `averaging` (+0.02), `near` (+0.02), `.` (+0.02), `reaching` (+0.01)
   - `-` tokens: `(` (-0.79), `and` (-0.42), `around` (-0.16), `<REST>` (-0.13), `a` (-0.12), `as` (-0.08), `under` (-0.07), `when` (-0.06)
2. **`of`** (function, dir `u15`, fold |cos|=`0.67`, far/near=`1.45`, Markov $\bar\rho$=`0.88`)
   - `+` tokens: `as` (+0.23), `among` (+0.08), `during` (+0.08), `##ing` (+0.08), `a` (+0.06), `,` (+0.05), `##d` (+0.05), `was` (+0.05)
   - `-` tokens: `(` (-0.88), `by` (-0.21), `at` (-0.13), `'` (-0.11), `<REST>` (-0.11), `-` (-0.08), `)` (-0.06), `de` (-0.06)
3. **`that`** (function, dir `u0`, fold |cos|=`0.93`, far/near=`0.88`, Markov $\bar\rho$=`0.89`)
   - `+` tokens: `said` (+0.42), `,` (+0.18), `how` (+0.14), `and` (+0.13), `as` (+0.12), `the` (+0.12), `of` (+0.11), `thought` (+0.09)
   - `-` tokens: `"` (-0.81), `'` (-0.04), `(` (-0.01), `)` (-0.00), `...` (-0.00), `estimates` (-0.00), `agree` (-0.00), `lacked` (-0.00)
4. **`album`** (content, dir `u1`, fold |cos|=`0.89`, far/near=`0.85`, Markov $\bar\rho$=`0.79`)
   - `+` tokens: `albums` (+0.63), `record` (+0.50), `Album` (+0.07), `LP` (+0.05), `recording` (+0.02), `collection` (+0.02), `music` (+0.02), `disc` (+0.02)
   - `-` tokens: `"` (-0.56), `,` (-0.11), `effort` (-0.08), `<REST>` (-0.04), `'` (-0.04), `EP` (-0.03), `(` (-0.03), `-` (-0.02)
5. **`their`** (function, dir `u7`, fold |cos|=`0.89`, far/near=`0.77`, Markov $\bar\rho$=`0.62`)
   - `+` tokens: `her` (+0.95), `they` (+0.12), `Their` (+0.08), `the` (+0.06), `its` (+0.05), `French` (+0.01), `these` (+0.01), `my` (+0.01)
   - `-` tokens: `his` (-0.17), `both` (-0.11), `"` (-0.11), `them` (-0.04), `and` (-0.03), `for` (-0.03), `of` (-0.03), `a` (-0.02)

---

## Exact Settings, Runtime, Deviations & Anomalies

| Setting | Value |
|---|---|
| Model | `bert-base-cased` (eval mode, no dropout) |
| Precision used | `fp32` (`tf32=False`) |
| Output distribution $Z$ used (after G1) | `off_focal` |
| Corpus | `wikitext-103-raw-v1 (train)` |
| Sentences (raw → filtered/deduped → selected) | `250,000` → `210,544` → `18,363` |
| Focal types (total & per stratum) | `120` (`{'function': 40, 'content': 40, 'proper': 40}`) |
| Tracked focal occurrences | `48,000` (per-type range `400`–`400`) |
| Samples per edit $K$ | `4` (multinomial with replacement from filtered top-50) |
| Support size $|S_a|$ | `512` + 1 `<REST>` coord (mean captured mass `0.9884`) |
| Jackknife folds | `20` (sentence-level folds) |
| Neighbor multi-wordpiece skip rate | `5.64%` (`32,511` / `576,000`) |
| Neighbor empty-top-50 skip count | `167` / `358,459` unique edit positions |
| Total wall time | `1933.3s` (`32.2 min`) |

Stage timings (seconds): `load_model`=1.8s, `prepare_corpus`=37.4s, `G0_plumbing`=1.6s, `G1_swords`=7.1s, `originals_and_supports`=48.8s, `proposals`=129.8s, `G2_main_sweep`=546.2s, `G2_off_manifold_control`=222.0s, `G3_anova`=71.9s, `G4_superposition_invariance`=42.6s, `G5_spectrum_and_controls`=823.8s

### Recorded Deviations & Notes

- **Project directory convention:** Code, config, report, figures, and summary JSONs live in `experiments/distance_spectrum/` and heavy intermediate artifacts/logs live in `results/distance_spectrum/` per the repository's `AGENTS.md` layout (rather than a stray top-level `./distance_spectrum_<YYYYMMDD_HHMM>/` folder).
- **Sentence-level folds:** The 20 jackknife folds partition sentences (rather than independent occurrences within the same sentence), which is strictly more conservative because co-occurring focal words in a sentence remain in the same fold.
- **513-dim Delta buffering:** Rather than storing 30k-dim vectors (never stored) or allocating a 30 GB `[120, 12, 20, 513, 513]` RAM array, 513-dim fp32 Deltas are buffered per type in `results/distance_spectrum/deltas/` (total ~3–4 GB, cleaned up after G5) so G5 computes exact float64 20-fold covariances and 5-replicate shuffled-lag controls on GPU.

### Focal Types Summary

Saved in `focal_types.json` (120 types across function / content / proper strata). Raw metrics saved in `results.json`.
