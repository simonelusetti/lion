# Distance Spectrum of BERT's Output Distribution

Measures which directions of `bert-base-cased`'s output distribution at a focal word respond to contextual word interventions at signed word lags $d \in \{-6,\dots,-1,+1,\dots,+6\}$.

## Structure & Mapping to Project Conventions

Per `AGENTS.md`:
- Code, config, launcher, figures, summary JSONs (`results.json`, `focal_types.json`), resolved config (`resolved_config.yaml`), and `report.md` live in `experiments/distance_spectrum/`.
- Heavy intermediate artifacts (corpus cache, per-type 513-dim fp32 $\Delta$ buffers, `run.log`) live in `results/distance_spectrum/` (gitignored).
- Imports strictly downward from `library/` (`library.io`, `library.runtime`, `library.encoder`, `library.augmentation`, `library.data`, `library.datasets`).

## Pipeline Stages & Gates

- **G0 (Plumbing):** Verify off-focal softmax vs explicit fp64 renormalization (100 cases), fp32 vs reduced precision (Hellinger `< 1e-4`, else stay fp32), 20 printed word/wordpiece alignment & lag examples, and determinism.
- **G1 (SWORDS validity):** Compare off-focal vs masked column vs unigram baseline (P@10, R@10) on single-wordpiece SWORDS gold substitutes (`score > 0.5`). Switch $Z$ to masked column if off-focal P@10 < unigram or < 50% of masked column.
- **G2 (Signal + Echo + Off-manifold control):** Pooled & per-stratum (function / content / proper) reading profiles $\text{tr}(E(d))$ with 20-fold jackknife 95% CIs, echo fraction check (flag > 5%), and off-manifold unigram-replacement control (~2k occurrences).
- **G3 (Information vs responsibility):** Unbiased ANOVA between-group covariance trace $\text{obs}(d) = \text{SSB}/N - \frac{G-1}{N}\frac{\text{SSW}}{N-G}$ on the exact same unedited occurrences vs normalized interventional profiles $\text{tr}(E(d))/\text{tr}(E(\pm 1))$.
- **G4 (Superposition & time invariance):** Double-edit interaction share on ~5k occurrences across lag pairs $(-1,+1), (+1,+2), (-2,+3), (+1,+4)$ in both sqrt-probability and centered-logit coordinates, plus position-tercile and length-tercile invariance. Decide whether Fourier analysis is justified (`interaction < 0.2` and variation `< 20%`).
- **G5 (Spectral structure + Shuffled-lag & Fold-stability controls):** Normalized commutators $c(d,d')$, shared-basis off-diagonal energy ($S = \sum_d E(d)/\text{tr}(E(d))$), top-20 direction profiles & jackknife peak classification, Markov null fits, Champion property $P$, fold-half stability, top-5 peaked & persistent token contrasts, and 5-replicate shuffled-lag null.
