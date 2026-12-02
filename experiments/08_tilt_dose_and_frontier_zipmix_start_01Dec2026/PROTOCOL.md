# Experiment 08 — Within-Stratum Rank-Tilt Dose-Response and Target-vs-Broad Tradeoff Frontier

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PROTOCOL.md>

**As of:** 12-01-2026

**TLDR:** Prospective `12`-variant × `8`-fresh-seed (`18..25`, `96`-run) pretraining experiment (`4`-layer `d_model=256` `CausalLM`, `8,388,608` final tokens/run, `cuda`/`bf16` on `skampere1`) testing **one primary headline contrast** (`within_domain_conditional` minus `tilt_4x_shuffled` on held-out `fresh_target` NLL, isolating genuine within-stratum compression alignment from `N_eff = 86.57%` rank concentration) alongside two co-registered mechanism gates: (**Q8a**) the `m = 5` Holm-adjusted within-stratum rank-tilt dose-response ($K \in \{1\times, 2\times, 4\times, 8\times, 16\times\}$ + `tilt_4x_shuffled`) at exact population `(domain, compression_bin)` exposure, and (**Q8b**) convex mixing $\lambda \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$ between `zipmix_domain_bin` and `token_proportional` (plus combined `mix_db_050_tilt4x`), mapped as a held-out `(fresh_target, fresh_broad)` NLL frontier next to the compact `doge` adaptation. Fixed on 12-01-2026 together with [`PREDICTIONS.md`](PREDICTIONS.md) before any measured run.

## 1. Scientific questions and mechanisms (fixed before Experiment 08 runs)

`Exp 04 expt_v2` exposed two distinct phenomena:
1. **Within-stratum compression-alignment ranking (`within_domain_conditional`, $K = 4\times$):** At locked population `(domain, compression_bin)` masses (`14.8289%` PubMed), tilting block weights inside each stratum reduced `fresh_target` NLL by `-0.03075` nats/token without `fresh_broad` regression (`+0.00131`). However, only $K = 4\times$ was tested, and `expt_v2` had **no within-stratum permutation control** matching the `86.5697%` effective pool size (`N_eff`). Increasing $K$ raises alignment concentration while decreasing unique pool coverage (`47.03%` at $1\times \to 41.55\%$ at $16\times$).
2. **Domain-exposure vs broad-retention tradeoff (`zipmix_domain_bin`):** Unit-$z$ Boltzmann stratum weighting ($\lambda = 1.0$) lifted PubMed exposure from `14.8289%` to `38.7701%` and matched compact `doge` on `fresh_target` (`4.81711` vs `4.81753`), but starved `DM Mathematics` (`0.2859%` vs `2.4359%` in `token_proportional` and `5.50%` in `doge`), `FreeLaw` (`2.13%`), and `Github` (`2.94%`), causing `+0.24186` nats/token `fresh_broad` regression vs `token_proportional` (`+0.27588` vs `doge`). Because per-domain cross-entropy follows convex diminishing returns in domain token allocation ($L_d(p_d) \approx L_d^\infty + A_d p_d^{-\alpha}$), interior convex mixtures $p(\lambda) = (1 - \lambda) p_{\text{tok}} + \lambda p_{\text{db}}$ should capture a concave majority of the target NLL gain while preventing severe broad-domain starvation.

### Variant definitions (`12` variants, verified on `train.npz`)

Let $g = (d, b)$ index the `62` nonempty `(domain, compression_bin)` strata in `train.npz` (`N = 103,123` blocks), with population mass $M_g^{\text{tok}} = n_g / N$ and unit-$z$ Boltzmann mass $M_g^{\text{db}} \propto n_g \exp(z_g)$. Inside stratum $g$ of size $m_g$, let $R_i$ be the average rank of clipped similarity $\max(s_i^{\max}, 0)$, $z_i = (R_i - 0.5)/m_g - 0.5$ (`0` if constant), and $w_i(K) = \exp(\log(K) \, z_i)$.

| Variant | Axis | PubMed mass | `DM Math` mass | Effective pool `N_eff / N` | Unique pool seen (`2048` steps) | Max block expected draws (`2048` steps) |
|---|---|---:|---:|---:|---:|---:|
| `token_proportional` (`1x`, $\lambda=0$) | Shared anchor | `14.8289%` | `2.4359%` | `100.0000%` | `47.03%` | `0.636x` |
| `tilt_2x` ($K=2$) | Q8a dose | `14.8289%` | `2.4359%` | `96.1822%` | `46.61%` | `0.881x` |
| `within_domain_conditional` ($K=4$) | Primary & Q8a | `14.8289%` | `2.4359%` | `86.5697%` | `45.42%` | `1.175x` |
| `tilt_8x` ($K=8$) | Q8a dose | `14.8289%` | `2.4359%` | `74.8198%` | `43.66%` | `1.510x` |
| `tilt_16x` ($K=16$) | Q8a dose | `14.8289%` | `2.4359%` | `63.6658%` | `41.55%` | `1.879x` |
| `tilt_4x_shuffled` ($K=4$, permuted in $g$) | Primary control | `14.8289%` | `2.4359%` | `86.5697%` | `45.42%` | `1.175x` |
| `mix_db_025` ($\lambda=0.25$) | Q8b frontier | `20.8142%` | `1.8984%` | `96.5664%` | `46.68%` | `0.977x` |
| `mix_db_050` ($\lambda=0.50$) | Q8b frontier | `26.7995%` | `1.3609%` | `87.5481%` | `45.69%` | `1.318x` |
| `mix_db_075` ($\lambda=0.75$) | Q8b frontier | `32.7848%` | `0.8234%` | `75.7567%` | `44.17%` | `1.660x` |
| `zipmix_domain_bin` ($\lambda=1.00$) | Q8b endpoint | `38.7701%` | `0.2859%` | `63.7383%` | `42.18%` | `2.001x` |
| `mix_db_050_tilt4x` ($\lambda=0.50$, $K=4$) | Q8b combined | `26.7995%` | `1.3609%` | `75.7885%` | `44.13%` | `2.427x` |
| `doge` (`512` proxy + `2048` final steps) | Learned frontier ref | learned (~`39%`) | learned (~`5.5%`) | learned (~`51%`) | learned | learned (`1.281x` FLOPs) |

For `tilt_4x_shuffled`, scores inside each sorted `(domain, bucket)` stratum $g$ are permuted deterministically using `np.random.default_rng(seed + sampling_seed_offset + 297 + idx_g)` before computing ranks, preserving exact joint `(domain, compression_bin)` masses and exact `N_eff = 86.5697%`.

## 2. Seeds, architecture, compute budget, harness, and corpus repeat disclosure

- **Training seeds (`8`, strictly fresh):** `18, 19, 20, 21, 22, 23, 24, 25` (disjoint from `0..5` in `expt_v1/v2` and `6..17` in `expt_v3`; seeds `< 18` are rejected at runtime by `Config.validate()`). Total declared runs: `12 × 8 = 96` (`expected_cells = 96`). At `n = 8` paired seeds, the minimum two-sided exact binomial sign-test p-value is $2 \times 0.5^8 = 0.0078125$ (`8/8` same-sign seeds, surviving Holm multiplicity up to `m = 6`: `6 × 0.0078125 = 0.046875 < 0.05`), whereas `7/8` same-sign seeds gives `p = 0.0703125 >= 0.05` (conservative: a single seed flip prevents `SUPPORTED` under the sign-test gate even if the 20,000-draw bootstrap CI excludes zero).
- **Model & training recipe:** Identical to `expt_v2`: custom PyTorch `CausalLM` (`5,289,472` parameters: `d_model=256`, `n_layers=4`, `n_heads=4`, `d_ff=1024`, `vocab_size=8192`, `seq_len=128`), `batch_size=32`, `final_steps=2048` (`8,388,608` predicted tokens/run = `0.6355` corpus epochs; `proxy_steps=512` for `doge`), `lr=5e-4`, `warmup_steps=100`, `min_lr_ratio=0.1`, `weight_decay=0.1`, `grad_clip=1.0`, `checkpoint_every=256`, `device="cuda"`, `precision="bf16"`, `max_recoveries=1`.
- **Token, FLOPs, and GPU-hour budget:**
  - **Final training-token budget:** `8,388,608` predicted tokens per run (`805,306,368` final tokens across all `96` runs).
  - **End-to-end compute:** Static variants (`11 × 8 = 88` runs) cost `2.662e+14` `6*P*T` FLOPs proxy/run (zero proxy/reference models). Compact `doge` (`8` runs) adds `512` proxy steps (`20` train blocks across `10` domains + `16` dev blocks per step = `2,359,296` extra gradient tokens/run), costing `3.411e+14` FLOPs proxy/run (`1.281x` static FLOPs). Total across `96` runs: `2.615e+16` FLOPs proxy.
  - **Hardware and GPU-hour cap:** Custom PyTorch `train.py` on shared `skampere1` NVIDIA A100-SXM4-80GB (`cuda`/`bf16`, `< 2` GiB VRAM; allocated ceiling `<= 7.5` GPU-hours within the `12` GPU-hour combined session cap across `expt_v3` and `Exp 08`).
- **Finite-pool repeat disclosure:** `train.npz` holds `103,123` blocks (`13,199,744` predicted tokens; `15,292` PubMed blocks). At `2048` steps (`65,536` sampled blocks), corpus-wide sampling is `0.6355` epochs, while PubMed sampling rises across $\lambda \in \{0, 0.25, 0.50, 0.75, 1.0\}$ as `0.6355, 0.8920, 1.1485, 1.4050, 1.6615` PubMed epochs, and `mix_db_050_tilt4x` reaches `2.427x` expected draws on the highest-ranked PubMed block.

## 3. Single primary contrast, co-registered mechanism gates, and missing-run policy

- **Metric, splits, and resampling:** Held-out per-token NLL in nats/token (**lower is better**; subtraction order `candidate` held-out NLL minus `baseline` held-out NLL, so negative favors `candidate`) on primary split `fresh_target` (`eval_window2.npz`, `n = 122` blocks) and primary tradeoff split `fresh_broad` (`eval_window2.npz`, `n = 508` blocks), with continuity `target` (`n = 128`) and `broad` (`n = 512`) co-reported. Every contrast reports the **20,000-draw paired-seed percentile bootstrap 95% confidence interval** (`resampling_unit = "training_seed"`, `n = 8` seeds, deterministic seed `20261201 + offset`), paired Student-$t$ 95% CI (`df = 7`), two-sided exact binomial sign-test p-value, and exact $2^8 = 256$ / 20,000-draw sign-flip permutation p-value.
- **Missing/failed runs:** All `96` runs stay in `expected_cells` and all `8` seeds stay in `expected_seeds`; zero deletion or imputation; `max_recoveries = 1` for infrastructure interruptions only (`numerical` nonfinite failures never retried). Incomplete denominators block `SUPPORTED`.
- **Single Primary Headline Contrast (`m = 1`):**
  $$\Delta_s^{\text{prim}} = \text{NLL}_{\text{within\_domain\_conditional}, s}^{\text{fresh\_target}} - \text{NLL}_{\text{tilt\_4x\_shuffled}, s}^{\text{fresh\_target}}, \qquad s \in \{18, \dots, 25\}.$$
  - **Subtraction order in words:** `within_domain_conditional` held-out NLL minus `tilt_4x_shuffled` held-out NLL (both lock identical `(domain, compression_bin)` masses and identical `N_eff = 86.5697%`; negative favors target compression alignment over random within-stratum rank concentration).
  - **`SUPPORTED`:** All `96/96` declared runs complete (`full_matrix_complete = true`), $\bar{\Delta}^{\text{prim}} \le -0.015$ nats/token, 20,000-draw paired-seed bootstrap `97.5th` percentile `< 0.0`, exact two-sided sign-test `p-val < 0.05` (`8/8` seeds negative), and `fresh_broad` mean diff `within_domain_conditional minus tilt_4x_shuffled <= +0.010` nats/token.
  - **`NOT_SUPPORTED`:** `8/8` paired seeds complete on the primary contrast and either $\bar{\Delta}^{\text{prim}} \ge 0.0$ nats/token, 20,000-draw seed-bootstrap `2.5th` percentile `> -0.010`, or `fresh_broad` mean diff `> +0.020` with `2.5th` percentile `> 0.0`.
  - **`NOT_ESTABLISHED`:** Otherwise.
- **Co-registered Sub-Gate Q8a — Within-Stratum Rank-Tilt Dose-Response (`m = 5` Holm-adjusted family on `fresh_target`):**
  Family (`5` contrasts): `tilt_2x - token_proportional`, `within_domain_conditional - token_proportional`, `tilt_8x - token_proportional`, `tilt_16x - token_proportional`, and `within_domain_conditional - tilt_4x_shuffled`.
  - **`SUPPORTED`:** All `48/48` Q8a runs (`6` Q8a variants × `8` seeds) complete; `within_domain_conditional` minus `tilt_4x_shuffled` has mean `<= -0.015` nats/token, 20,000-draw seed-bootstrap `97.5th` percentile `< 0.0`, and Holm-adjusted sign-test `p-val < 0.05` across the `5`-contrast family; **and** at least one $K \in \{2, 4, 8, 16\}$ beats `token_proportional` on `fresh_target` with mean `< 0.0`, 20,000-draw seed-bootstrap `97.5th` percentile `< 0.0`, Holm `p-val < 0.05`, and `fresh_broad` mean diff `<= +0.010` nats/token.
  - **`NOT_SUPPORTED`:** `48/48` Q8a runs complete and either `within_domain_conditional` minus `tilt_4x_shuffled` `>= 0.0` nats/token (generic rank concentration explains the effect) or all $K \in \{2, 4, 8, 16\}$ have `fresh_target` mean diff `>= 0.0` vs `token_proportional`.
  - **`NOT_ESTABLISHED`:** Otherwise.
- **Co-registered Sub-Gate Q8b — Target-vs-Broad Tradeoff Frontier (`mix_db_050_tilt4x` pre-selected candidate + chord convexity):**
  Define target gain $G_s(m) = \text{NLL}_{\text{tok}, s}^{\text{fresh\_target}} - \text{NLL}_{m, s}^{\text{fresh\_target}}$ (higher is better) and broad regression $R_s(m) = \text{NLL}_{m, s}^{\text{fresh\_broad}} - \text{NLL}_{\text{tok}, s}^{\text{fresh\_broad}}$ (lower is better).
  - **`SUPPORTED`:** All `56/56` Q8b frontier runs (`6` static mixtures `token_proportional`, `mix_db_025`, `mix_db_050`, `mix_db_075`, `zipmix_domain_bin`, `mix_db_050_tilt4x` plus `1` learned `doge` adaptation × `8` seeds = `56` runs) complete; on `8/8` paired seeds:
    1. `mix_db_050_tilt4x` retains `>= 65%` of `zipmix_domain_bin`'s mean `fresh_target` gain ($\bar{G}(\text{mix\_db\_050\_tilt4x}) \ge 0.65 \, \bar{G}(\text{zipmix\_domain\_bin})$) with 20,000-draw seed-bootstrap `97.5th` percentile of `mix_db_050_tilt4x - token_proportional` `< -0.20` nats/token and exact sign-test `p-val < 0.05`;
    2. `mix_db_050_tilt4x` removes `>= 65%` of `zipmix_domain_bin`'s mean `fresh_broad` regression ($\bar{R}(\text{mix\_db\_050\_tilt4x}) \le 0.35 \, \bar{R}(\text{zipmix\_domain\_bin})$ and $\bar{R}(\text{mix\_db\_050\_tilt4x}) \le +0.085$ nats/token); and
    3. Sublinear frontier convexity at $\lambda = 0.50$: paired midpoint deviation $\text{NLL}_{\text{mix\_db\_050}, s} - \frac{1}{2}(\text{NLL}_{\text{tok}, s} + \text{NLL}_{\text{db}, s}) < 0$ on **both** `fresh_target` and `fresh_broad` with exact two-sided sign-test `p-val < 0.05`.
  - **`NOT_SUPPORTED`:** Complete `56/56` Q8b runs and either midpoint deviation `>= 0` on `fresh_target` or `fresh_broad` (no inward Pareto bend beyond linear trade-off) or $\bar{R}(\text{mix\_db\_050\_tilt4x}) > 0.60 \, \bar{R}(\text{zipmix\_domain\_bin})$.
  - **`NOT_ESTABLISHED`:** Otherwise.
  - **Separate `doge` frontier comparison (reported unconditionally alongside Q8b):** Paired differences `variant minus doge` on `fresh_target` and `fresh_broad` across the `6` static frontier points (`token_proportional`, `mix_db_025`, `mix_db_050`, `mix_db_075`, `zipmix_domain_bin`, `mix_db_050_tilt4x`), with `m = 6` Holm-adjusted exact sign-test p-values computed in `analyze.py`, testing whether any convex combination of `token_proportional` and `zipmix_domain_bin` closes the `+0.276` broad gap to `doge` without losing target parity.

## 4. Pre-run audit log (documented before any Experiment 08 data exists)

- **12-01-2026 (pre-smoke, zero runs executed):** Elevated `within_domain_conditional` minus `tilt_4x_shuffled` on `fresh_target` to the single `m = 1` primary headline contrast while retaining co-registered sub-gates `Q8a` and `Q8b`; added explicit token/FLOPs/GPU-hour budget; hardened `train.py:Config.validate()` to reject seeds `< 18` at runtime; added `primary_gate` and the `m = 6` Holm-adjusted `variant minus doge` frontier table to `analyze.py`; corrected wording of the `56` Q8b runs (`6` static + `1` learned `doge`) and aligned `maxE` table entries to exact `train.npz` `sampling_probabilities()` values (`0.881x, 1.175x, 1.510x, 1.879x, 1.318x, 2.001x, 2.427x`).
