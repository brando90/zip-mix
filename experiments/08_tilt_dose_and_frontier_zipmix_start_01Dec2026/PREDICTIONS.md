# Pre-Registered Quantitative Predictions — Experiment 08 (`08_tilt_dose_and_frontier_zipmix_start_01Dec2026`)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PREDICTIONS.md>

**As of:** 12-01-2026 (written and fixed before any Experiment 08 smoke or measured training run)

**TLDR:** Quantitative point/interval predictions and `ml-research-practice.md` measurement contract for all `12` variants across `8` fresh seeds (`18..25`, `96` runs) on `fresh_target` (`eval_window2.npz`, `n = 122` blocks) and `fresh_broad` (`eval_window2.npz`, `n = 508` blocks), derived solely from `expt_v2` outcomes (`seeds 0..5`) and `train.npz` domain-mass / effective-sample-size diagnostics (`no LLM, python on skampere1`).

## 1. Measurement contract (`ml-research-practice.md`, committed before running)

| Metric / check | Code path | Oracle / ideal limit | Intended behavior (`Exp 08`) | Literal compliance / invariant | Degenerate / negative control | Baseline (`token_proportional`) |
|---|---|---|---|---|---|---|
| Joint `(domain, bucket)` mass & `N_eff` parity (`within_domain_conditional` vs `tilt_4x_shuffled`) | `train.py:sampling_probabilities` | `0.0` discrepancy | `< 1e-15` mass diff across all `62` strata AND identical `N_eff = 86.5697%` | Permutes scores strictly inside each `(domain, bucket)` stratum | `tilt_4x_shuffled`: `0.000` to `+0.010` nats worse than `token_proportional` | `N_eff = 100.0000%`, `14.8289%` PubMed |
| Convex interpolation identity (`mix_db_lam`) | `train.py:sampling_probabilities` | Exact `(1-lam)*p_tok + lam*p_db` | `< 1e-15` L1 discrepancy per block | Monotone PubMed mass `14.83% -> 38.77%` | Linear loss chord (`0` convexity) if domains did not have diminishing returns | `lam = 0.0` |
| Primary contrast (`within_domain_conditional` minus `tilt_4x_shuffled` on `fresh_target`, `8` seeds `18..25`) | `analyze.py:evaluate_primary_gate` | `< -0.030` nats/token | **`-0.026` to `-0.042` nats/token** (`8/8` seeds `< 0`, sign `p = 0.00781`) | Resampling unit = `training_seed` (`n = 8`, `B = 20,000`) | If gain were pure `N_eff` artifact -> diff `~ 0.000` (`NOT_SUPPORTED`) | `-0.024` to `-0.038` vs `token_proportional` |
| Frontier convexity (`mix_db_050` minus `0.5*(tok + db)`) | `analyze.py:evaluate_q8b_gate` | `< -0.06` target, `< -0.06` broad | Target: `-0.05` to `-0.09` nats; Broad: `-0.05` to `-0.08` nats (`8/8` seeds `< 0`) | Strictly below linear chord on both splits | Linear/concave tradeoff -> `>= 0.0` (`NOT_SUPPORTED`) | Endpoints `0.0` by definition |
| `variant minus doge` on `fresh_broad` (`m = 6` Holm) | `analyze.py:analyze` | `<= 0.0` (parity with `doge`) | `mix_db_050_tilt4x` cuts `+0.276` gap down to `+0.075`–`+0.110`, **still worse than `doge`** | Compact `doge` uses `1.281x` FLOPs (`512` gradient-alignment proxy steps) | `zipmix_domain_bin` (`lam=1`): `+0.26` to `+0.29` broad regression vs `doge` | `token_proportional`: `+0.025` to `+0.045` worse than `doge` on `fresh_broad` |

## 2. Structural basis for predictions

1. **Power-law diminishing returns in domain token count (Q8b):** In `expt_v2`, raising PubMed exposure `2.615x` (`14.83% -> 38.77%`) lowered `fresh_target` NLL by `-0.3860` nats/token (`5.2031 -> 4.8171`), while cutting `DM Mathematics` `8.52x` (`2.44% -> 0.29%`), `Github` `2.90x` (`8.54% -> 2.94%`), and `FreeLaw` `2.22x` (`4.73% -> 2.13%`) raised `fresh_broad` NLL by `+0.2419` nats/token (`4.9192 -> 5.1611`). Because cross-entropy scales convexly with $p_d$ ($-\log p_d$ / $p_d^{-\alpha}$), $\lambda = 0.50$ (`26.80%` PubMed = `1.81x` baseline; `1.36%` `DM Mathematics` = `4.76x` higher than $\lambda=1.0$) should capture **~66%–72%** of the target NLL drop (`-0.25` to `-0.28` nats) while suffering **only ~18%–28%** of the broad NLL penalty (`+0.04` to `+0.07` nats). Adding the `4x` within-stratum rank tilt (`mix_db_050_tilt4x`) should add a further `-0.015` to `-0.030` nats on `fresh_target` (`~70%–77%` total target retention) with negligible extra broad cost.
2. **Why no $\lambda \in [0, 1]$ will strictly beat `doge` on both axes simultaneously (honest counter-prediction):** Even at $\lambda = 0$ (`token_proportional`), `fresh_broad` in `expt_v2` was `4.9192` vs `doge`'s `4.8852` (`+0.0340` nats worse), because `eval_window2.npz` `fresh_broad` weights the `8` non-target domains roughly equally (~`63.5` blocks/domain) whereas `token_proportional` leaves `34.06%` mass on `Pile-CC` and only `2.44%` on `DM Mathematics` (`doge` allocates `~5.50%` to `DM Mathematics`). Thus the `(token_proportional, zipmix_domain_bin)` convex curve will bend **strongly inward below the linear chord** (`Q8b = SUPPORTED`), slashing the broad gap vs `doge` from `+0.276` nats down to `~+0.08` to `+0.11` nats at $\lambda = 0.50$, **but will not reach `doge`'s `(4.818, 4.885)` point** without also re-balancing non-target domains or imposing a domain floor.
3. **Concave / interior-optimum rank-tilt dose-response (Q8a):** As $K$ increases across `1x, 2x, 4x, 8x, 16x` at fixed `(domain, compression_bin)` exposure, mean alignment score rises monotonically while `N_eff / N` falls (`100.0%, 96.2%, 86.6%, 74.8%, 63.7%`). We predict `fresh_target` gain grows from `2x` (`~ -0.016` nats) to `4x` (`~ -0.031` nats) and `8x` (`~ -0.038` to `-0.048` nats), then **flattens or partially turns back** between `8x` and `16x` (`~ -0.035` to `-0.050` nats) as block repetition (`maxE = 1.879x`, unique pool `41.55%`) offsets marginal alignment quality, while `tilt_4x_shuffled` stays near zero or slightly positive (`0.000` to `+0.008` nats/token due to unaligned `N_eff` loss).

## 3. Pre-registered table of predicted held-out NLL (`cuda`/`bf16`, `8` seeds `18..25`)

Baseline anchor (`token_proportional`) may shift uniformly by `±0.02` nats between MPS `fp32` (`expt_v2`) and A100 `bf16`; paired differences relative to `token_proportional` are the primary predicted quantities:

| Variant | Predicted `fresh_target` diff vs `token_proportional` (nats/token) | Predicted `fresh_broad` diff vs `token_proportional` (nats/token) | Predicted sign consistency (`8` seeds) |
|---|---|---|---|
| `token_proportional` | `0.000` (anchor: abs `~5.18–5.22`) | `0.000` (anchor: abs `~4.90–4.94`) | anchor |
| `tilt_2x` | `-0.012` to `-0.022` | `-0.003` to `+0.004` | `7/8`–`8/8` negative on target |
| `within_domain_conditional` (`4x`) | `-0.024` to `-0.038` | `-0.003` to `+0.006` | `8/8` negative on target |
| `tilt_8x` | `-0.035` to `-0.052` | `+0.000` to `+0.010` | `8/8` negative on target |
| `tilt_16x` | `-0.032` to `-0.055` (diminishing return vs `8x`) | `+0.004` to `+0.018` | `8/8` negative on target |
| `tilt_4x_shuffled` | `-0.004` to `+0.010` (null/slight loss) | `-0.002` to `+0.008` | straddles `0` (`p >= 0.25`) |
| `mix_db_025` ($\lambda=0.25$) | `-0.145` to `-0.185` | `+0.010` to `+0.030` | `8/8` negative on target |
| `mix_db_050` ($\lambda=0.50$) | `-0.245` to `-0.285` | `+0.038` to `+0.068` | `8/8` negative on target |
| `mix_db_075` ($\lambda=0.75$) | `-0.320` to `-0.355` | `+0.095` to `+0.135` | `8/8` negative on target |
| `zipmix_domain_bin` ($\lambda=1.00$) | `-0.375` to `-0.400` | `+0.225` to `+0.255` | `8/8` negative on target |
| `mix_db_050_tilt4x` ($\lambda=0.50, 4\times$) | `-0.265` to `-0.305` (`~70–76%` of $\lambda=1$ gain) | `+0.040` to `+0.072` (`~73–83%` regression cut) | `8/8` negative on target |
| `doge` (compact learned) | `-0.370` to `-0.405` | `-0.025` to `-0.045` (beats `token_proportional` on broad) | `8/8` negative on both |

## 4. Pre-registered gate calls

- **Primary Headline Gate (`within_domain_conditional` minus `tilt_4x_shuffled` on `fresh_target`, `m = 1`):** Predicted **`SUPPORTED`** (`8/8` seeds negative, mean `-0.026` to `-0.042` nats/token, exact sign-test `p = 0.00781 < 0.05`; note that if `7/8` seeds are negative and `1/8` flips positive by noise, exact binomial sign-test `p = 0.0703 >= 0.05` will conservatively land in **`NOT_ESTABLISHED`**).
- **Sub-Gate Q8a (`m = 5` Holm dose-response):** Predicted **`SUPPORTED`** (`within_domain_conditional` beats `tilt_4x_shuffled` at Holm `p = 0.0391 < 0.05`; peak target gain at `tilt_8x` or `tilt_16x` with diminishing returns above `8x`).
- **Sub-Gate Q8b (frontier tradeoff):** Predicted **`SUPPORTED`** (`mix_db_050_tilt4x` retains `>= 65%` of `zipmix_domain_bin`'s target gain while cutting `>= 65%` of its broad regression, and $\lambda = 0.50$ lies strictly below the linear chord in `8/8` seeds on both splits), **accompanied by the explicit counterevidence** that `mix_db_050_tilt4x` still trails `doge` by `~0.09–0.12` nats on `fresh_target` and `~0.08–0.11` nats on `fresh_broad`.
