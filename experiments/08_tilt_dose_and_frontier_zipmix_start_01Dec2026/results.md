# Experiment 08 (`08_tilt_dose_and_frontier_zipmix_start_01Dec2026`) — Dose-Response & Frontier Results

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md>

**Status:** `COMPLETE` (`96/96` runs complete, `0` failed, `0` interrupted, `0` recovered; started `12-01-2026 16:03 PST`, last run finished `12-01-2026 18:49 PST`; `PID 3163762`, `skampere1` GPU 2, `bf16`)

**Last updated:** 12-01-2026 19:10 PST

## Bottom line

All three frozen gates are `SUPPORTED`, with several point-prediction misses and one clause that passes narrowly (details below).

- **Primary (`m = 1`): `SUPPORTED`.** `within_domain_conditional` minus `tilt_4x_shuffled` on `fresh_target` (`eval_window2.npz`, `n = 122` blocks; nats/token, lower is better) = **`-0.03879`**, 20,000-draw paired-seed bootstrap 95% CI `[-0.04205, -0.03524]` (resampling unit = training seed, `n = 8` seeds `18..25`), `8/8` seeds negative, exact sign-test `p = 0.0078125`. The shuffled control (same `(domain, bin)` masses, same `N_eff = 86.57%`, ranks permuted inside each stratum) shows no gain versus `token_proportional` (`+0.00199` [`-0.00223`, `+0.00597`]), so the gain comes from compression alignment, not from concentrating the sampling weights. Broad guard: `fresh_broad` diff `+0.00439` [`+0.00114`, `+0.00782`] (inside the frozen `+0.010` limit, but the CI excludes zero: a small real broad cost).
- **Q8a dose-response: `SUPPORTED`.** Target gain versus `token_proportional` grows with the tilt: `2x` `-0.01987`, `4x` `-0.03680`, `8x` `-0.04698`, `16x` `-0.06022` (all `8/8` seeds negative, Holm `p = 0.039062`, `m = 5`). Broad cost grows too: `2x` `-0.00216`, `4x` `+0.00502`, `8x` `+0.00739`, `16x` `+0.01491`. `2x`, `4x` and `8x` all meet the frozen `<= +0.010` broad clause for "beats `token_proportional` without broad regression"; `16x` does not. Only `2x` has a negative point estimate on broad (`4x` and `8x` have small positive broad costs whose CIs exclude zero).
- **Q8b frontier: `SUPPORTED`, narrowly on one clause.** `mix_db_050_tilt4x` (`lambda = 0.50`, `K = 4`) minus `token_proportional`: `fresh_target` `-0.25257`, `fresh_broad` `+0.06548` (CI [`+0.05980`, `+0.07105`]). It keeps **`65.2%`** of `zipmix_domain_bin`'s target gain (frozen floor `65%`, so this passes by `0.2` points) and incurs **`28.1%`** of its broad regression (limit `35%`). The `lambda = 0.50` midpoint lies below the linear chord on both splits (target `-0.03443`, broad `-0.05184`, `8/8` seeds, `p = 0.0078125`).
- **Counterevidence kept visible:** compact `doge` (learned weights, `1.281x` FLOPs proxy) is better than every static frontier point on `fresh_broad` and ties `zipmix_domain_bin` on `fresh_target`. `mix_db_050_tilt4x` minus `doge` = `+0.13226` target, `+0.10249` broad (Holm `p = 0.046875`, both worse), so the mixture bends inward but does not reach `doge`. `zipmix_domain_bin` minus `doge` on `fresh_target` = `-0.00272` [`-0.01184`, `+0.00584`], i.e. a tie, with `+0.26982` worse broad.

## Predictions versus outcome (from `PREDICTIONS.md`, fixed before any measured run; differences versus `token_proportional`, nats/token)

| Variant | Predicted target diff | Measured target diff [20k seed-bootstrap 95% CI] | Predicted broad diff | Measured broad diff [20k seed-bootstrap 95% CI] |
|---|---|---|---|---|
| `tilt_2x` | `-0.022` to `-0.012` | -0.01987 [-0.02804, -0.01327] hit | `-0.003` to `+0.004` | -0.00216 [-0.00544, +0.00104] hit |
| `within_domain_conditional` | `-0.038` to `-0.024` | -0.03680 [-0.04180, -0.03121] hit | `-0.003` to `+0.006` | +0.00502 [+0.00047, +0.00937] hit |
| `tilt_8x` | `-0.052` to `-0.035` | -0.04698 [-0.05056, -0.04313] hit | `+0.000` to `+0.010` | +0.00739 [+0.00239, +0.01122] hit |
| `tilt_16x` | `-0.055` to `-0.032` | -0.06022 [-0.07023, -0.05019] **miss** | `+0.004` to `+0.018` | +0.01491 [+0.00848, +0.02120] hit |
| `tilt_4x_shuffled` | `-0.004` to `+0.010` | +0.00199 [-0.00223, +0.00597] hit | `-0.002` to `+0.008` | +0.00063 [-0.00238, +0.00455] hit |
| `mix_db_025` | `-0.185` to `-0.145` | -0.13097 [-0.13509, -0.12726] **miss** | `+0.010` to `+0.030` | +0.02201 [+0.01822, +0.02611] hit |
| `mix_db_050` | `-0.285` to `-0.245` | -0.22821 [-0.23544, -0.22086] **miss** | `+0.038` to `+0.068` | +0.06457 [+0.05775, +0.07045] hit |
| `mix_db_075` | `-0.355` to `-0.320` | -0.30981 [-0.31664, -0.30285] **miss** | `+0.095` to `+0.135` | +0.12279 [+0.11500, +0.12989] hit |
| `zipmix_domain_bin` | `-0.400` to `-0.375` | -0.38755 [-0.39427, -0.38082] hit | `+0.225` to `+0.255` | +0.23281 [+0.22835, +0.23702] hit |
| `mix_db_050_tilt4x` | `-0.305` to `-0.265` | -0.25257 [-0.25798, -0.24715] **miss** | `+0.040` to `+0.072` | +0.06548 [+0.05980, +0.07105] hit |
| `doge` | `-0.405` to `-0.370` | -0.38483 [-0.39185, -0.37817] hit | `-0.045` to `-0.025` | -0.03701 [-0.04580, -0.02822] hit |

The three gate calls match the pre-registered calls. Misses against the point predictions: the target gain of the lambda mixtures is smaller than predicted (`mix_db_025`, `mix_db_050`, `mix_db_075`, `mix_db_050_tilt4x`); the `lambda = 0.50` target midpoint deviation is `-0.03443` against a predicted `-0.05` to `-0.09` (broad `-0.05184` hit its `-0.05` to `-0.08` range); `mix_db_050_tilt4x` keeps `65.2%` of the target gain against a predicted `70%` to `76%`; the `mix_db_050_tilt4x` minus `doge` target difference is `+0.13226` against a predicted `+0.09` to `+0.12`, and its broad-regression cut is `71.9%` against a predicted `~73%` to `83%`; and the `16x` dose did not flatten (my reading: the mixtures are less concave than the earlier runs suggested). The Q8b retention clause passes by `0.2` points. Nothing was re-tuned after seeing results.

## Per-variant held-out NLL (nats/token, lower is better, mean over 8 seeds [20k seed-bootstrap 95% CI])

| Variant | `fresh_target` (`n = 122`) | `fresh_broad` (`n = 508`) |
|---|---|---|
| `token_proportional` | 5.21221 [5.20520, 5.21754] | 4.92347 [4.91737, 4.92862] |
| `tilt_2x` | 5.19234 [5.18548, 5.19888] | 4.92132 [4.91698, 4.92473] |
| `within_domain_conditional` | 5.17541 [5.17242, 5.17853] | 4.92849 [4.92239, 4.93351] |
| `tilt_8x` | 5.16523 [5.15925, 5.17049] | 4.93087 [4.92278, 4.93715] |
| `tilt_16x` | 5.15199 [5.14636, 5.15702] | 4.93839 [4.93542, 4.94175] |
| `tilt_4x_shuffled` | 5.21420 [5.20974, 5.21790] | 4.92411 [4.91708, 4.92991] |
| `mix_db_025` | 5.08124 [5.07662, 5.08518] | 4.94549 [4.94118, 4.94913] |
| `mix_db_050` | 4.98400 [4.97861, 4.98944] | 4.98804 [4.98038, 4.99487] |
| `mix_db_075` | 4.90240 [4.89650, 4.90908] | 5.04626 [5.04034, 5.05231] |
| `zipmix_domain_bin` | 4.82466 [4.81969, 4.83054] | 5.15629 [5.14782, 5.16168] |
| `mix_db_050_tilt4x` | 4.95964 [4.95412, 4.96518] | 4.98895 [4.98226, 4.99481] |
| `doge` | 4.82738 [4.81856, 4.83505] | 4.88646 [4.88106, 4.89154] |

## Run receipts

- Model, architecture & harness: `4`-layer `d_model=256` `CausalLM` (`5,289,472` parameters, `8,388,608` final predicted tokens per run, `2048` steps), custom PyTorch `train.py` on `skampere1` (`NVIDIA A100-SXM4-80GB`) GPU 2, `bf16` autocast. Analysis = `no LLM, python on skampere1` (`analyze.py`); orchestration that wrote the protocol and code was agy CLI (`gemini-4-carbon-high`). No LLM produced any number here.
- Matrix: `12` variants × `8` fresh seeds `18..25` = `96` runs, frozen in [`PROTOCOL.md`](PROTOCOL.md) and [`PREDICTIONS.md`](PREDICTIONS.md) before any measured run; CPU tests `23/23` and a `16`-step smoke run passed before launch.
- Committed receipts (no `.pt`) in [`results/measured/`](results/measured/): per-run `metrics.json`, `mixture.json`, `heldout_nll.npz`, `manifest.json`, `frozen_config.json`, `analysis.json`, `analysis.md`, `exp08_dose_and_frontier.png` and `.pdf`. `analyze.py` run on `results/measured/` alone reproduces the `analysis.json` of the original `runs/skampere1_bf16_20261201/` exactly. Checkpoints (`.pt`) stay on `skampere1`, out of Git.
- Regenerate: `CUDA_VISIBLE_DEVICES="" python3 -B experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/analyze.py --output-dir experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results/measured`.
- Pool repeats: the training pool is small (`0.6355` corpus epochs at `2048` steps); PubMed is sampled `0.64` to `1.66` epochs across `lambda` `0` to `1`, and `mix_db_050_tilt4x` draws its top PubMed block `2.427x` in expectation (see `PROTOCOL.md` section 2).

## Known analyzer limitations (from the QA pass; none changes a measured verdict, the frozen code was left as run)

- `analyze.py` prints two slightly different bootstrap CIs for the same paired contrast in `analysis.md`/`analysis.json` (different resampling offsets, differences about `0.0001` to `0.0002` nats/token). This file quotes `variant_minus_token_proportional` for every contrast versus `token_proportional`.
- The Q8b midpoint clause and the frozen sign tests use a two-sided exact sign test without a separate direction check; here all `8/8` seeds are strictly negative on the clauses concerned (target and broad midpoint deviations, primary contrast, Q8a contrasts), so the verdicts do not depend on it.
- Continuity splits (`eval.npz`, target `n = 128`, broad `n = 512`) are stored per arm in `analysis.json` but no paired continuity contrasts were computed for Exp 08, although `PROTOCOL.md` section 3 promises co-reporting. Fresh splits (`eval_window2.npz`) carry every gate and every number above.
- The QA pass also suggested direction and denominator guards in `analyze.py` and a stricter seed-type check in `train.py`; I did not edit frozen code after the runs. Fixes belong in a later experiment folder if wanted.

## Scope

Compact `4`-layer, `8.39M`-token-per-run setup, one PubMed target, `8` seeds. A `SUPPORTED` verdict is not a scale-up claim. At `8` seeds the smallest possible exact sign-test p is `0.0078125`, so a single seed flip would have moved a gate to `NOT_ESTABLISHED`.

**TLDR-end:** [zip-mix: exp08 dose-response & frontier] 96/96 runs complete (`custom PyTorch train.py on skampere1 GPU 2, bf16`): primary `within_domain_conditional` minus `tilt_4x_shuffled` = -0.03879 nats/token on `fresh_target` (CI [-0.04205, -0.03524], 8/8 seeds), Q8a and Q8b `SUPPORTED` (Q8b retention 65.2% vs 65% floor); `doge` still better on broad.
