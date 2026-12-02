# Experiment 04 Version 3 — Confirmatory 12-Seed Replication of Fixed-Exposure Within-Stratum Alignment

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v3/PROTOCOL.md>

**As of:** 12-01-2026

**TLDR:** Prospective confirmatory pretraining study (`4` methods × `12` fresh training seeds `6..17` = `48` runs, `8,388,608` final tokens per run, `4`-layer `d_model=256` `CausalLM` in `bf16` on `skampere1` NVIDIA A100-SXM4-80GB) testing a single pre-registered primary contrast: `within_domain_conditional` minus `token_proportional` on held-out `fresh_target` negative log-likelihood (`eval_window2.npz`). Fixed on 12-01-2026 together with [`PREDICTIONS.md`](PREDICTIONS.md) before any `expt_v3` training run.

## 1. Scientific motivation and exploratory baseline (fixed before `expt_v3` runs)

In `experiments/04_validation_guided_zipmix/expt_v2` (`8` methods × `6` seeds `0..5` = `48/48` runs on Apple Silicon MPS `fp32`), joint `(domain, compression_bin)` Boltzmann weighting (`zipmix_domain_bin`) matched the compact `doge` adaptation on held-out `fresh_target` negative log-likelihood (`4.81711` vs `4.81753` nats/token, `p-val=1.0`), added nothing over exact domain-marginal matching (`domain_matched_zipmix`: `zipmix_domain_bin` minus `domain_matched_zipmix` = `-0.00130 [-0.00825, +0.00566]` nats/token, `p-val=0.6875`), and regressed `+0.27588 [0.26263, 0.28913]` nats/token on held-out `fresh_broad` relative to `doge`.

The single clean positive finding in `expt_v2` was fixed-exposure within-stratum compression-similarity ranking (`within_domain_conditional` minus `token_proportional`), which locks every `(domain, compression_bin)` joint probability mass identically to `token_proportional` (`14.8289%` PubMed mass, maximum stratum-mass discrepancy `< 10^{-16}`) and applies a `4x` exponential rank tilt inside each `(domain, compression_bin)` stratum:
- Held-out `fresh_target` (`eval_window2.npz`, `n = 122` blocks): `-0.03075 [-0.04192, -0.01958]` nats/token (`6/6` seeds negative, exact two-sided sign-test `raw p-val=0.03125`).
- Held-out continuity `target` (`eval.npz`, `n = 128` blocks): `-0.03858 [-0.04647, -0.03069]` nats/token (`6/6` seeds negative, `raw p-val=0.03125`).
- Held-out `fresh_broad` (`eval_window2.npz`, `n = 508` blocks): `+0.00131 [-0.00497, +0.00759]` nats/token (`raw p-val=0.6875`).

With `6` paired seeds, `raw p-val=0.03125` is the mathematical floor $2 \times (0.5)^6$ of a two-sided exact binomial sign test and cannot survive Holm step-down multiplicity correction across `7` comparisons (`7 × 0.03125 = 0.21875 > 0.05`). `expt_v3` is a dedicated confirmatory replication on `12` fresh seeds (`6..17`) with a **single** pre-registered primary contrast (`m = 1`).

## 2. Experimental matrix, compute budget, hardware, and corpus repeat disclosure

- **Methods (`4`):**
  1. `token_proportional` (baseline: uniform over all `103,123` training blocks; `14.8289%` PubMed mass; `100.0000%` effective block fraction).
  2. `within_domain_conditional` (candidate: identical `(domain, compression_bin)` joint masses to `token_proportional`, `14.8289%` PubMed mass, `w_i = exp(log(4) * z_i)` centered average-rank tilt inside each stratum; `86.5697%` effective block fraction, total variation `0.1688` from `token_proportional`).
  3. `domain_matched_zipmix` (reference control: matches `zipmix_domain_bin`'s exact 10-domain marginal distribution, `38.7701%` PubMed mass, uniform across blocks within each domain; `64.1406%` effective block fraction).
  4. `zipmix_domain_bin` (reference method: unit-$z$ Boltzmann tilt over `62` nonempty `(domain, compression_bin)` strata, `38.7701%` PubMed mass; `63.7383%` effective block fraction).
- **Training seeds (`12`, strictly fresh):** `6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17`. Seeds `0..5` from `expt_v1` and `expt_v2` are rejected at runtime by `Config.validate()` and are never reused or pooled into the confirmatory test. Total declared matrix: `4 × 12 = 48` method-by-seed runs (`expected_cells = 48`).
- **Model architecture and training settings:** Identical to `expt_v2/config.json`: custom PyTorch `CausalLM` (`5,289,472` parameters: `vocab_size=8192`, `seq_len=128`, `d_model=256`, `n_layers=4`, `n_heads=4`, `d_ff=1024`, `dropout=0.0`), `batch_size=32`, `final_steps=2048` (`8,388,608` predicted training tokens per run = `65,536` sampled blocks), AdamW (`lr=5e-4`, `betas=(0.9, 0.95)`, `weight_decay=0.1`, `warmup_steps=100`, cosine decay to `min_lr_ratio=0.1`, `grad_clip=1.0`), `checkpoint_every=256`, `eval_batch_size=64`, `sampling_seed_offset=10000`, `max_recoveries=1`.
- **Token, FLOPs, and GPU-hour budget:**
  - **Final training-token budget:** `8,388,608` predicted tokens per run (`402,653,184` tokens across all `48` runs).
  - **End-to-end compute:** Zero reference or proxy models (`1.00x` training compute per method; `2.662e+14` `6*P*T` FLOPs proxy per run, `1.278e+16` across `48` runs; alignment scores reuse the precomputed `expt_v1`/`expt_v2` LZ4/gzip pass).
  - **Hardware and GPU-hour cap:** Custom PyTorch `train.py` on one shared `skampere1` NVIDIA A100-SXM4-80GB (`device="cuda"`, `precision="bf16"` autocast with `fp32` master weights, TF32 disabled; `< 2` GiB VRAM; allocated ceiling `<= 3.5` GPU-hours within the `12` GPU-hour combined session budget across `expt_v3` and `Exp 08`).
- **Data provenance and finite-pool repeat disclosure:** Reuses `experiments/04_validation_guided_zipmix/expt_v2/data` verified by SHA-256 against `expt_v2/data/manifest.json` (`train.npz` `df2e5044cc01e825...`, `dev.npz` `fa1c72ba24ffde01...`, `eval.npz` `5f335a2be09d0b7b...`, `eval_window2.npz` `4707158c3d7a465e...`). `train.npz` contains `103,123` blocks (`13,199,744` predicted tokens across `14,341` documents; `15,292` PubMed blocks). At `65,536` sampled blocks per run (`0.6355` corpus-wide epochs, verified via `sampling_probabilities` on `train.npz`):
  - `token_proportional`: `47.03%` expected unique pool coverage, `0.6355` expected draws per block (`1.351x` mean draws per seen block, max block expected draws `0.636x`).
  - `within_domain_conditional`: `45.42%` expected unique pool coverage, `0.6355` PubMed epochs, maximum block expected draws `1.175x`.
  - `domain_matched_zipmix`: `42.25%` expected unique pool coverage, `1.6615` PubMed epochs, maximum block expected draws `1.949x`.
  - `zipmix_domain_bin`: `42.18%` expected unique pool coverage, `1.6615` PubMed epochs, maximum block expected draws `2.001x`.

## 3. Single primary contrast, statistical inference, and decision gate

- **Single primary contrast (`m = 1`):**
  $$\Delta_s = \text{NLL}_{\text{within\_domain\_conditional}, s}^{\text{fresh\_target}} - \text{NLL}_{\text{token\_proportional}, s}^{\text{fresh\_target}}, \qquad s \in \{6, \dots, 17\}.$$
  - **Subtraction order in words:** `within_domain_conditional` held-out negative log-likelihood minus `token_proportional` held-out negative log-likelihood.
  - **Metric and units:** Mean per-token cross-entropy negative log-likelihood (NLL) in nats per next-token prediction; **lower NLL is better**, so **negative $\Delta_s$ favors `within_domain_conditional`**.
  - **Primary split:** `fresh_target` in `eval_window2.npz` (`n = 122` non-overlapping held-out PubMed token blocks `[129:258]`, `15,616` predicted tokens).
  - **Retention guardrail split:** `fresh_broad` in `eval_window2.npz` (`n = 508` non-overlapping held-out non-target blocks across `8` non-PubMed Pile domains, `65,024` predicted tokens), with $\Delta_s^{\text{broad}} = \text{NLL}_{\text{within\_domain\_conditional}, s}^{\text{fresh\_broad}} - \text{NLL}_{\text{token\_proportional}, s}^{\text{fresh\_broad}}$.
  - **Co-reported secondary splits and reference contrasts (descriptive, outside the `m = 1` primary family):** Continuity `target` (`eval.npz`, `n = 128` blocks) and continuity `broad` (`eval.npz`, `n = 512` blocks), plus reference contrasts `zipmix_domain_bin` minus `domain_matched_zipmix` (isolating within-domain compression-bin weighting at `38.7701%` PubMed exposure), `zipmix_domain_bin` minus `token_proportional`, and `domain_matched_zipmix` minus `token_proportional`.
- **Resampling unit and interval / test definitions:**
  - **Resampling unit:** Independent **training seed** ($s \in \{6, \dots, 17\}$, `n = 12` paired training seeds), conditional on the fixed data splits. Evaluation-block counts (`122` or `508`) never inflate the replicate count.
  - **Primary interval:** **20,000-draw paired-seed percentile bootstrap 95% confidence interval** (`[2.5th, 97.5th]` percentiles of the mean paired difference across `B = 20,000` bootstrap resamples of the `12` training seeds with replacement, deterministic `numpy.random.default_rng(20261201 + offset)`).
  - **Co-reported parametric interval:** Paired-seed 95% Student-$t$ confidence interval (`df = 11`).
  - **Hypothesis tests:** (1) Exact two-sided binomial sign test (`scipy.stats.binomtest`, null $P(\Delta_s < 0) = 0.5$ among non-tied seeds; at `n = 12`, minimum p-value is $2 \times 0.5^{12} = 0.00048828$, and `>= 10/12` negative seeds yields $p \le 0.03857 < 0.05$); and (2) exact $2^{12} = 4,096$ enumeration plus 20,000-draw Monte Carlo paired-seed two-sided sign-flip permutation p-value (`numpy.random.default_rng(20261202 + offset)`).
- **Missing and failed run rule:**
  - All `48` runs in `manifest.json` remain in `expected_cells = 48` and all `12` seeds remain in `expected_seeds = 12`. No failed or interrupted run is dropped, replaced, or imputed.
  - Up to `max_recoveries = 1` infrastructure resume from a saved step checkpoint is permitted; numerical (`nonfinite`) failures are never retried.
  - If fewer than `48/48` declared runs complete (`full_matrix_complete = false`), `SUPPORTED` cannot be claimed.
- **Three-way verdict rule (`SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED`):**
  1. **`SUPPORTED`** if and only if all four conditions hold:
     - **Completeness:** All `48/48` declared runs in `manifest.json` complete (`12/12` paired seeds `6..17` across all `4` methods).
     - **Effect magnitude & direction:** Mean paired difference $\bar{\Delta}_{\text{fresh\_target}} \le -0.015$ nats/token.
     - **Statistical gate (`m = 1`):** Upper bound (`97.5th` percentile) of the 20,000-draw paired-seed percentile bootstrap 95% CI on `fresh_target` is `< 0.0` nats/token, **and** two-sided exact binomial sign-test `p-val < 0.05` (`>= 10/12` non-tied seeds negative).
     - **Broad retention guardrail:** Mean paired broad difference $\bar{\Delta}_{\text{fresh\_broad}} \le +0.010$ nats/token.
  2. **`NOT_SUPPORTED`** if `12/12` paired seeds complete for the primary contrast (`within_domain_conditional` and `token_proportional`) and **any** of the following holds:
     - $\bar{\Delta}_{\text{fresh\_target}} \ge 0.0$ nats/token (wrong or zero direction), **or**
     - Lower bound (`2.5th` percentile) of the 20,000-draw paired-seed bootstrap 95% CI on `fresh_target` is `> -0.010` nats/token (excludes gains of `0.010` nats/token or larger), **or**
     - Broad retention degrades materially: $\bar{\Delta}_{\text{fresh\_broad}} > +0.020$ nats/token with 20,000-draw paired-seed bootstrap `2.5th` percentile `> 0.0`.
  3. **`NOT_ESTABLISHED`** in all other cases (including incomplete runs `< 48/48` without primary-contrast refutation, small negative point estimate `-0.015 < mean < 0.0` whose CI still overlaps `-0.010`, sign-test `p-val >= 0.05`, or borderline broad drift `+0.010 < mean <= +0.020`).

## 4. Pre-run audit log (documented before any `expt_v3` data exists)

- **12-01-2026 (pre-smoke, zero runs executed):** Added standalone [`PREDICTIONS.md`](PREDICTIONS.md) with the measurement-contract table; hardened `train.py` so `Config.validate()` rejects seeds `0..5` at runtime and `frozen_config.json` binds SHA-256 digests of both `expt_v3/train.py` and `expt_v2/train.py`; updated `analyze.py` so `SUPPORTED` requires full `48/48` manifest completion (`full_matrix_complete = true`) while `NOT_SUPPORTED` evaluates as soon as `12/12` primary-contrast seeds complete; refined `domain_matched_zipmix` (`42.25%` unique coverage, `1.949x` max draws) and `within_domain_conditional` (`1.175x` max draws) pool disclosures to exact `train.npz` values. Dropped unlaunched `expt_v4` (`d_model=512`, `4096` steps) before any run because it reused seeds `6..17` and confounded `5.57x` model scale with `1.27`-epoch finite-pool repetition and an uncalibrated learning rate (`plan/plan.md`).
