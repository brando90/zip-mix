# Experiment 04 Version 3 (`expt_v3`) — Confirmatory Pretraining Results

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v3/results.md>

**Status:** `COMPLETE` (`48/48` runs complete, `0` failed, `0` interrupted, `0` recovered; started `12-01-2026 16:03 PST`, last run finished `12-01-2026 16:41 PST`; `PID 3163760`, `skampere1` GPU 5, `bf16`)

**Last updated:** 12-01-2026 18:00 PST

## Bottom line

- **Primary gate verdict (`m = 1`): `SUPPORTED`.** On fresh seeds `6..17` (never used in `expt_v2`), fixed-exposure `within_domain_conditional` beats `token_proportional` on held-out `fresh_target` NLL in `12/12` paired seeds.
- **Number:** `within_domain_conditional` minus `token_proportional` = **`-0.03718` nats/token** (lower NLL is better, so negative favors `within_domain_conditional`); `fresh_target` = `eval_window2.npz`, `n = 122` non-overlapping held-out PubMed blocks; 20,000-draw paired-seed percentile bootstrap 95% CI `[-0.04340, -0.03060]`, resampling unit = training seed; exact two-sided sign test `p = 0.00048828`.
- **Broad retention guard held:** `fresh_broad` (`eval_window2.npz`, `n = 508` blocks) difference `+0.00189` nats/token, CI `[-0.00297, 0.00701]`, `5/7/0` negative/positive/tie, within the frozen `+0.010` limit.
- **Matches the `expt_v2` direction.** `expt_v2` (6 seeds `0..5`) gave `-0.03075` on `fresh_target`, raw `p = 0.03125` (the minimum possible with 6 seeds, not significant after Holm over 7). The `expt_v3` effect is the same sign and similar size with a CI that excludes zero.
- **Counterevidence kept visible:** `zipmix_domain_bin` minus `domain_matched_zipmix` on `fresh_target` = `-0.00036` `[-0.00434, 0.00403]` (sign-test `p = 0.77441`): joint `(domain, bin)` exposure still adds nothing over domain matching. Both are `+0.236` / `+0.238` nats/token worse than `token_proportional` on `fresh_broad` (sign-test `p = 0.00048828`).

**Model, architecture & harness:** `4`-layer `d_model=256` `CausalLM` (`5,289,472` parameters, `8,388,608` final predicted tokens per run), custom PyTorch `train.py` on `skampere1` (`NVIDIA A100-SXM4-80GB`) GPU 5, `bf16` autocast (`fp32` master weights). Analysis = `no LLM, python on skampere1` (`analyze.py`). The orchestration that wrote the protocol and code was agy CLI (`gemini-4-carbon-high`); no LLM produced any number below.

## Primary confirmatory contrast (`within_domain_conditional` minus `token_proportional`, paired over seeds `6..17`)

| Split (file, blocks) | Paired seeds | Mean diff, nats/token [20k seed-bootstrap 95% CI] | Neg/Pos/Tie | Exact sign-test p |
|---|---:|---|---:|---:|
| `fresh_target` (`eval_window2.npz`, `n = 122`) — **primary** | 12/12 | **-0.03718** [-0.04340, -0.03060] | 12/0/0 | 0.00048828 |
| `fresh_broad` (`eval_window2.npz`, `n = 508`) — guard | 12/12 | +0.00189 [-0.00297, 0.00701] | 5/7/0 | 0.77441 |
| continuity `target` (`eval.npz`, `n = 128`) | 12/12 | -0.04409 [-0.05062, -0.03740] | 12/0/0 | 0.00048828 |
| continuity `broad` (`eval.npz`, `n = 512`) | 12/12 | +0.00163 [-0.00498, 0.00855] | 5/7/0 | 0.77441 |

## Per-method held-out NLL (nats/token, lower is better, mean over 12 seeds [20k seed-bootstrap 95% CI])

| Method | `fresh_target` | `fresh_broad` | Continuity `target` | Unique pool seen | Mean repeats (seen) |
|---|---|---|---|---:|---:|
| `token_proportional` | 5.21461 [5.21001, 5.21924] | 4.92417 [4.91978, 4.92879] | 5.18549 [5.17903, 5.19233] | 47.03% | 1.351x |
| `within_domain_conditional` | 5.17742 [5.17251, 5.18185] | 4.92606 [4.92088, 4.93171] | 5.14140 [5.13657, 5.14624] | 45.44% | 1.398x |
| `domain_matched_zipmix` | 4.82451 [4.81965, 4.82937] | 5.16231 [5.15833, 5.16600] | 4.77418 [4.77024, 4.77812] | 42.29% | 1.503x |
| `zipmix_domain_bin` | 4.82415 [4.81786, 4.83110] | 5.15995 [5.15408, 5.16555] | 4.77209 [4.76604, 4.77874] | 42.24% | 1.505x |

The training pool is small, so every arm repeats part of it (mean repeats among seen examples `1.35x`–`1.51x`); this is a disclosed property of the compact setup, not a corpus-scale claim.

## Predictions versus outcome (from `PREDICTIONS.md`, fixed before any measured run)

| Quantity (12 seeds `6..17`) | Predicted | Measured | Result |
|---|---|---|---|
| `within_domain_conditional` minus `token_proportional`, `fresh_target` | `-0.025` to `-0.036` | `-0.03718` [-0.04340, -0.03060] | **miss** (slightly stronger than predicted) |
| same, `fresh_broad` | `-0.003` to `+0.005` | `+0.00189` [-0.00297, +0.00701] | hit |
| `domain_matched_zipmix` minus `token_proportional`, `fresh_target` / `fresh_broad` | `-0.370` to `-0.400` / `+0.225` to `+0.250` | `-0.39009` / `+0.23815` | hit / hit |
| `zipmix_domain_bin` minus `token_proportional`, `fresh_target` / `fresh_broad` | `-0.370` to `-0.400` / `+0.230` to `+0.255` | `-0.39045` / `+0.23578` | hit / hit |
| `zipmix_domain_bin` minus `domain_matched_zipmix`, `fresh_target` | `-0.005` to `+0.005`, CI straddles 0 | `-0.00036` [-0.00434, +0.00403] | hit |
| same, `fresh_broad` | `+0.002` to `+0.010` | `-0.00237` [-0.00688, +0.00221] | **miss** (opposite sign, CI includes 0) |
| `token_proportional` / `within_domain_conditional` absolute `fresh_target` NLL | `5.18` to `5.22` / `5.15` to `5.19` | `5.21461` / `5.17742` | hit / hit |
| Gate call | `SUPPORTED` | `SUPPORTED` | hit |

## Run receipts

- Matrix: `4` methods × `12` fresh seeds `6..17` = `48` runs, frozen before launch in [`PROTOCOL.md`](PROTOCOL.md) and [`PREDICTIONS.md`](PREDICTIONS.md); `16`-step smoke run (seed `999`) and CPU tests (`4/4` here, `16/16` in the parent `expt_v2/test_train.py`) passed before the gated launch.
- Committed receipts (no `.pt`): per-run `metrics.json`, `mixture.json`, `heldout_nll.npz`, `manifest.json`, `frozen_config.json`, `analysis.json`, `analysis.md` and the paired plot in [`results/measured/`](results/measured/). `analyze.py` run on `results/measured/` alone reproduces `analysis.json` of the original `runs/skampere1_bf16_20261201/` exactly. Model checkpoints (`.pt`) and the raw `runs/` folder (gitignored) stay on `skampere1`.
- Regenerate: `CUDA_VISIBLE_DEVICES="" python3 -B experiments/04_validation_guided_zipmix/expt_v3/analyze.py --output-dir experiments/04_validation_guided_zipmix/expt_v3/results/measured`.

## Scope

A `SUPPORTED` verdict here covers this compact 4-layer, `8.39M`-token-per-run setup on one PubMed target and a broad held-out set, at `12` seeds. It does not show the gain at larger scale or on other targets.

**TLDR-end:** [zip-mix: exp04 expt_v3] Confirmatory replication on fresh seeds 6..17 (`custom PyTorch train.py on skampere1 GPU 5, bf16`, 48/48 complete, 0 failed): `within_domain_conditional` minus `token_proportional` = -0.03718 nats/token on `fresh_target` (95% CI [-0.04340, -0.03060], 12/12 seeds negative, sign-test p = 0.00049), broad guard +0.00189; frozen gate `SUPPORTED`.
