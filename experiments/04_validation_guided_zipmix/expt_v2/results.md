# Experiment 04 expt_v2 — Live Pretraining Ledger

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v2/results.md>

**Status:** RUNNING (`23/48` complete, `0` failed, `0` recovered; started 11-29-2026 20:28 PT)

**Last updated:** 11-29-2026 22:11 PT

Prospective 8-arm × 6-seed (`48`-cell) pretraining comparison on frozen `expt_v2/data/` (`5.29M`-parameter CausalLM, `8,388,608` final tokens per cell, dual evaluation on fresh non-overlapping `eval_window2.npz` and continuity `eval.npz`), executed on Apple Silicon Metal Performance Shaders (`mps`, `fp32`) using [`config_mps_fp32.json`](config_mps_fp32.json) with original [`config.json`](config.json) preserved untouched.

Progress at ~`102` minutes: `23/48` cells complete clean (`doge_seed2` running now; Seeds `3–5` = `24` cells pending; ~`105–110 min` remaining; `1.9 GiB` run directory, `17 GiB` disk free).

## Phase status

| Phase | Status | Details |
|---|---|---|
| Data hashes & unit/MPS tests | DONE | 6/6 SHA-256 hashes match `data_manifest.json`; `17 passed` in `test_train.py` (including MPS end-to-end) |
| 48-cell pretraining matrix | IN PROGRESS | `23/48` complete (`8/8` seed `0`, `8/8` seed `1`, `7/8` seed `2`; `doge_seed2` running; `0` failures, `0` recoveries) |
| Paired analysis, figures & audited export | PENDING | Will run `analyze.py` and export compact audited receipts to `expt_v2/results/measured/` |

## Measured progress so far (`23/48` cells complete; Seeds `0–2` partial summary)

NLL in nats per next-token prediction; lower is better. Descriptive means across completed seeds only (remaining `25` cells stay in the declared `48`-cell denominator; no inferential test until all `6` seeds finish):

| Arm | Completed seeds | Fresh Target W2 mean NLL (`eval_window2.npz`) | Continuity Target W1 mean NLL (`eval.npz`) | Fresh Broad W2 mean NLL |
|---|---:|---:|---:|---:|
| `token_proportional` | 3/6 | 5.19817 | 5.17661 | 4.91758 |
| `zipmix_static` | 3/6 | 5.19108 | 5.16145 | 4.92561 |
| `zipmix_domain_bin` | 3/6 | 4.81370 | 4.76576 | 5.15726 |
| `domain_matched_zipmix` | 3/6 | 4.81370 | 4.75999 | 5.15172 |
| `shuffled_domain_bin` | 3/6 | 5.20216 | 5.16298 | 4.91413 |
| `within_domain_conditional` | 3/6 | 5.16502 | 5.13326 | 4.91464 |
| `doremi` | 3/6 | 5.26112 | 5.24620 | 4.89372 |
| `doge` | 2/6 (`seed 2` running) | 4.81201 | 4.75583 | 4.88896 |

**TLDR-end:** [zip-mix: exp04 expt_v2] 23/48 cells complete cleanly (0 failures, 0 recoveries); across Seeds 0–2, `zipmix_domain_bin` (4.81370 fresh target) and `domain_matched_zipmix` (4.81370 fresh target) match `doge` (4.81201 on 2/6 seeds), while `within_domain_conditional` (5.16502) beats `token_proportional` (5.19817) by ~0.033 nats.
