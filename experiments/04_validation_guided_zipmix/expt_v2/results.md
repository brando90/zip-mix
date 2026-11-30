# Experiment 04 expt_v2 — Live Pretraining Ledger

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v2/results.md>

**Status:** RUNNING (`40/48` complete, `0` failed, `0` recovered; started 11-29-2026 20:28 PT)

**Last updated:** 11-29-2026 23:27 PT

Prospective 8-arm × 6-seed (`48`-cell) pretraining comparison on frozen `expt_v2/data/` (`5.29M`-parameter CausalLM, `8,388,608` final tokens per cell, dual evaluation on fresh non-overlapping `eval_window2.npz` and continuity `eval.npz`), executed on Apple Silicon Metal Performance Shaders (`mps`, `fp32`) using [`config_mps_fp32.json`](config_mps_fp32.json) with original [`config.json`](config.json) preserved untouched.

Progress at ~`178` minutes: `40/48` cells complete clean (`8/8` across Seeds `0–4`; `token_proportional_seed5` running at step `1536/2048`; ~`30 min` remaining; `3.4 GiB` run directory, `13 GiB` disk free).

## Phase status

| Phase | Status | Details |
|---|---|---|
| Data hashes & unit/MPS tests | DONE | 6/6 SHA-256 hashes match `data_manifest.json`; `17 passed` in `test_train.py` (including MPS end-to-end) |
| 48-cell pretraining matrix | IN PROGRESS | `40/48` complete (`8/8` Seeds `0–4`; Seed `5` in progress; `0` failures, `0` recoveries) |
| Paired analysis, figures & audited export | PENDING | Will run `analyze.py` and export compact audited receipts to `expt_v2/results/measured/` |

## Measured progress so far (`40/48` cells complete; Seeds `0–4` partial summary)

NLL in nats per next-token prediction; lower is better. Descriptive means across completed seeds only (remaining `8` cells of Seed `5` stay in the declared `48`-cell denominator; paired hypothesis tests and Holm p-values will run once all `6` seeds finish):

| Arm | Completed seeds | Fresh Target W2 mean NLL (`eval_window2.npz`) | Continuity Target W1 mean NLL (`eval.npz`) | Fresh Broad W2 mean NLL |
|---|---:|---:|---:|---:|
| `token_proportional` | 5/6 (`seed 5` running) | 5.20127 | 5.17665 | 4.91808 |
| `zipmix_static` | 5/6 | 5.19099 | 5.16050 | 4.91975 |
| `zipmix_domain_bin` | 5/6 | 4.81547 | 4.76567 | 5.15721 |
| `domain_matched_zipmix` | 5/6 | 4.81569 | 4.76010 | 5.15094 |
| `shuffled_domain_bin` | 5/6 | 5.23819 | 5.20615 | 4.92738 |
| `within_domain_conditional` | 5/6 | 5.16915 | 5.13691 | 4.91754 |
| `doremi` | 5/6 | 5.26548 | 5.24922 | 4.90156 |
| `doge` | 5/6 | 4.81652 | 4.75956 | 4.88593 |

**TLDR-end:** [zip-mix: exp04 expt_v2] 40/48 cells complete cleanly (Seeds 0–4 done, Seed 5 running, 0 failures); on Seeds 0–4, `zipmix_domain_bin` (4.81547 fresh target) matches `doge` (4.81652) and `domain_matched_zipmix` (4.81569), while `within_domain_conditional` (5.16915) leads `token_proportional` (5.20127).
