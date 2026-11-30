# Experiment 04 expt_v2 — Live Pretraining Ledger

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v2/results.md>

**Status:** RUNNING (started 11-29-2026 20:28 PT)

**Last updated:** 11-29-2026 20:28 PT

Prospective 8-arm × 6-seed (`48`-cell) pretraining comparison on frozen `expt_v2/data/` (`5.29M`-parameter CausalLM, `8,388,608` final tokens per cell, dual evaluation on fresh non-overlapping `eval_window2.npz` and continuity `eval.npz`), executed on Apple Silicon Metal Performance Shaders (`mps`, `fp32`) using [`config_mps_fp32.json`](config_mps_fp32.json) with original [`config.json`](config.json) preserved untouched.

Predicted duration: **~80 mins (± 15 mins)** on local Apple Silicon MPS (`37.97 ms/step` final, `253.1 ms/step` DoGE proxy).

## Phase status

| Phase | Status | Details |
|---|---|---|
| Data hashes & unit/MPS tests | DONE | 6/6 SHA-256 hashes match `data_manifest.json`; `17 passed` in `test_train.py` (including MPS end-to-end) |
| 48-cell pretraining matrix | IN PROGRESS | `0/48` complete (`runs/mps_fp32_20261129`) |
| Paired analysis, figures & audited export | PENDING | Will run `analyze.py` and export compact audited receipts to `expt_v2/results/measured/` |

## Measured summary

Pending completion of training cells (`0/48` complete).

**TLDR-end:** [zip-mix: exp04 expt_v2] Launched 48-cell joint `(domain, compression_bin)` pretraining comparison (`config_mps_fp32.json`) on verified frozen `expt_v2/data/`; 17/17 tests passed, ~80 min ETA.
