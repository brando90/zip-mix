# Experiment 04 expt_v2 — Live Pretraining Ledger

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v2/results.md>

**Status:** RUNNING (`9/48` complete, `0` failed, `0` recovered; started 11-29-2026 20:28 PT)

**Last updated:** 11-29-2026 21:10 PT

Prospective 8-arm × 6-seed (`48`-cell) pretraining comparison on frozen `expt_v2/data/` (`5.29M`-parameter CausalLM, `8,388,608` final tokens per cell, dual evaluation on fresh non-overlapping `eval_window2.npz` and continuity `eval.npz`), executed on Apple Silicon Metal Performance Shaders (`mps`, `fp32`) using [`config_mps_fp32.json`](config_mps_fp32.json) with original [`config.json`](config.json) preserved untouched.

Observed throughput on first `9` cells: `~35.8 min` per 8-arm seed (`4.47 min/cell` avg; ~`3.5 hrs` total, ~`2.9 hrs` remaining).

## Phase status

| Phase | Status | Details |
|---|---|---|
| Data hashes & unit/MPS tests | DONE | 6/6 SHA-256 hashes match `data_manifest.json`; `17 passed` in `test_train.py` (including MPS end-to-end) |
| 48-cell pretraining matrix | IN PROGRESS | `9/48` complete (`8/8` seed `0` + `1/8` seed `1`; `zipmix_static_seed1` running; `0` failures, `0` recoveries) |
| Paired analysis, figures & audited export | PENDING | Will run `analyze.py` and export compact audited receipts to `expt_v2/results/measured/` |

## Measured progress so far (`9/48` cells complete; Seed `0` complete `8/8`, Seed `1` `1/8`)

NLL in nats per next-token prediction; lower is better. Seed `0` complete (`8/8`):

| Arm (Seed 0) | Fresh Target W2 NLL (`eval_window2.npz`) | Continuity Target W1 NLL (`eval.npz`) | Fresh Broad W2 NLL | Wall seconds |
|---|---:|---:|---:|---:|
| `token_proportional` | 5.21258 | 5.19264 | 4.92260 | 158.2 |
| `zipmix_static` | 5.19124 | 5.15608 | 4.91963 | 212.0 |
| `zipmix_domain_bin` | 4.81514 | 4.76790 | 5.15084 | 218.7 |
| `domain_matched_zipmix` | 4.80455 | 4.75600 | 5.14312 | 227.8 |
| `shuffled_domain_bin` | 4.98270 | 4.93317 | 4.91264 | 256.7 |
| `within_domain_conditional` | 5.17024 | 5.14091 | 4.91579 | 266.1 |
| `doremi` | 5.25029 | 5.24082 | 4.89789 | 381.5 |
| `doge` | 4.80908 | 4.75242 | 4.88701 | 423.6 |

Seed `1` started: `token_proportional_seed1` (`fresh_target=5.18158`, `target=5.16506`, `fresh_broad=4.91987`, `270.6s`). Remaining `39` cells stay in the declared `48`-cell denominator.

**TLDR-end:** [zip-mix: exp04 expt_v2] 9/48 cells complete cleanly (Seed 0 complete 8/8, 0 failures); on Seed 0, `zipmix_domain_bin` (4.81514 fresh target) closes the ~0.40-nat gap to `doge` (4.80908), matching `domain_matched_zipmix` (4.80455).
