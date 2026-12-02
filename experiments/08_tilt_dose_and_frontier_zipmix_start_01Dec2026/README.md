# Experiment 08 (`08_tilt_dose_and_frontier_zipmix_start_01Dec2026`) — Within-Stratum Rank-Tilt Dose-Response & Target-vs-Broad Tradeoff Frontier

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/README.md>

**As of:** 12-01-2026

**TLDR:** `12` variants × `8` fresh seeds (`18..25`, `96` runs, `4`-layer `d_model=256` `CausalLM`, `8,388,608` final tokens/run, `cuda`/`bf16` on `skampere1`) testing (Q8a) within-stratum rank-tilt dose-response (`1x, 2x, 4x, 8x, 16x` + `4x_shuffled` control) at fixed `(domain, compression_bin)` exposure, and (Q8b) convex interpolation $\lambda \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$ between `zipmix_domain_bin` and `token_proportional` (plus `mix_db_050_tilt4x`) next to compact `doge`.

## Files

- [`PROTOCOL.md`](PROTOCOL.md) — frozen scientific questions (`Q8a`, `Q8b`), 12-variant definitions, 20,000-draw seed-bootstrap/permutation inference, `SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED` decision rules, and finite-pool repeat disclosure.
- [`PREDICTIONS.md`](PREDICTIONS.md) — pre-registered point and interval predictions written before any measured run.
- [`config.json`](config.json) — frozen training configuration (`12` variants × `8` seeds `18..25`).
- [`train.py`](train.py) — trainer extending [`../04_validation_guided_zipmix/expt_v2/train.py`](../04_validation_guided_zipmix/expt_v2/train.py).
- [`analyze.py`](analyze.py) — analyzer computing Q8a/Q8b gates, 20,000-draw seed-bootstrap CIs, Holm p-values, and `ax.grid(True)` frontier plots.
- [`test_exp08.py`](test_exp08.py) — deterministic CPU test suite (`23` tests).
- [`CKPT_exp08.md`](CKPT_exp08.md) and [`results.md`](results.md) — live checkpoint and results ledger.

## Deterministic verification

```bash
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
CUDA_VISIBLE_DEVICES="" python3 -m pytest -q experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/test_exp08.py
```
