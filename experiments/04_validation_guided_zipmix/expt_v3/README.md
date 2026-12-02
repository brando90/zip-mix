# Experiment 04 Version 3 (`expt_v3`) — 12-Seed Confirmatory Replication

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v3/README.md>

**As of:** 12-01-2026

**TLDR:** Confirmatory `4 × 12 = 48`-run pretraining replication on fresh training seeds `6..17` (`d_model=256`, `4` layers, `8,388,608` final tokens/run, `cuda`/`bf16` on `skampere1`) testing a single pre-registered primary contrast: `within_domain_conditional` minus `token_proportional` on held-out `fresh_target` NLL (`eval_window2.npz`).

## Files

- [`PROTOCOL.md`](PROTOCOL.md) — pre-registered statistical procedure, single primary contrast (`m = 1`), 20,000-draw paired-seed bootstrap/sign-flip rules, `SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED` decision gate, compute budget, and finite-pool repeat disclosure.
- [`PREDICTIONS.md`](PREDICTIONS.md) — pre-registered point/interval predictions and `ml-research-practice.md` measurement contract written before any run.
- [`config.json`](config.json) — training configuration (`seeds = 6..17`, `device = "cuda"`, `precision = "bf16"`).
- [`train.py`](train.py) — entrypoint importing [`../expt_v2/train.py`](../expt_v2/train.py) without modifying `expt_v2`, rejecting seeds `0..5` at runtime, and binding both `expt_v3/train.py` and `expt_v2/train.py` SHA-256 digests in `frozen_config.json`.
- [`analyze.py`](analyze.py) — 20,000-draw paired-seed bootstrap/permutation analyzer, gate evaluator, and `ax.grid(True)` plot builder.
- [`test_train.py`](test_train.py) — deterministic CPU test suite.
- [`CKPT_expt_v3.md`](CKPT_expt_v3.md) and [`results.md`](results.md) — live checkpoint and results ledger.

## Verification and run commands

```bash
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
CUDA_VISIBLE_DEVICES="" python3 -m pytest -q experiments/04_validation_guided_zipmix/expt_v3/test_train.py
```
