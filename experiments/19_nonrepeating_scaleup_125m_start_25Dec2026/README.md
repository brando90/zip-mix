# Experiment 19: Non-Repeating 124M-Parameter Scale-Up

**Started:** 12-25-2026 (America/Los_Angeles)
**Compute:** Sherlock GPU (`sbatch`, 3 parallel GPU jobs, 1 per seed `200..202`).

## Purpose
Tests whether generic within-domain validation alignment persists and compression remains non-special at **124M parameters**, **512-token context**, **`250M` strictly non-repeating tokens per run (`0%` chunk repetition)**, and **`1,024` target / `2,048` broad held-out evaluation blocks** on `monology/pile-uncopyrighted`.

## Files
- [PREREG.md](PREREG.md): Frozen hypotheses, primary contrasts (S1–S5), and predictions.
- [prepare_nonrepeating.py](prepare_nonrepeating.py): Streams `monology/pile-uncopyrighted`, performs SHA-256 + 13-gram decontamination, builds a `1,000,000`-chunk (`512M`-token) pool + `64` dev + `1,024` target eval + `2,048` broad eval blocks, and precomputes matched 512-token `chunk_gzip_max`, `chunk_tfidf_centroid`, and `chunk_dsir` scores.
- [train_125m.py](train_125m.py): 124M GPT-2 CausalLM trainer with exact Efraimidis–Spirakis weighted sampling **without replacement** (`0%` chunk repetition asserted) and 30M DoGE proxy.
- [analyze.py](analyze.py): Paired seed + two-way (`seed × eval-block`) bootstrap 95% CIs over `1,024` target and `2,048` broad blocks.
- [test_exp19.py](test_exp19.py): Deterministic unit tests (non-repetition, decontamination, Efraimidis–Spirakis weighting, 124M param count).
