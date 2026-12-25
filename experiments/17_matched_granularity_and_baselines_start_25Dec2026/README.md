# Experiment 17: Matched-Granularity, Matched-Aggregation Factorial & Modern Baselines

**Started:** 12-25-2026 (America/Los_Angeles)
**Compute:** Sherlock GPU (`sbatch`, 1 GPU per target: `pubmed`, `legal_patent`, `code_qa`).

## Purpose
Eliminates the granularity (1,024-byte document prefix vs 128-token chunk) and aggregation (max vs centroid) confounds between Zip-Mix and TF-IDF, and benchmarks matched chunk-level `gzip` against `zstd`, denominator-free compression mutual information (`I_C`), matched `TF-IDF max`, `TF-IDF centroid`, `DSIR` (hashed 1+2-gram importance resampling), and dense neural embeddings (`BAAI/bge-small-en-v1.5`) across all three Pile targets (`240` runs, fresh seeds `106..113`).

## Files
- [PREREG.md](PREREG.md): Frozen hypotheses, primary contrast family (M1–M7), and predictions.
- [prepare_scores.py](prepare_scores.py): Deterministic chunk-level scorer computing all 8 matched chunk scores + checksums + Spearman diagnostics.
- [train.py](train.py): Multi-arm trainer wrapping `expt_v2/train.py` with strictly fresh seeds `>= 106`.
- [analyze.py](analyze.py): Paired seed-bootstrap, Holm-Bonferroni sign tests, two-way (`seed × eval-block`) CIs, and per-subdomain breakdowns.
- [config.json](config.json): Frozen training configuration.
- [test_exp17.py](test_exp17.py): Deterministic unit tests.
- [results.md](results.md): Audited results (written after completion).
