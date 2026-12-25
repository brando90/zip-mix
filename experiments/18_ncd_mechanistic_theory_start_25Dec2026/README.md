# Experiment 18: Mechanistic & Theoretical Decomposition of Compression Alignment

**Started:** 12-25-2026 (America/Los_Angeles)
**Type:** CPU-only formal theory verification + mechanistic diagnostic study (zero training).

## Purpose
Explains *why* gzip normalized compression distance (`1 - NCD`) fails to outperform lexical TF-IDF (Exps 09, 11, 13, 15, 16), *why* the apparent mid-CR "Goldilocks" edge (B4–B5 > B6–B7) appears without target specificity (Exps 02, 10), and *why* centroid TF-IDF vs max-pooled Zip-Mix split on Legal (`FreeLaw` vs `USPTO`).

## Files
- [PREREG.md](PREREG.md): Frozen hypotheses, predictions, and decision rules (committed before running).
- [analyze_mechanistic.py](analyze_mechanistic.py): Deterministic CPU script implementing Theorem 1 identity checks, DEFLATE `Z_HUFFMAN_ONLY` vs LZ77 decomposition, denominator-debiased `I_C / C(v)`, multi-compressor (`zlib`, `bz2`, `lzma`) & lexical (`char n-gram TF-IDF`, `BPE TF-IDF max/centroid`, `DSIR`) rank correlations, and FreeLaw/USPTO concentration analysis.
- [test_exp18.py](test_exp18.py): Deterministic unit tests for all mathematical identities and scorers.
- [results.md](results.md): Verified results and receipts (written after running).

## Run
```bash
python -m pytest -q experiments/18_ncd_mechanistic_theory_start_25Dec2026/test_exp18.py
python3 experiments/18_ncd_mechanistic_theory_start_25Dec2026/analyze_mechanistic.py \
  --pubmed-dir <pubmed_data_dir> \
  --legal-dir <legal_data_dir> \
  --code-dir <code_data_dir> \
  --out experiments/18_ncd_mechanistic_theory_start_25Dec2026/results
```
