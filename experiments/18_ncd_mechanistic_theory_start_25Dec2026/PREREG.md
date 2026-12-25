# Experiment 18 Pre-Registration: Mechanistic & Theoretical Decomposition of Compression Alignment (12-25-2026)

**Committed before running `analyze_mechanistic.py` on any target corpus.**

## 1. Scientific Questions
Experiments 02, 09, 10, 11, 13, 15, and 16 established empirically that:
1. Gzip normalized compression distance (`1 - NCD`) does not outperform a simple TF-IDF cosine scorer in aggregate target NLL.
2. The apparent mid-compression-ratio ("Goldilocks", B4–B5 vs B6–B7) edge is largely reproduced by untargeted web text (median 52% across 54 draws; 107% under Zip-Max) and lacks a consistent interior peak.
3. On the two-domain legal target (FreeLaw + USPTO), centroid TF-IDF wins strongly on FreeLaw (+0.089 to +0.099 nats/token) while max-pooled Zip-Mix wins on USPTO (-0.029 to -0.041 nats/token).

Experiment 18 tests three formal mechanistic hypotheses that explain **why** these three empirical phenomena occur:

### Hypothesis T1 (Exact Algebraic Denominator-Bias Identity)
For any compressor $C$ with compressed byte length $C(\cdot)$ and mutual information (compression savings) $I_C(d; v) = C(d) + C(v) - C(d \mathbin{\|} v)$,
$$1 - \mathrm{NCD}_C(d, v) = \frac{I_C(d; v)}{\max(C(d), C(v))}$$
holds identically. Consequently, for fixed target block compressed size $C(v)$:
- Whenever $C(d) > C(v)$ (high compression-ratio bins B6–B7), the denominator grows linearly with $C(d)$, mechanically penalizing incompressible documents even at identical shared information $I_C(d; v)$.
- Replacing `1 - NCD` with denominator-debiased $I_C(d; v) / C(v)$ removes or reverses this mechanical B4–B5 > B6–B7 drop.

### Hypothesis T2 (DEFLATE Huffman vs. LZ77 Decomposition)
In gzip/DEFLATE, `I_gzip(d; v)` decomposes into:
1. **Byte-frequency / Huffman coding savings** (`zlib.Z_HUFFMAN_ONLY`, zero substring/n-gram matching), and
2. **Exact byte-substring / LZ77 back-reference savings** (`I_deflate - I_huffman_only`).

**Predictions (frozen before running):**
- **P1:** Theorem 1 holds to `< 1e-12` max absolute error across all evaluated `(d, v)` pairs on all three targets (PubMed, Legal, Code).
- **P2:** On equal-token 128-token chunks, `Z_HUFFMAN_ONLY` `1 - NCD` (zero substring matching!) + the `1 / max(C(d), C(v))` denominator reproduces a substantial positive B4–B5 > B6–B7 gap, whereas denominator-debiased `I_C(d; v) / C(v)` substantially reduces or reverses the B4–B5 > B6–B7 gap across targets.
- **P3:** Within each domain, chunk-level `1 - NCD_gzip (max)` correlates more strongly with character n-gram TF-IDF (`n=3..5`) and BPE-token TF-IDF `max` than with `Z_HUFFMAN_ONLY` alone, and its residual variance relative to lexical TF-IDF is strongly explained by candidate compressed length `C(d)` (negative partial correlation with `C(d)`).
- **P4 (Sub-domain Concentration Mechanism):** For a two-subdomain target (`FreeLaw + USPTO` or `Github + StackExchange`), single-centroid pooling (`tfidf_centroid`) concentrates high scores disproportionately on the higher-token-norm / higher-overlap sub-domain (FreeLaw), whereas `max` pooling (`tfidf_max` and `gzip_max`) yields more balanced coverage across both sub-domains (measured by the top-decile sub-domain share ratio and per-subdomain score separation).

## 2. Data & Scope
- Frozen 10-domain Pile chunks (`train.npz`, `dev.npz`, `tokenizer.json`) from `experiments/04_validation_guided_zipmix/expt_v2/data/` (PubMed) and `experiments/11_second_targets_replication_start_13Dec2026/data/` (`legal_patent`, `code_qa`).
- Deterministic stratified sample of chunks (all 64 dev blocks per target; deterministic seeded sample of 5,000 training chunks across all 10 domains and all 7 CR bins B1–B7, plus all target-domain chunks for sub-domain analysis) so the full multi-compressor (`zlib` default, `zlib` `Z_HUFFMAN_ONLY`, `bz2`, `lzma`), lexical (`char 3-5gram TF-IDF max/centroid`, `BPE TF-IDF max/centroid`, `DSIR 1+2gram`), and denominator-debiased (`I_C / C(v)`) audit runs reproducibly on CPU in minutes.
- Zero model training; CPU-only deterministic analysis.

## 3. Decision Rules
- **T1 verified:** max |`(1 - NCD) - I_C / max(C(d), C(v))`| < `1e-12` AND partial Spearman correlation of `1 - NCD` with `C(d)` given `I_C` is `< -0.50` on all 3 targets.
- **T2 verified:** `Z_HUFFMAN_ONLY` `1 - NCD` produces a positive B4–B5 − B6–B7 gap on at least 2/3 targets AND denominator-debiased `I_C / C(v)` reduces the B4–B5 − B6–B7 gap by at least 50% (or reverses its sign) on at least 2/3 targets.
- **P4 verified:** On Legal (`FreeLaw + USPTO`), the ratio of top-decile FreeLaw share to USPTO share is strictly more extreme for `bpe_tfidf_centroid` than for both `bpe_tfidf_max` and `chunk_gzip_max`.
