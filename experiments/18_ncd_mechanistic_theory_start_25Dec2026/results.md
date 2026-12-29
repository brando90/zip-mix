# Experiment 18 Results: Mechanistic & Theoretical Decomposition of Compression Alignment (12-25-2026)

**Status:** Complete (CPU-only deterministic analysis across all 3 frozen Pile targets: `pubmed`, `legal_patent`, `code_qa`; `n = 2,449` stratified chunks per target across all 10 domains and 7 compression-ratio bins B1–B7; all 64 development blocks per target; full-pool `n = 103,123` chunks for BPE TF-IDF, DSIR, and sub-domain concentration).

**Pre-registration:** Committed before running in `7f9348c` ([PREREG.md](PREREG.md)). Unit tests (`4/4` passing): [test_exp18.py](test_exp18.py). Full machine-readable receipt: [results/mechanistic_analysis.json](results/mechanistic_analysis.json).

## Frozen Verdicts

| Hypothesis | Pre-registered Rule | Outcome | Key Evidence |
|---|---|---|---|
| **T1 (Denominator-Bias Identity)** | max error `< 1e-12` AND partial Spearman `(1-NCD, C(d) \| I_C) < -0.50` on all 3 targets | **VERIFIED** (`3/3`) | max error `1.11e-16` on all 3 targets; partial Spearman = `−0.6590` (PubMed), `−0.7408` (Legal), `−0.7472` (Code) |
| **T2 (Huffman-only & Debiased Goldilocks)** | `Z_HUFFMAN_ONLY` positive B4–B5 − B6–B7 gap on `≥ 2/3` targets AND debiased `I_C/C(v)` reduces gap `≥ 50%` on `≥ 2/3` targets | **REFUTED** (`0/3`, `0/3`) | `Z_HUFFMAN_ONLY` gap is **negative** on all 3 targets (`−0.00204`, `−0.00561`, `−0.00329`), while full DEFLATE (`+0.00472`, `+0.00179`, `+0.00320`), `bz2`, and `lzma` are positive |
| **P4 (Centroid Sub-domain Concentration)** | On Legal, top-decile FreeLaw/USPTO enrichment ratio strictly larger for `bpe_tfidf_centroid` than both `bpe_tfidf_max` and `chunk_gzip_max` | **VERIFIED** | Legal enrichment ratio: **`6.90×`** (`bpe_tfidf_centroid`, `81.8%` FreeLaw / `18.2%` USPTO) vs **`2.69×`** (`bpe_tfidf_max`) and **`2.30×`** (`chunk_gzip_max`) |

## 1. Theorem 1 & DEFLATE Huffman vs. LZ77 Decomposition

For every compressor $C$ with compressed byte size $C(\cdot)$ and compression mutual information $I_C(d; v) = C(d) + C(v) - C(d \mathbin{\|} v)$,
$$1 - \mathrm{NCD}_C(d, v) = \frac{I_C(d; v)}{\max(C(d), C(v))}$$
holds algebraically to machine precision (`1.11e-16` across `2,449 × 64 = 156,736` pairs per target; `470,208` pairs total).

| Target | Mean $C(v)$ (bytes) | Frac $C(d) > \overline{C(v)}$ | Partial $\rho(1{-}\mathrm{NCD}, C(d) \mid I_C)$ | Median LZ77 frac of $I_C$ | Median Huffman frac ($1{-}\text{LZ77}$) | $\rho(\text{bz2}, \text{gzip})$ | $\rho(\text{lzma}, \text{gzip})$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| PubMed | 293.4 | 0.300 | **−0.6590** | 0.2833 | 0.7167 | 0.8397 | 0.8427 |
| Legal | 262.7 | 0.555 | **−0.7408** | 0.3528 | 0.6472 | 0.7412 | 0.7768 |
| Code | 249.1 | 0.628 | **−0.7472** | 0.3139 | 0.6861 | 0.6939 | 0.7717 |

**Mechanistic interpretation:**
1. **Roughly two-thirds (`65%–72%`) of DEFLATE's compression savings `I_C(d; v)` comes from shared single-byte Huffman alphabet frequencies (`Z_HUFFMAN_ONLY`), not substring/n-gram matching (`28%–35%` LZ77).**
2. **Controlling for shared information `I_C(d; v)`, candidate compressed length `C(d)` strongly depresses `1 - NCD`** (`partial ρ = −0.66 to −0.75`), proving that the `max(C(d), C(v))` denominator injects a large compressibility nuisance term.
3. **Why T2 was refuted (and what it reveals):** On equal-token 128-token chunks, `Z_HUFFMAN_ONLY` yields a *negative* B4–B5 − B6–B7 gap (`−0.0020` to `−0.0056`), while full DEFLATE (`+0.0018` to `+0.0047`), `bz2` (`+0.0020` to `+0.0111`), and `lzma` (`+0.0018` to `+0.0027`) all yield small positive gaps. Thus the small B4–B5 > B6–B7 slope on equal-token chunks is driven by **dictionary/LZ77 substring reuse on prose-like text** rather than pure byte-frequency Huffman coding, and is shared across compressor families (`bz2`/`lzma` rank-correlate `0.69–0.84` with `gzip`).

## 2. Granularity Confound & Within-Domain Scorer Rank Correlations

Median within-domain Spearman $\rho$ with matched 128-token **`chunk_gzip_max`** (across all 10 Pile domains):

| Target | `doc_gzip_max` (1,024-B prefix) | `chunk_gzip_mean` | `huf_only_max` | `mi_gzip_max` ($I_C$) | `debiased_max` ($I_C/C(v)$) | `char_tfidf_max` | `bpe_tfidf_centroid` | `bpe_tfidf_max` | `dsir_ngram` | `cx_deflate` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PubMed | **0.3214** | 0.7819 | 0.3693 | 0.7788 | 0.8029 | 0.4771 | 0.2806 | 0.1645 | 0.1876 | +0.3867 |
| Legal | **0.2322** | 0.6715 | 0.4055 | 0.5433 | 0.7279 | 0.3860 | 0.1978 | 0.2567 | 0.2162 | −0.0864 |
| Code | **0.1387** | 0.7125 | 0.3358 | 0.2413 | 0.5231 | −0.0278 | 0.1667 | 0.2696 | 0.2607 | −0.4713 |

**Critical diagnostic finding:** The 1,024-byte parent-document prefix score (`doc_gzip_max`) used in Experiments 09–16 has only **`0.14–0.32` within-domain rank correlation** with the exact 128-token chunk gzip score (`chunk_gzip_max`). This directly motivates Experiment 17's matched-granularity training factorial.

## 3. Sub-Domain Concentration Mechanism (P4 Verified)

Top-decile (`≥ 90th` percentile within target domains) sub-domain share and enrichment ratio (base shares: Legal = `39.5%` FreeLaw / `60.5%` USPTO; Code = `34.9%` Github / `65.1%` StackExchange; PubMed = `45.4%` Abstracts / `54.6%` Central):

| Target | Scorer | Top-10% Share (Sub-domain 1 / Sub-domain 2) | Enrichment Ratio |
|---|---|---|---:|
| Legal (`FreeLaw / USPTO`) | `bpe_tfidf_centroid` | **81.8% / 18.2%** | **6.90×** |
| Legal (`FreeLaw / USPTO`) | `bpe_tfidf_max` | 63.7% / 36.3% | 2.69× |
| Legal (`FreeLaw / USPTO`) | `dsir_ngram` | 60.6% / 39.4% | 2.36× |
| Legal (`FreeLaw / USPTO`) | `chunk_gzip_max` | 60.0% / 40.0% | 2.30× |
| Legal (`FreeLaw / USPTO`) | `doc_gzip_max` | 52.6% / 47.4% | 1.70× |
| Code (`Github / StackExchange`) | `bpe_tfidf_centroid` | 31.1% / 68.9% | 1.19× |
| Code (`Github / StackExchange`) | `bpe_tfidf_max` | 68.5% / 31.5% | 4.04× |
| Code (`Github / StackExchange`) | `chunk_gzip_max` | 60.0% / 40.0% | 2.79× |
| PubMed (`Abstracts / Central`) | `bpe_tfidf_centroid` | 28.5% / 71.5% | 2.09× |
| PubMed (`Abstracts / Central`) | `chunk_gzip_max` | 57.8% / 42.2% | 1.64× |

This quantitatively explains the Exp 11/16 legal split: single-centroid TF-IDF concentrates `81.8%` of its top decile on FreeLaw (`6.90×` enrichment over USPTO), whereas switching the exact same TF-IDF features to `max` pooling cuts the imbalance by `2.6×` (to `2.69×`), matching `chunk_gzip_max` (`2.30×`). Note that on Code, `bpe_tfidf_max` increases sub-domain concentration (`4.04×` vs `1.19×` for centroid), and `chunk_gzip_max` concentration is measured on the 2,449-chunk stratified sample while BPE TF-IDF/DSIR/doc-prefix use the full 103,123-chunk pool.

## 4. Addendum (12-26-2026): Mean vs. Median Huffman Share & Zlib Framing/Header Null Control

Following adversarial audit, we record both the mean (`mean_huffman_fraction_of_ic`: `0.5805` PubMed, `0.4148` Legal, `0.5125` Code) and median (`1 - median_lz77_fraction_of_ic`: `0.7167`, `0.6472`, `0.6861`) shares alongside a dedicated CPU null control ([run_framing_control.py](run_framing_control.py), [results/framing_null_control.json](results/framing_null_control.json), `n = 500` pairs/target) comparing `zlib` (`wbits=15`) vs. raw DEFLATE (`wbits=-15`) on real 128-token chunk pairs (~440 B), byte-shuffled pairs, and i.i.d. uniform-ASCII pairs (zero mutual information):

| Target | Real `wbits=15` $I_C$ Def / Huf (B) | i.i.d. Null `wbits=15` $I_C$ Def / Huf (B) | Raw DEFLATE (`wbits=-15`) Excess Def / Huf above i.i.d. Null (B) |
|---|---:|---:|---:|
| PubMed | 37.58 / 26.56 | 27.41 / 28.22 | **+10.17** / −1.66 |
| Legal | 36.01 / 24.70 | 27.39 / 28.16 | **+8.62** / −3.46 |
| Code | 30.73 / 19.28 | 27.71 / 28.66 | **+3.02** / −9.38 |

**Corrected interpretation:** On ~440-byte chunks, `~27–28 B` of raw `zlib` `I_C` (`6 B` zlib header+Adler-32 plus `~21–22 B` dynamic Huffman tree-header amortization) occurs even on zero-MI i.i.d. random ASCII pairs. Consequently, the raw `Z_HUFFMAN_ONLY` fraction (`41.5–58.1%` mean; `64.7–71.7%` median) reflects **framing and Huffman-tree amortization** rather than genuine shared byte-frequency mutual information, while the entire net excess savings above the i.i.d. null (`+3.02` to `+10.17 B`) comes from LZ77 substring matching. Additionally, within-domain `chunk_gzip_max` rank-correlates more weakly with BPE TF-IDF max (`0.16–0.27`) than with `Z_HUFFMAN_ONLY` (`0.34–0.41`), failing pre-registered prediction P3, and `bz2`/`lzma` correlations were computed on a 600-chunk subsample.

## 5. Addendum (12-28-2026): Controlled Single-Threaded OS CPU Timing Microbenchmark (`compressobj.copy()` State Caching)

To directly test whether naive per-pair `zlib` scoring or `wall × 32` decode/dispatch inclusion inflated gzip's CPU cost ratio (Round-3 QA P0-3), [`run_timing_microbench.py`](run_timing_microbench.py) measures true single-process OS CPU seconds (`resource.getrusage(RUSAGE_SELF)` `utime + stime`, `OMP_NUM_THREADS=1`, decode timed separately and excluded from scoring ratios) on 10,000 lexical / 2,000 gzip 128-token PubMed chunks (mean `445.7` B, 64 dev blocks; receipt: [`results/cpu_timing_microbench_128tok.json`](results/cpu_timing_microbench_128tok.json)):

| Scorer (`OMP_NUM_THREADS=1`, pure OS CPU, decode excluded) | OS CPU s / 10k chunks | Ratio vs. DSIR | Ratio vs. TF-IDF | Max `|Δ|` vs. Naive |
|---|---:|---:|---:|---:|
| `decode_only` (token IDs → UTF-8 bytes, separate) | 0.199 s | — | — | — |
| `dsir_collisionfree` (`8,192` uni + `131,072` bi) | **0.023 s** | **`1.0×`** | — | — |
| `tfidf_max_and_cent` (sparse CSR max + centroid) | 0.170 s | `7.4×` | **`1.0×`** | — |
| `gzip_naive_pure` (`compress(xb + yb)` × 64) | 18.167 s | **`789.0×`** | **`107.2×`** | `0.0` |
| `gzip_state_cached_pure` (`zlib.compressobj.copy()` × 64) | 22.280 s | **`967.6×`** | **`131.4×`** | **`0.0`** |

**Key systems finding:** Even after completely excluding token decoding and pinning all BLAS/OpenMP threads to `1`, naive `zlib` costs **`789.0×` more pure OS CPU seconds than collision-free DSIR** (and `107.2×` more than sparse TF-IDF). Furthermore, `zlib.compressobj.copy()` state caching is **`0.82×` SLOWER** (`22.280 s` vs. `18.167 s` per 10k chunks, `967.6×` slower than DSIR, bit-for-bit identical `max_abs_diff = 0.0`) because cloning zlib's ~260 KB internal sliding-window + hash-table struct 64 times per chunk exceeds the cost of re-compressing 445 bytes.

### 5b. 512-Token GPT-2 Linux x86\_64 OS CPU Microbenchmark (`12-28-2026` / `12-29-2026` Harvest)

To verify whether longer 512-token chunks (`seq_len = 512`, mean `1,842.1` B, GPT-2 `vocab_size = 50,257`) on dedicated Linux `x86_64` hardware (`1.000×` CPU-to-wall ratio: `6.6441 s` OS CPU vs. `6.6445 s` wall) make `zlib.compressobj.copy()` competitive with lexical scoring, [`results/cpu_timing_microbench_512tok.json`](results/cpu_timing_microbench_512tok.json) (`n = 10,000` lexical / `1,000` gzip Exp. 21 PubMed chunks against 64 dev blocks, `OMP_NUM_THREADS=1`, decode excluded) establishes:

| Scorer (`OMP_NUM_THREADS=1`, Linux `x86_64`, 512-tok GPT-2, decode excluded) | OS CPU s / 10k chunks | Ratio vs. DSIR | Ratio vs. TF-IDF | Max `|Δ|` vs. Naive |
|---|---:|---:|---:|---:|
| `decode_only` (token IDs → UTF-8 bytes, separate) | 1.433 s | — | — | — |
| `dsir_collisionfree` (`50,257` uni + `131,072` bi) | **0.245 s** | **`1.0×`** | — | — |
| `tfidf_max_and_cent` (sparse CSR max + centroid) | 0.744 s | `3.0×` | **`1.0×`** | — |
| `gzip_naive_pure` (`compress(xb + yb)` × 64) | 66.441 s | **`271.4×`** | **`89.4×`** | `0.0` |
| `gzip_state_cached_pure` (`zlib.compressobj.copy()` × 64) | 57.446 s | **`234.7×`** | **`77.3×`** | **`0.0`** |

On 1,842-byte 512-token chunks, `zlib.compressobj.copy()` yields a modest **`1.16×` speedup** over naive per-pair compression (`66.441 s → 57.446 s` per 10k chunks, `max_abs_diff = 0.0`), yet **state-cached `zlib` still costs `234.7×` more pure single-threaded OS CPU time than collision-free DSIR (`271.4×` naive) and `77.3×` more than sparse TF-IDF (`89.4×` naive)**.

**TLDR-end:** [zip-mix: Exp 18 mechanistic & OS CPU microbenchmark] Verified Proposition 1 (`1.11e-16`), `zlib` framing null (`27.4–27.7 B` zero-MI baseline), and single-threaded `OMP=1` `getrusage` microbenchmarks proving naive/state-cached `zlib` costs `789.0×`/`967.6×` (128-tok) and `271.4×`/`234.7×` (512-tok `x86_64`) more pure OS CPU time than collision-free DSIR.
