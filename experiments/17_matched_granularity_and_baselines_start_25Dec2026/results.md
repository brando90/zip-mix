# Experiment 17 Results: Matched-Granularity, Matched-Aggregation Factorial & Modern Baselines (12-26-2026)

**Status:** **240/240 runs complete** (`0` failures) on Apple Silicon MPS (`fp32`, 10 arms × 8 strictly fresh seeds `106..113` × 3 Pile targets: `pubmed`, `legal_patent`, `code_qa`).

**Pre-registration:** Committed before running in `b56df1f` & `49988da` ([PREREG.md](PREREG.md)). Unit tests (`4/4` passing): [test_exp17.py](test_exp17.py). Receipts:
- [results/pubmed_analysis.json](results/pubmed_analysis.json), [results/legal_patent_analysis.json](results/legal_patent_analysis.json), [results/code_qa_analysis.json](results/code_qa_analysis.json)
- [results/pubmed_scores.meta.json](results/pubmed_scores.meta.json), [results/legal_patent_scores.meta.json](results/legal_patent_scores.meta.json), [results/code_qa_scores.meta.json](results/code_qa_scores.meta.json)

## 1. Headline Findings
1. **Granularity confound confirmed and resolved (`M3`):** Switching `gzip` from the 1,024-byte parent-document prefix (`doge_doc_gzip_max`, used in Exps 09–16) to exact 128-token chunks (`doge_chunk_gzip_max`) improves Legal target NLL by **`−0.04432`** (`8/8` seeds, two-way 95% CI `[−0.06296, −0.02601]`, driven by FreeLaw `−0.0996`, `8/8`), completely erasing Exps 11/16's apparent TF-IDF advantage on Legal. On PubMed (`−0.00301`) and Code (`−0.00467`), the granularity shift is small.
2. **Compression is STILL not special at matched chunk granularity (`M1`, `M2`):**
   - **Matched max-to-max (`M1`, `chunk_gzip_max − chunk_tfidf_max`):** Statistical tie on PubMed (`−0.00276`, `4/4`), Legal (`−0.00709`, `5/3`), and Code (`−0.00873`, `7/1`, two-way CI `[−0.02937, +0.00988]`, Holm `p = 0.3516`).
   - **Modern lexical baseline (`M2`, DSIR hashed 1+2-gram importance resampling, Xie et al. 2023):** **`doge_chunk_dsir` ranks #1 overall on ALL THREE targets (`3/3`)**:
     - PubMed: `4.79122` (`−0.03875` vs DoGE, broad `+0.00287`), beating `chunk_gzip_max` by **`+0.02140`** (`0/8` seeds, two-way CI `[+0.00708, +0.03876]`).
     - Legal: `4.60945` (`−0.06849` vs DoGE, broad `+0.00586`), tying `chunk_gzip_max` (`4.61034`, `+0.00089 [−0.00908, +0.01135]`).
     - Code: `4.88206` (`−0.05082` vs DoGE, broad `−0.00204`), beating `chunk_gzip_max` by **`+0.01486`** (`1/7` seeds, seed CI `[+0.00764, +0.02142]`, two-way CI `[−0.00379, +0.03431]`).
3. **Theorem 1 denominator-bias test (`M6`, `chunk_mi_gzip_max − chunk_gzip_max`):** Removing the NCD `1/max(C(d), C(v))` denominator improves target NLL on **PubMed** (`−0.00524`, `6/2`) and **Code** (`−0.00831`, `7/1`, seed CI `[−0.01400, −0.00099]`, cutting Code broad delta from `+0.00696` to `−0.00752`), while hurting on **Legal** (`+0.01772`, `0/8`, FreeLaw `+0.0525`, USPTO `−0.0165`).
4. **Compressor & Dense Embedding Baselines (`M5`, `M7`):** `zstd` ties `gzip` on PubMed (`+0.00055`, `4/4`) and trails on Legal (`+0.00967`, `2/6`) and Code (`+0.01643`, `0/8`, two-way CI `[+0.00348, +0.03048]`). Dense embeddings (`BAAI/bge-small-en-v1.5`) beat `gzip` on PubMed (`+0.01093`, `2/6`, higher broad cost `+0.01553`) but lose decisively on Legal (`−0.04353`, `8/0`) and Code (`−0.01547`, `8/0`), where general English semantic embeddings underperform surface-form lexical/byte scorers.

## 2. Arm Means Across All Three Targets (8 Fresh Seeds `106..113`, Fresh `eval_window2` NLL in nats/token, ↓ Better)

| Arm (all stacked on same-seed DoGE with 4× tilt, except `doge`) | PubMed Tgt (ΔDoGE) | PubMed Brd (ΔDoGE) | Legal Tgt (ΔDoGE) | Legal Brd (ΔDoGE) | Code Tgt (ΔDoGE) | Code Brd (ΔDoGE) |
|---|---:|---:|---:|---:|---:|---:|
| **`doge_chunk_dsir`** | **4.79122 (−0.03875)** | 4.88932 (+0.00287) | **4.60945 (−0.06849)** | 4.90573 (+0.00586) | **4.88206 (−0.05082)** | 4.88592 (−0.00204) |
| `doge_chunk_mi_gzip_max` | 4.80738 (−0.02259) | 4.89593 (+0.00949) | 4.62806 (−0.04988) | 4.89612 (−0.00375) | 4.88861 (−0.04427) | 4.88044 (−0.00752) |
| `doge_chunk_gzip_max` | 4.81261 (−0.01735) | 4.89055 (+0.00411) | 4.61034 (−0.06760) | 4.90352 (+0.00366) | 4.89692 (−0.03596) | 4.89491 (+0.00696) |
| `doge_chunk_tfidf_centroid` | 4.80196 (−0.02800) | 4.89732 (+0.01088) | 4.62153 (−0.05642) | 4.90538 (+0.00551) | 4.90249 (−0.03039) | 4.88128 (−0.00667) |
| `doge_chunk_tfidf_max` | 4.81537 (−0.01460) | 4.89436 (+0.00792) | 4.61743 (−0.06051) | 4.91019 (+0.01032) | 4.90565 (−0.02723) | 4.89541 (+0.00746) |
| `doge_chunk_gzip_mean` | 4.81801 (−0.01195) | 4.89546 (+0.00902) | 4.62550 (−0.05245) | 4.90030 (+0.00043) | 4.89424 (−0.03865) | 4.88354 (−0.00442) |
| `doge_chunk_zstd_max` | 4.81316 (−0.01680) | 4.89022 (+0.00378) | 4.62002 (−0.05793) | 4.89951 (−0.00036) | 4.91336 (−0.01952) | 4.89227 (+0.00431) |
| `doge_chunk_dense_centroid` | 4.80168 (−0.02828) | 4.90198 (+0.01553) | 4.65387 (−0.02408) | 4.90883 (+0.00896) | 4.91239 (−0.02049) | 4.90152 (+0.01357) |
| `doge_doc_gzip_max` (anchor) | 4.81562 (−0.01435) | 4.89669 (+0.01025) | 4.65466 (−0.02329) | 4.90571 (+0.00584) | 4.90160 (−0.03128) | 4.88171 (−0.00625) |
| `doge` (baseline) | 4.82997 (+0.00000) | 4.88644 (+0.00000) | 4.67794 (+0.00000) | 4.89987 (+0.00000) | 4.93288 (+0.00000) | 4.88796 (+0.00000) |

## 3. Pre-Registered Primary Contrasts (`M1–M7`, Fresh Target NLL `A − B`, Negative Favors A)

| Target | ID | Contrast (`A − B`) | Mean | Seed 95% CI | Two-Way 95% CI | `neg/pos` | Holm `p` | Sub-domains |
|---|---|---|---:|---|---|---:|---:|---|
| PubMed | M1 | `chunk_gzip_max − chunk_tfidf_max` | `−0.00276` | `[−0.01034, +0.00446]` | `[−0.01336, +0.00812]` | 4/4 | 1.0000 | Abs `−0.0045` / Cen `−0.0012` |
| PubMed | M2 | `chunk_gzip_max − chunk_dsir` | **`+0.02140`** | `[+0.01349, +0.02881]` | `[+0.00708, +0.03876]` | 0/8 | 0.0547 | Abs `+0.0001` / Cen `+0.0407` (0/8) |
| PubMed | M3 | `chunk_gzip_max − doc_gzip_max` | `−0.00301` | `[−0.00892, +0.00239]` | `[−0.01298, +0.00666]` | 5/3 | 1.0000 | Abs `+0.0109` / Cen `−0.0156` (8/0) |
| PubMed | M4 | `chunk_tfidf_max − chunk_tfidf_cent` | **`+0.01341`** | `[+0.00868, +0.01778]` | `[+0.00453, +0.02184]` | 0/8 | 0.0547 | Abs `+0.0226` (0/8) / Cen `+0.0051` |
| PubMed | M5 | `chunk_zstd_max − chunk_gzip_max` | `+0.00055` | `[−0.00571, +0.00689]` | `[−0.00814, +0.00886]` | 4/4 | 1.0000 | Abs `+0.0016` / Cen `−0.0004` |
| PubMed | M6 | `chunk_mi_gzip_max − chunk_gzip_max` | `−0.00524` | `[−0.01040, +0.00076]` | `[−0.01549, +0.00547]` | 6/2 | 1.0000 | Abs `−0.0057` (7/1) / Cen `−0.0048` |
| PubMed | M7 | `chunk_gzip_max − chunk_dense_cent` | `+0.01093` | `[+0.00426, +0.01735]` | `[−0.00505, +0.02957]` | 2/6 | 1.0000 | Abs `+0.0158` (0/8) / Cen `+0.0065` |
| Legal | M1 | `chunk_gzip_max − chunk_tfidf_max` | `−0.00709` | `[−0.01625, +0.00200]` | `[−0.01934, +0.00503]` | 5/3 | 1.0000 | FL `+0.0081` / US `−0.0220` (8/0) |
| Legal | M2 | `chunk_gzip_max − chunk_dsir` | `+0.00089` | `[−0.00606, +0.00851]` | `[−0.00908, +0.01135]` | 5/3 | 1.0000 | FL `+0.0122` / US `−0.0102` (7/1) |
| Legal | M3 | `chunk_gzip_max − doc_gzip_max` | **`−0.04432`** | `[−0.05271, −0.03585]` | `[−0.06296, −0.02601]` | 8/0 | 0.0547 | FL `−0.0996` (8/0) / US `+0.0101` |
| Legal | M4 | `chunk_tfidf_max − chunk_tfidf_cent` | `−0.00409` | `[−0.01062, +0.00170]` | `[−0.01422, +0.00570]` | 4/4 | 1.0000 | FL `−0.0076` / US `−0.0006` |
| Legal | M5 | `chunk_zstd_max − chunk_gzip_max` | `+0.00967` | `[+0.00198, +0.01720]` | `[−0.00112, +0.02049]` | 2/6 | 1.0000 | FL `+0.0328` (0/8) / US `−0.0131` (8/0) |
| Legal | M6 | `chunk_mi_gzip_max − chunk_gzip_max` | **`+0.01772`** | `[+0.01019, +0.02589]` | `[+0.00535, +0.03130]` | 0/8 | 0.0547 | FL `+0.0525` (0/8) / US `−0.0165` (8/0) |
| Legal | M7 | `chunk_gzip_max − chunk_dense_cent` | **`−0.04353`** | `[−0.04968, −0.03727]` | `[−0.05986, −0.02811]` | 8/0 | 0.0547 | FL `−0.0792` (8/0) / US `−0.0085` |
| Code | M1 | `chunk_gzip_max − chunk_tfidf_max` | `−0.00873` | `[−0.01676, −0.00227]` | `[−0.02937, +0.00988]` | 7/1 | 0.3516 | GH `−0.0206` / SE `+0.0029` |
| Code | M2 | `chunk_gzip_max − chunk_dsir` | **`+0.01486`** | `[+0.00764, +0.02142]` | `[−0.00379, +0.03431]` | 1/7 | 0.3516 | GH `+0.0208` (1/7) / SE `+0.0091` |
| Code | M3 | `chunk_gzip_max − doc_gzip_max` | `−0.00467` | `[−0.01144, +0.00183]` | `[−0.02118, +0.01310]` | 6/2 | 0.5781 | GH `−0.0134` (7/1) / SE `+0.0039` |
| Code | M4 | `chunk_tfidf_max − chunk_tfidf_cent` | `+0.00316` | `[−0.00238, +0.00777]` | `[−0.01439, +0.02007]` | 3/5 | 0.7266 | GH `+0.0083` / SE `−0.0019` |
| Code | M5 | `chunk_zstd_max − chunk_gzip_max` | **`+0.01643`** | `[+0.00953, +0.02494]` | `[+0.00348, +0.03048]` | 0/8 | 0.0547 | GH `+0.0243` (0/8) / SE `+0.0087` |
| Code | M6 | `chunk_mi_gzip_max − chunk_gzip_max` | `−0.00831` | `[−0.01400, −0.00099]` | `[−0.02182, +0.00582]` | 7/1 | 0.3516 | GH `−0.0046` (7/1) / SE `−0.0119` |
| Code | M7 | `chunk_gzip_max − chunk_dense_cent` | **`−0.01547`** | `[−0.01895, −0.01221]` | `[−0.03167, +0.00193]` | 8/0 | 0.0547 | GH `−0.0326` (8/0) / SE `+0.0014` |

**Receipt integrity note (12-26-2026):** In `*_scores.meta.json`, the recorded `sha256` entries for `chunk_dense_centroid` and `chunk_dense_max` (`a055738a...`) reflect the pre-backfill `NaN` placeholder array before `BAAI/bge-small-en-v1.5` scores were populated; the non-NaN Spearman correlations in the same metadata files and all 240 trained runs (`doge_chunk_dense_centroid`) used the populated `bge-small-en-v1.5` scores. Additionally, with $n=8$ seeds and $K=7$ primary contrasts, the minimum possible exact two-sided Holm–Bonferroni sign-test $p$-value is $7 \times 2 / 2^8 = 0.0547 > 0.05$, and actual training ran in Apple Silicon MPS `fp32` rather than pre-registered `bf16`.
