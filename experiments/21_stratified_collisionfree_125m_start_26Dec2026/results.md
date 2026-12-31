# Experiment 21 — Stratified selection with 124 million parameters, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/21_stratified_collisionfree_125m_start_26Dec2026/results.md>

**Status:** COMPLETE for the two registered targets. The later Code split has no training result.

**Last updated:** 12-30-2026 18:49 CST

On the original held-out splits, gzip and the lexical selector each improved target loss over flat within-domain sampling for all five paired seeds on both targets. Gzip failed the [registered](PREREG.md) comparison against the best lexical method on **both** targets. The intervals still allow a small gzip advantage on Legal.

| Phase | State | Evidence |
|---|---|---|
| Primary, 12-27-2026 | DONE | [PubMed](results/pubmed_analysis.json) 25/25 and [Legal](results/legal_patent_analysis.json) 25/25, seeds 210–214 |
| Legal hardware repeat | DONE | [25/25, the same five seeds](results/legal_patent_analysis_sherlock.json) |
| Code split and scoring, 12-29-2026 | DONE | [Original 1.5 million scores](results/code_qa_score_manifest.json), [corrected broad split](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/code_split.json) |
| Code training | PENDING | Outside the original two-target design. Experiment 25 audited the inputs only. |

## 1. What the comparison measures

Each of the 50 primary runs used 390,592 distinct row indices from the [1,500,000-chunk pool](results/pool_manifest.json), or 199,983,104 tokens at 512 tokens per chunk. Within a seed, all five methods used identical domain counts from Domain Reweighting with Generalization Estimation (DoGE). The baseline samples uniformly within each domain. The alternatives tilt selection toward higher scores. Data Selection with Importance Resampling (DSIR) here uses 50,257 exact unigrams and **131,072 hashed bigram bins** with smoothing 0.01. Bigrams can collide. TF-IDF denotes term frequency–inverse document frequency.

Sections 2 and 3 retain the original evaluation sets. Lower held-out negative log-likelihood (NLL) in nats per token is better. Differences subtract the second named method from the first. Arm deltas subtract DoGE. The two 95% confidence intervals use a paired Student test across five seeds (4 degrees of freedom) and a 20,000-draw bootstrap over seeds and blocks. Blocks may share documents. The original decision required both intervals to favor gzip on both targets. U7 was added after [registration at 9a4bd5d](https://github.com/brando90/zip-mix/commit/9a4bd5d).

[PubMed](results/pubmed_score_manifest.json) and [Legal](results/legal_patent_score_manifest.json) timings are single wall-clock measurements, excluding training and the DoGE proxy. TF-IDF computes maximum and centroid scores together. Nominal gzip worker-seconds divided by DSIR wall seconds gave the earlier 708.4× and 563.0× ratios. These are resource estimates. Elapsed times are shown below.

### Follow-up after overlap filtering, 12-30-2026

[Experiment 25](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) registered a new tolerance analysis after the original results and first Legal mask were known. Gzip minus DSIR on held-out target loss was +0.001125 nats/token on PubMed (1,012/1,024 blocks, paired 95% interval [−0.002942, +0.005192]) and −0.002886 on Legal (901/1,024 blocks, [−0.006220, +0.000448]). The [one-sided tests](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/margins.json) excluded a gzip advantage of 0.005 nats/token or more only on PubMed (Holm-adjusted p = 0.01390 and 0.07657, respectively, family threshold 0.025). Five of 64 Legal development blocks also matched training. Post-training evaluation masks cannot reverse their influence on selection.

The earlier [Experiment 19](../19_nonrepeating_scaleup_125m_start_25Dec2026/results.md) changed the pool, draw fraction, stratification, feature representation and smoothing together relative to this study. Its difference in loss has no single identified cause.

## 2. PubMed, 25/25 runs on 1,024 target and 2,048 broad evaluation blocks

### Arm Means

| Arm (exact DoGE `domain_counts_trained`, `0.0%` rep.) | Target NLL (Δ DoGE) | Broad NLL (Δ DoGE) | Scoring wall time (1.5M chunks) |
|---|---:|---:|---:|
| **`doge_chunk_dsir_tilt4x`** (exact unigrams, hashed bigrams) | **3.07347 (−0.02232)** | 3.07338 (+0.00274) | **32.9 s** (`1×`) |
| `doge_chunk_gzip_max_tilt4x` | 3.07439 (−0.02140) | 3.06681 (−0.00384) | 729.26 s |
| `doge_chunk_tfidf_centroid_tilt4x` | 3.07690 (−0.01889) | **3.06217 (−0.00848)** | 114.4 s |
| `doge` (flat per-domain stratified) | 3.09579 (+0.00000) | 3.07065 (+0.00000) | No within-domain scoring |
| `doge_chunk_tfidf_max_tilt4x` | 3.09617 (+0.00038) | 3.07689 (+0.00624) | 114.4 s |

### Registered contrasts U1–U6 and additional comparison U7

| ID | Contrast (`A − B`) | Target Mean | Two-Way 95% CI | Paired $t_4$ 95% CI | Seeds (`−/+`) | Broad Mean |
|---|---|---:|---|---|---:|---:|
| `U1` | `gzip_max − tfidf_max` | **−0.02178** | `[−0.0256, −0.0177]` | `[−0.0277, −0.0159]` | 5/0 | −0.01008 |
| `U2` | `gzip_max − tfidf_cent` | −0.00251 | `[−0.0064, +0.0014]` | `[−0.0083, +0.0033]` | 3/2 | +0.00464 |
| `U3` | `gzip_max − dsir` | **+0.00092** | `[−0.0019, +0.0039]` | `[−0.0032, +0.0050]` | 3/2 | −0.00657 |
| `U4` | `gzip_max − doge` | **−0.02140** | `[−0.0245, −0.0179]` | `[−0.0261, −0.0167]` | 5/0 | −0.00384 |
| `U5` | `tfidf_max − doge` | +0.00038 | `[−0.0042, +0.0040]` | `[−0.0059, +0.0066]` | 1/4 | +0.00624 |
| `U6` | `dsir − doge` | **−0.02232** | `[−0.0250, −0.0197]` | `[−0.0258, −0.0189]` | 5/0 | +0.00274 |
| `U7` | `tfidf_cent − doge` | **−0.01889** | `[−0.0218, −0.0165]` | `[−0.0225, −0.0153]` | 5/0 | −0.00848 |

## 3. Legal, 25/25 runs on 1,024 target and 2,048 broad evaluation blocks

### Arm Means

| Arm (exact DoGE `domain_counts_trained`, `0.0%` rep.) | Target NLL (Δ DoGE) | Broad NLL (Δ DoGE) | Scoring wall time (1.5M chunks) |
|---|---:|---:|---:|
| **`doge_chunk_gzip_max_tilt4x`** | **2.85380 (−0.01932)** | 3.11136 (+0.00684) | 471.84 s |
| `doge_chunk_dsir_tilt4x` (exact unigrams, hashed bigrams) | 2.85714 (−0.01598) | 3.11263 (+0.00810) | **26.8 s** (`1×`) |
| `doge_chunk_tfidf_centroid_tilt4x` | 2.86452 (−0.00860) | **3.10432 (−0.00020)** | 80.0 s |
| `doge_chunk_tfidf_max_tilt4x` | 2.86780 (−0.00532) | 3.10986 (+0.00534) | 80.0 s |
| `doge` (flat per-domain stratified) | 2.87312 (+0.00000) | 3.10452 (+0.00000) | No within-domain scoring |

### Registered contrasts U1–U6 and additional comparison U7

| ID | Contrast (`A − B`) | Target Mean | Two-Way 95% CI | Paired $t_4$ 95% CI | Seeds (`−/+`) | Broad Mean |
|---|---|---:|---|---|---:|---:|
| `U1` | `gzip_max − tfidf_max` | **−0.01400** | `[−0.0170, −0.0110]` | `[−0.0180, −0.0100]` | 5/0 | +0.00150 |
| `U2` | `gzip_max − tfidf_cent` | **−0.01072** | `[−0.0142, −0.0074]` | `[−0.0154, −0.0060]` | 5/0 | +0.00704 |
| `U3` | `gzip_max − dsir` | −0.00335 | `[−0.0061, −0.0007]` | `[−0.0068, +0.0001]` | 4/1 | −0.00127 |
| `U4` | `gzip_max − doge` | **−0.01932** | `[−0.0220, −0.0166]` | `[−0.0225, −0.0162]` | 5/0 | +0.00684 |
| `U5` | `tfidf_max − doge` | **−0.00532** | `[−0.0088, −0.0015]` | `[−0.0102, −0.0004]` | 4/1 | +0.00534 |
| `U6` | `dsir − doge` | **−0.01598** | `[−0.0193, −0.0124]` | `[−0.0205, −0.0115]` | 5/0 | +0.00810 |
| `U7` | `tfidf_cent − doge` | **−0.00860** | `[−0.0118, −0.0054]` | `[−0.0127, −0.0045]` | 5/0 | −0.00020 |

### Same-seed hardware repeat

The primary PubMed job used 48/80 GB devices. Primary Legal used 16 GB devices and four accumulation steps per batch of 64. The [48 GB Legal repeat](results/legal_patent_analysis_sherlock.json) used a native batch of 64. It completed 25/25 cells on seeds 210–214 and adds no independent seeds. Gzip minus DSIR was −0.00333 nats/token (4/5 seeds favored gzip, paired 95% interval [−0.0080, +0.0013]). U7 was −0.0042 [−0.0088, +0.0005] and U5 was −0.0044 [−0.0094, +0.0007]. This comparison does not isolate the effects of numerical precision or hardware.

## 4. Additional Code split and scoring, 12-29-2026

The [original split](results/code_qa_split_manifest.json) screened 3,200 single-document GitHub and StackExchange candidates against training. It dropped 937 candidates with shared 13-word sequences and 101 for document or 13-word overlap with development. The development and target sets retained 64 and 1,024 blocks, respectively. The original overlap checks did **not** cover the inherited 2,048 broad blocks.

[Experiment 25's separate audit](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/code_split.json) verified the frozen source files and score hashes. It removed 81/2,048 broad blocks sharing 13 words with training. There were no exact training-row hits or additional development hits. The corrected broad set contains 1,967 blocks. The unfiltered file remains available for sensitivity checks.

The [original scores](results/code_qa_score_manifest.json) took 22.30 seconds for DSIR, 91.14 seconds for both TF-IDF scores and 569.21 seconds for gzip with 24 workers (25.5× DSIR elapsed time). On the 100,000-row subsample, Spearman correlations were 0.6352 for gzip versus DSIR, 0.4817 for gzip versus maximum TF-IDF and 0.3571 for gzip versus centroid TF-IDF. These are scoring results only.

**TLDR-end:** [zip-mix: Experiment 21] All 50 primary and 25 same-seed repeat runs finished. The two-target gzip criterion failed. A useful improvement on Legal remains possible.
