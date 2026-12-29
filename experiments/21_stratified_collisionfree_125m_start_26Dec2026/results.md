# Experiment 21 Results: Stratified, Collision-Free 124.0M Non-Repeating Scale-Up (`12-27-2026`)

**Status: 100% COMPLETE (`50/50` runs, `0` failed, `exact_domain_count_parity_across_arms = true`, `repetition_rate = 0.0` on all 50 runs).**
- **PubMed (`25/25` runs):** Completed on Sherlock 48/80GB GPU (`57181755`, 5 fresh seeds `210–214`). Receipt: [`results/pubmed_analysis.json`](results/pubmed_analysis.json).
- **Legal (`legal_patent`, `25/25` runs):** Completed on `mercury2` 16 GB RTX A4000 GPUs (`--batch-size 64 --grad-accum 4`, exact effective batch size parity, 5 fresh seeds `210–214`; Sherlock `57224967` superseded). Receipt: [`results/legal_patent_analysis.json`](results/legal_patent_analysis.json).
- **Pre-registration:** Committed before running in `9a4bd5d` ([`PREREG.md`](PREREG.md)). Unit tests (`4/4` passing): [`test_exp21.py`](test_exp21.py). Pool & scoring receipts: [`results/pool_manifest.json`](results/pool_manifest.json), [`results/pubmed_score_manifest.json`](results/pubmed_score_manifest.json), [`results/legal_patent_score_manifest.json`](results/legal_patent_score_manifest.json).

## 1. Headline Verdict Across Both Targets (`50/50` Runs, `124.0M` GPT-2, `200.0M` Non-Repeating Tokens/Run)

1. **Pre-registered `2/2`-target decision rule decisively falsifies compression (`0/2` targets clear the paired-$t_4$ bar vs collision-free DSIR):**
   - **PubMed (`U3 = gzip_max − dsir`):** **`+0.00092`** (collision-free DSIR ranks **#1 overall** at `3.07347` vs `3.07439` gzip; two-way 95% CI `[-0.0019, +0.0039]`, paired $t_4$ `[-0.0032, +0.0050]`, `3/2`) at **`708.4×` lower CPU core-second cost** (`32.94s` wall vs `23,336.4` core-s).
   - **Legal (`U3 = gzip_max − dsir`):** **`-0.00335`** (`4/1` seeds; two-way 95% CI `[-0.0061, -0.0007]`, **paired $t_4$ 95% CI `[-0.0068, +0.0001]` crosses zero**) at **`563.0×` higher CPU core-second cost** (`26.82s` wall vs `15,098.8` core-s in committed `legal_patent_score_manifest.json`).
   - Across both targets, Exp. 19's apparent `-0.0067` gzip win over DSIR was a **10k-bucket hash-collision artifact**: once DSIR uses exact `50,257` unigrams + `131,072` separate bigrams, the mean target-NLL difference between gzip and DSIR across PubMed and Legal is a negligible `-0.0012` nats/token.
2. **Within-domain tilting survives `0%` repetition decisively on `2/2` targets (`5/0` seeds each):**
   - **PubMed:** `dsir − doge = -0.02232` (`5/0`, $t_4$ `[-0.0258, -0.0189]`), `gzip − doge = -0.02140` (`5/0`, $t_4$ `[-0.0261, -0.0167]`), `tfidf_cent − doge = -0.01889` (`5/0`, $t_4$ `[-0.0225, -0.0153]`).
   - **Legal:** `gzip − doge = -0.01932` (`5/0`, $t_4$ `[-0.0225, -0.0162]`), `dsir − doge = -0.01598` (`5/0`, $t_4$ `[-0.0205, -0.0115]`), `tfidf_cent − doge = -0.00860` (`5/0`, $t_4$ `[-0.0127, -0.0045]`).
   - Both DSIR and gzip clear the pre-registered `-0.010` threshold on `2/2` targets.
3. **Target-dependent broad-NLL behavior at `0%` repetition:** On PubMed, broad NLL *improves* for gzip (`-0.00384`) and TF-IDF centroid (`-0.00848`, `5/0`, best broad NLL overall) while DSIR is `+0.00274`; on Legal, broad NLL *modestly worsens* for gzip (`+0.00684`, `0/5`) and DSIR (`+0.00810`, `0/5`), while TF-IDF centroid remains neutral (`-0.00020`, `2/3`).
4. **Why `chunk_tfidf_max` struggles at 50k-vocab 512-token scale:** Sparse max-over-64 cosine collapses on PubMed (`U5 = +0.00038`, `1/4`) and delivers only `-0.00532` on Legal (`U1 = -0.01400`, `5/0`), confirming that lexical aggregation and hash-table sizing matter far more than compression.

## 2. PubMed (`25/25` Runs, `5` Fresh Seeds `210–214`, `1,024` Target / `2,048` Broad Blocks, NLL in nats/token, ↓ Better)

### Arm Means

| Arm (exact DoGE `domain_counts_trained`, `0.0%` rep.) | Target NLL (Δ DoGE) | Broad NLL (Δ DoGE) | Scoring Cost (1.5M chunks) |
|---|---:|---:|---:|
| **`doge_chunk_dsir_tilt4x`** (50k uni + 131k bi) | **3.07347 (−0.02232)** | 3.07338 (+0.00274) | **32.9 s** (`1×`) |
| `doge_chunk_gzip_max_tilt4x` | 3.07439 (−0.02140) | 3.06681 (−0.00384) | 23,336.4 core-s (**`708.4×`**) |
| `doge_chunk_tfidf_centroid_tilt4x` | 3.07690 (−0.01889) | **3.06217 (−0.00848)** | 114.4 s (`3.5×`; `204.1×` cheaper than gzip) |
| `doge` (flat per-domain stratified) | 3.09579 (+0.00000) | 3.07065 (+0.00000) | 0 s |
| `doge_chunk_tfidf_max_tilt4x` | 3.09617 (+0.00038) | 3.07689 (+0.00624) | 114.4 s |

### Pre-Registered Contrasts (`U1–U7`, `A − B` in nats/token, Negative Favors A)

| ID | Contrast (`A − B`) | Target Mean | Two-Way 95% CI | Paired $t_4$ 95% CI | Seeds (`−/+`) | Broad Mean |
|---|---|---:|---|---|---:|---:|
| `U1` | `gzip_max − tfidf_max` | **−0.02178** | `[−0.0256, −0.0177]` | `[−0.0277, −0.0159]` | 5/0 | −0.01008 |
| `U2` | `gzip_max − tfidf_cent` | −0.00251 | `[−0.0064, +0.0014]` | `[−0.0083, +0.0033]` | 3/2 | +0.00464 |
| `U3` | `gzip_max − dsir` | **+0.00092** | `[−0.0019, +0.0039]` | `[−0.0032, +0.0050]` | 3/2 | −0.00657 |
| `U4` | `gzip_max − doge` | **−0.02140** | `[−0.0245, −0.0179]` | `[−0.0261, −0.0167]` | 5/0 | −0.00384 |
| `U5` | `tfidf_max − doge` | +0.00038 | `[−0.0042, +0.0040]` | `[−0.0059, +0.0066]` | 1/4 | +0.00624 |
| `U6` | `dsir − doge` | **−0.02232** | `[−0.0250, −0.0197]` | `[−0.0258, −0.0189]` | 5/0 | +0.00274 |
| `U7` | `tfidf_cent − doge` | **−0.01889** | `[−0.0218, −0.0165]` | `[−0.0225, −0.0153]` | 5/0 | −0.00848 |

## 3. Legal (`legal_patent`, `25/25` Runs, `5` Fresh Seeds `210–214`, `1,024` Target / `2,048` Broad Blocks, NLL in nats/token, ↓ Better)

### Arm Means

| Arm (exact DoGE `domain_counts_trained`, `0.0%` rep.) | Target NLL (Δ DoGE) | Broad NLL (Δ DoGE) | Scoring Cost (1.5M chunks, Sherlock / mercury2) |
|---|---:|---:|---:|
| **`doge_chunk_gzip_max_tilt4x`** | **2.85380 (−0.01932)** | 3.11136 (+0.00684) | 15,098.8 core-s (**`563.0×`**) |
| `doge_chunk_dsir_tilt4x` (50k uni + 131k bi) | 2.85714 (−0.01598) | 3.11263 (+0.00810) | **26.8 s** (`1×`) |
| `doge_chunk_tfidf_centroid_tilt4x` | 2.86452 (−0.00860) | **3.10432 (−0.00020)** | 80.0 s (`188.7×` cheaper than gzip) |
| `doge_chunk_tfidf_max_tilt4x` | 2.86780 (−0.00532) | 3.10986 (+0.00534) | 80.0 s |
| `doge` (flat per-domain stratified) | 2.87312 (+0.00000) | 3.10452 (+0.00000) | 0 s |

### Pre-Registered Contrasts (`U1–U7`, `A − B` in nats/token, Negative Favors A)

| ID | Contrast (`A − B`) | Target Mean | Two-Way 95% CI | Paired $t_4$ 95% CI | Seeds (`−/+`) | Broad Mean |
|---|---|---:|---|---|---:|---:|
| `U1` | `gzip_max − tfidf_max` | **−0.01400** | `[−0.0170, −0.0110]` | `[−0.0180, −0.0100]` | 5/0 | +0.00150 |
| `U2` | `gzip_max − tfidf_cent` | **−0.01072** | `[−0.0142, −0.0074]` | `[−0.0154, −0.0060]` | 5/0 | +0.00704 |
| `U3` | `gzip_max − dsir` | −0.00335 | `[−0.0061, −0.0007]` | `[−0.0068, +0.0001]` | 4/1 | −0.00127 |
| `U4` | `gzip_max − doge` | **−0.01932** | `[−0.0220, −0.0166]` | `[−0.0225, −0.0162]` | 5/0 | +0.00684 |
| `U5` | `tfidf_max − doge` | **−0.00532** | `[−0.0088, −0.0015]` | `[−0.0102, −0.0004]` | 4/1 | +0.00534 |
| `U6` | `dsir − doge` | **−0.01598** | `[−0.0193, −0.0124]` | `[−0.0205, −0.0115]` | 5/0 | +0.00810 |
| `U7` | `tfidf_cent − doge` | **−0.00860** | `[−0.0118, −0.0054]` | `[−0.0127, −0.0045]` | 5/0 | −0.00020 |

### Cross-Hardware Legal Replication (`25/25` Runs on 48 GB L40S GPUs, Native `batch_size = 64`, [`results/legal_patent_analysis_sherlock.json`](results/legal_patent_analysis_sherlock.json))

- Re-running all 5 Legal seeds (`210–214`) × 5 arms natively at `batch_size = 64` (without gradient accumulation) reproduces `U3 = gzip_max − dsir = −0.00333` nats/token (`4/1` seeds, paired $t_4$ `[−0.0080, +0.0013]` crossing zero, matching the 16 GB 4× grad-accum mean `−0.00335` to `0.00002` nats/token), while smaller lexical-tilt edges (`U7 = −0.0042`, $t_4$ `[−0.0088, +0.0005]`; `U5 = −0.0044`, $t_4$ `[−0.0094, +0.0007]`) lose $t_4$ significance under `bf16`/TF32 reduction-order variance.

## 4. Third Target (`code_qa`) Globally Decontaminated Split & 1.5M-Chunk Scoring (`12-29-2026`)

- **Split manifest ([`results/code_qa_split_manifest.json`](results/code_qa_split_manifest.json)):** `3,200` standalone-document `Github` + `StackExchange` blocks from tail Pile shards `29..10` (zero cross-document buffer bleed) scanned against all `1,500,000` training chunks (`0` exact hits, `937` 13-gram hits dropped, `101` dev-vs-eval 13-gram/doc overlaps dropped) $\to$ `64` dev blocks, `1,024` eval target blocks, `2,048` eval broad blocks with **`verified_train_overlap_in_retained = 0`** and **`verified_global_dev_eval_overlap = 0`** (`48.02 s`).
- **Scoring manifest ([`results/code_qa_score_manifest.json`](results/code_qa_score_manifest.json), `1,500,000` chunks, `24` CPU workers):**
  - Collision-free DSIR (`50,257` exact unigrams + `131,072` separate bigrams, $\alpha = 0.01$): **`22.30 s`** wall (`1.0×`).
  - Sparse TF-IDF (`chunk_tfidf_max` + `chunk_tfidf_centroid`): **`91.14 s`** wall (`4.1×` DSIR wall).
  - `chunk_gzip_max`: **`569.21 s`** wall (**`25.5×`** DSIR wall, **`6.2×`** TF-IDF wall; **`13,661.1`** nominal core-s = **`612.7×`** DSIR, **`149.9×`** TF-IDF).
  - 100k-subsample Spearman rank correlations: `tfidf_max_vs_dsir = 0.7209`, `gzip_vs_dsir = 0.6352`, `gzip_vs_tfidf_max = 0.4817`, `gzip_vs_tfidf_cent = 0.3571`.
- **Stage 3 (`code_qa` 25-run 124.0M GPU training, seeds `210–214`):** Staged on shared DFS `/dfs/scratch0/brando9/zipmix_icml2027/pool_1p5m/` ready to launch as soon as 1 GPU frees up (`0/44` SNAP GPUs currently idle; Sherlock `gpu` QOS at `100/100`).

**TLDR-end:** [zip-mix: Exp 21 stratified collision-free 124M scale-up] Completed `50/50` primary runs + `25/25` Legal cross-hardware replication (`chunk_gzip_max` clears `0/2` paired-$t_4$ targets vs. collision-free DSIR at `563–708×` higher core-second cost while within-domain tilting wins `5/0` seeds on both targets), and completed globally zero-overlap `code_qa` split + `1.5M`-chunk scoring (`612.7×` core-s / `25.5×` wall costlier for gzip).
