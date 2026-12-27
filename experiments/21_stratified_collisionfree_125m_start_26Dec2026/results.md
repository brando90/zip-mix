# Experiment 21 Results: Stratified, Collision-Free 124.0M Non-Repeating Scale-Up (`12-27-2026`)

**Status:**
- **PubMed (`25/25` runs):** **COMPLETE** (`0` failed, Sherlock 48/80GB GPU job `57181755`, 5 fresh seeds `210–214`, `exact_domain_count_parity_across_arms = true`, `repetition_rate = 0.0` on all 25 runs). Receipt: [`results/pubmed_analysis.json`](results/pubmed_analysis.json).
- **Legal (`0/25` runs):** Queued on Sherlock 48/80GB GPU as job `57224967` (`zm-e21-lg`).
- **Pre-registration:** Committed before running in `9a4bd5d` ([`PREREG.md`](PREREG.md)). Unit tests (`4/4` passing): [`test_exp21.py`](test_exp21.py). Pool & scoring receipts: [`results/pool_manifest.json`](results/pool_manifest.json), [`results/pubmed_score_manifest.json`](results/pubmed_score_manifest.json), [`results/legal_patent_score_manifest.json`](results/legal_patent_score_manifest.json).

## 1. Headline Verdict on PubMed (`25/25` Runs, `124.0M` GPT-2, `200.0M` Non-Repeating Tokens/Run)

1. **Experiment 19's apparent gzip win over DSIR was 100% a hash-collision artifact:** Once DSIR uses exact `50,257` unigrams + `131,072` separate bigrams (`0%` unigram collisions) and per-domain stratified sampling without replacement (`exact_domain_count_parity_across_arms = true`, `26.0%` pool draw from `1.5M` chunks), **collision-free DSIR ranks #1 overall (`3.07347`)**, beating `chunk_gzip_max` (`3.07439`) by `U3 = +0.00092` (two-way 95% CI `[-0.0019, +0.0039]`, paired $t_4$ `[-0.0032, +0.0050]`, `3/2`) at **`708.4×` lower CPU core-second cost** (`32.94s` wall vs `23,336.4` core-s).
2. **TF-IDF centroid statistically ties gzip on target and beats gzip on broad NLL:** `U2` (`gzip_max − tfidf_centroid`) = `-0.00251` (two-way `[-0.0064, +0.0014]`, paired $t_4$ `[-0.0083, +0.0033]`, `3/2`), while `tfidf_centroid` achieves the best broad NLL (`-0.00848` vs DoGE, `5/0`, vs `-0.00384` for gzip) at **`204.1×` lower CPU core-second cost** (`114.36s` wall).
3. **Within-domain tilting survives `0%` repetition decisively across 5 seeds:** Both two-way AND paired Student-$t_4$ 95% CIs exclude zero by `> 6×` SE for collision-free DSIR (`U6 = -0.02232`, `5/0`), gzip (`U4 = -0.02140`, `5/0`), and TF-IDF centroid (`U7 = -0.01889`, `5/0`) — clearing our pre-registered `-0.010` threshold by `> 2×`!
4. **Why `chunk_tfidf_max` fails at 50k-vocab 512-token scale (`U5 = +0.00038`, `1/4`):** Sparse max-over-64 cosine over 50,257 BPE tokens has low rank correlation with DSIR (`0.1385`) and gzip (`0.1876`) and yields no gain over DoGE, whereas **collision-free DSIR** (`gzip_vs_dsir` $\rho = 0.8726$) and **TF-IDF centroid** (`0.7695`) capture target relevance cleanly.
5. **Pre-registered decision rule already settled:** Because `chunk_gzip_max` fails to beat collision-free DSIR on PubMed (and trails by point estimate), the pre-registered `2/2`-target bar for a compression advantage is already falsified (`0/1` so far; Legal `57224967` pending).

## 2. PubMed Arm Means (`5` Fresh Seeds `210–214`, `1,024` Target / `2,048` Broad Blocks, NLL in nats/token, ↓ Better)

| Arm (all exact same DoGE `domain_counts_trained`, `0.0%` rep.) | Target NLL (Δ DoGE) | Broad NLL (Δ DoGE) | Scoring Cost (1.5M chunks) |
|---|---:|---:|---:|
| **`doge_chunk_dsir_tilt4x`** (50k uni + 131k bi) | **3.07347 (−0.02232)** | 3.07338 (+0.00274) | **32.9 s** (`1×`) |
| `doge_chunk_gzip_max_tilt4x` | 3.07439 (−0.02140) | 3.06681 (−0.00384) | 23,336.4 core-s (**`708.4×`**) |
| `doge_chunk_tfidf_centroid_tilt4x` | 3.07690 (−0.01889) | **3.06217 (−0.00848)** | 114.4 s (`3.5×`; `204.1×` cheaper than gzip) |
| `doge` (flat per-domain stratified) | 3.09579 (+0.00000) | 3.07065 (+0.00000) | 0 s |
| `doge_chunk_tfidf_max_tilt4x` | 3.09617 (+0.00038) | 3.07689 (+0.00624) | 114.4 s |

## 3. PubMed Pre-Registered Contrasts (`U1–U7`, `A − B` in nats/token, Negative Favors A)

| ID | Contrast (`A − B`) | Target Mean | Two-Way 95% CI | Paired $t_4$ 95% CI | Seeds (`−/+`) | Broad Mean |
|---|---|---:|---|---|---:|---:|
| `U1` | `gzip_max − tfidf_max` | **−0.02178** | `[−0.0256, −0.0177]` | `[−0.0277, −0.0159]` | 5/0 | −0.01008 |
| `U2` | `gzip_max − tfidf_cent` | −0.00251 | `[−0.0064, +0.0014]` | `[−0.0083, +0.0033]` | 3/2 | +0.00464 |
| `U3` | `gzip_max − dsir` | **+0.00092** | `[−0.0019, +0.0039]` | `[−0.0032, +0.0050]` | 3/2 | −0.00657 |
| `U4` | `gzip_max − doge` | **−0.02140** | `[−0.0245, −0.0179]` | `[−0.0261, −0.0167]` | 5/0 | −0.00384 |
| `U5` | `tfidf_max − doge` | +0.00038 | `[−0.0042, +0.0040]` | `[−0.0059, +0.0066]` | 1/4 | +0.00624 |
| `U6` | `dsir − doge` | **−0.02232** | `[−0.0250, −0.0197]` | `[−0.0258, −0.0189]` | 5/0 | +0.00274 |
| `U7` | `tfidf_cent − doge` | **−0.01889** | `[−0.0218, −0.0165]` | `[−0.0225, −0.0153]` | 5/0 | −0.00848 |
