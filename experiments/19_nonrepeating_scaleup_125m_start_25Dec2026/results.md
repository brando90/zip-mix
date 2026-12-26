# Experiment 19 Results: Non-Repeating 124M-Parameter Scale-Up (12-26-2026)

**Status:** **15/15 runs complete** (`0` failures) on Stanford Sherlock `NVIDIA L40S` GPUs (Slurm job array `57075550_[200-202]`, prep job `57068774`). Strictly fresh training seeds `200, 201, 202`. **Verified `0.0%` chunk repetition across all 15 runs** (`unique_chunks_trained == total_chunks_trained == 390,592` chunks = `199,983,104` unique tokens per run; `3.00B` total non-repeating tokens trained).

**Pre-registration:** Committed before running in `49988da` & `c854cce` ([PREREG.md](PREREG.md)). Unit tests (`4/4` passing): [test_exp19.py](test_exp19.py). Receipts: [results/manifest.json](results/manifest.json), [results/analysis.json](results/analysis.json), [results/curves.json](results/curves.json).

## 1. Setup & Data Receipt
- **Corpus:** `monology/pile-uncopyrighted` streamed across 10 Pile domains (`60,000` packed 512-token chunks/domain = `600,000` unique training chunks = `307.2M` tokens), GPT-2 BPE (`vocab_size = 50,257`, `seq_len = 512`), `830` exact duplicates and `13,862` 13-gram-contaminated documents dropped against `64` target development blocks (`PubMed Abstracts + PubMed Central`), **`1,024` held-out target evaluation blocks**, and **`2,048` held-out broad evaluation blocks**.
- **Model:** 124.0M-parameter (`123,963,648` exact) GPT-2 CausalLM (`d_model=768, n_layers=12, n_heads=12, d_ff=3072`, FlashAttention SDPA, `bf16`, `torch.compile`, `6,103` steps × batch `64` × `512` tokens = `200.0M` strictly unique tokens/run via Efraimidis–Spirakis weighted sampling without replacement).
- **DoGE Proxy:** 30M-parameter proxy (`800` steps/seed) reused across all DoGE-stacked arms of the same seed (e.g., seed 200 learned `PubMed Abstracts = 0.1591`, `PubMed Central = 0.1414` = `30.05%` target mass vs `20.0%` uniform).
- **Scoring CPU Cost (from `e19_prep_57068774.out` on `600,000` 512-token chunks):**
  - `chunk_dsir`: **`19.5s`** (1 core ≈ **`20` core-seconds**)
  - `chunk_tfidf_centroid`: **`35.2s`** (1 core ≈ **`35` core-seconds**)
  - `chunk_gzip_max`: **`435.2s`** (16 cores ≈ **`6,963` core-seconds** — **`~200×` slower than TF-IDF and `~350×` slower than DSIR**)
- **Full-Pool Score Spearman Correlations:** `gzip_vs_dsir = 0.8332`, `tfidf_vs_dsir = 0.7842`, `gzip_vs_tfidf = 0.7680`.

## 2. Arm Means (Held-Out NLL in nats/token, lower is better)

| Arm (matched 512-token chunks, 0% repetition) | Target NLL (`1,024` blocks, 3-seed mean) | Per-Seed Target NLL (`200 / 201 / 202`) | Broad NLL (`2,048` blocks, 3-seed mean) |
|---|---:|---|---:|
| `token_proportional` | `3.21311` | `3.21252 / 3.21300 / 3.21382` | `3.03025` |
| `doge` | `3.14784` | `3.14520 / 3.14970 / 3.14862` | `3.03553` |
| `doge_chunk_gzip_tilt4x` | **`3.13868`** | `3.13778 / 3.14382 / 3.13443` | `3.03103` |
| `doge_chunk_tfidf_tilt4x` | `3.14391` | `3.14129 / 3.14813 / 3.14231` | **`3.02864`** |
| `doge_chunk_dsir_tilt4x` | `3.14539` | `3.14235 / 3.15070 / 3.14312` | `3.03454` |

## 3. Pre-Registered Contrasts (`NLL_A − NLL_B`, negative favors A)

Intervals are 20,000-draw two-way (`seed × eval-block`) pigeonhole bootstrap 95% CIs (and block-only 95% CIs in [results/analysis.json](results/analysis.json)).

| ID | Contrast (`A − B`) | Target Mean | Target Two-Way 95% CI | Seeds (`neg/pos`) | Broad Mean | Broad Two-Way 95% CI |
|---|---|---:|---|---:|---:|---|
| **S1** | `doge_chunk_tfidf_tilt4x − doge` | **−0.00393** | `[−0.00669, −0.00122]` | `3/0` | **−0.00689** | `[−0.00963, −0.00368]` |
| **S2** | `doge_chunk_gzip_tilt4x − doge` | **−0.00916** | `[−0.01387, −0.00515]` | `3/0` | **−0.00451** | `[−0.00644, −0.00236]` |
| **S2b** | `doge_chunk_dsir_tilt4x − doge` | −0.00245 | `[−0.00573, +0.00107]` | `2/1` | −0.00099 | `[−0.00446, +0.00334]` |
| **S3** | `doge_chunk_gzip_tilt4x − doge_chunk_tfidf_tilt4x` | **−0.00523** | `[−0.00805, −0.00259]` | `3/0` | **+0.00239** | `[+0.00049, +0.00421]` |
| **S4** | `doge_chunk_gzip_tilt4x − doge_chunk_dsir_tilt4x` | **−0.00672** | `[−0.00926, −0.00419]` | `3/0` | **−0.00351** | `[−0.00640, −0.00092]` |
| **S5** | `doge − token_proportional` | **−0.06527** | `[−0.06801, −0.06258]` | `3/0` | +0.00529 | `[+0.00361, +0.00693]` |

## 4. Honest Scientific Interpretation
1. **Within-domain validation alignment survives `0%` chunk repetition at 124M scale — and improves broad NLL too:** Both `doge_chunk_tfidf_tilt4x` (`−0.00393`, `3/3` seeds) and `doge_chunk_gzip_tilt4x` (`−0.00916`, `3/3` seeds) beat `doge` on `1,024` held-out target blocks with two-way 95% CIs excluding zero, while *improving* broad NLL (`−0.00689` and `−0.00451`, zero broad-guard violation). Because `65.1%` of the `600,000`-chunk pool is drawn without replacement, the effective selection contrast is softer than repeating-pool experiments (Exps 09–17), explaining the smaller absolute magnitude.
2. **Genuine scale/regime nuance (reported transparently):** Unlike the compact 128-token repeating regime (Exps 09–17), on packed 512-token non-repeating chunks `chunk_gzip_max` edges out `chunk_tfidf_centroid` (`−0.00523`, `3/0`, with `+0.00239` higher broad NLL) and `chunk_dsir` (`−0.00672`, `3/0`). Three facts bound this edge: (i) it is **`12×` smaller than DoGE domain reweighting** (`−0.06527`), (ii) Exp 19 paired `gzip_max` against `tfidf_centroid` (not `tfidf_max`), and (iii) `chunk_gzip_max` required **`~200×–350×` more CPU-core-seconds** to score (`6,963` vs `20–35` core-s).
