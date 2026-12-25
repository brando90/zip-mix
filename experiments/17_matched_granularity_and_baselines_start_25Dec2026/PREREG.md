# Experiment 17 Pre-Registration: Matched-Granularity, Matched-Aggregation Factorial & Modern Baselines (12-25-2026)

**Committed before running any training or scoring on any target.**

## 1. Motivation
In Experiments 09, 11, 13, 15, and 16, Zip-Mix and TF-IDF differed along three axes simultaneously:
1. **Scorer family:** gzip normalized compression distance (`1 - NCD`) vs BPE-token TF-IDF cosine.
2. **Granularity:** 1,024-byte parent-document prefix (broadcast to all chunks of that document) vs exact 128-token chunk text.
3. **Aggregation:** `max` over 64 development prefixes vs cosine to a single development `centroid`.

Experiment 17 eliminates this confound completely by evaluating **every scorer on the exact same decoded 128-token chunks and exact same 64 decoded 128-token development blocks**, while adding:
- **Compressor generality:** `zstd` (`1 - NCD`, max) vs `gzip` (`1 - NCD`, max).
- **Theorem 1 denominator-bias test:** unnormalized compression mutual information `I_C(d; v) = C(d) + C(v) - C(d || v)` (`max`) vs `1 - NCD` (`max`).
- **Matched aggregation:** `chunk_tfidf_max` vs `chunk_tfidf_centroid` and `chunk_gzip_max` vs `chunk_gzip_mean` (matched ZIP-FIT).
- **Modern target-aware baselines:** **DSIR** (Xie et al., 2023; hashed 1+2-gram log-importance ratio) and **dense neural embeddings** (`BAAI/bge-small-en-v1.5`, cosine to dev centroid on GPU).

## 2. Frozen Design
- **Data:** Exact frozen 10-domain Pile chunks (`train.npz`, `dev.npz`, `eval_window2.npz`, `tokenizer.json`) from Exps 04 v2 / 11 for all three targets: `pubmed`, `legal_patent` (`FreeLaw + USPTO`), and `code_qa` (`Github + StackExchange`).
- **Model & Training:** Identical 5.29M-parameter CausalLM (`d_model=256, n_layers=4, n_heads=4, d_ff=1024, seq_len=128, vocab_size=8192`), 2,048 steps × batch 32 = 8.39M tokens, `bf16`, AdamW `lr=5e-4`, cosine decay to 10%, 512-step DoGE proxy (reused across all DoGE-stacked arms of the same seed).
- **Strictly Fresh Seeds:** `106..113` (8 seeds per target × 10 arms × 3 targets = **240 runs**; max seed in Exps 04–16 was `105`).
- **Arms (all stacked on the same seed's DoGE domain weights with 4× within-cell rank tilt, except `doge`):**
  1. `doge` (domain-level baseline)
  2. `doge_doc_gzip_max` (original Exp09/11/13 1,024-byte doc-prefix gzip max anchor)
  3. `doge_chunk_gzip_max` (matched 128-token chunk gzip `1-NCD`, max)
  4. `doge_chunk_gzip_mean` (matched 128-token chunk gzip `1-NCD`, mean — matched ZIP-FIT)
  5. `doge_chunk_zstd_max` (matched 128-token chunk zstd `1-NCD`, max)
  6. `doge_chunk_mi_gzip_max` (matched 128-token chunk unnormalized compression MI `I_C`, max)
  7. `doge_chunk_tfidf_centroid` (matched 128-token chunk BPE TF-IDF centroid cosine)
  8. `doge_chunk_tfidf_max` (matched 128-token chunk BPE TF-IDF max cosine)
  9. `doge_chunk_dsir` (matched 128-token chunk DSIR hashed 1+2-gram importance weight)
  10. `doge_chunk_dense_centroid` (matched 128-token chunk dense embedding cosine, `BAAI/bge-small-en-v1.5`)

## 3. Primary Contrasts & Pre-Registered Decision Rules
All contrasts are `NLL_A - NLL_B` in nats/token on fresh `eval_window2` (negative favors A; positive favors B). Report 20,000-draw paired seed-bootstrap 95% CIs, exact two-sided sign tests (Holm-Bonferroni corrected over M1–M7 within each target), and two-way (`seed × eval-block`) pigeonhole bootstrap 95% CIs, plus per-subdomain splits (`FreeLaw` vs `USPTO`, `Github` vs `StackExchange`, `PubMed Abstracts` vs `PubMed Central`).

| ID | Contrast | Scientific Question |
|---|---|---|
| M1 | `doge_chunk_gzip_max − doge_chunk_tfidf_max` | Matched compression vs matched lexical (both chunk-level, both max) |
| M2 | `doge_chunk_gzip_max − doge_chunk_dsir` | Matched compression vs DSIR (Xie et al., 2023) |
| M3 | `doge_chunk_gzip_max − doge_doc_gzip_max` | Does fixing the 1,024-byte prefix granularity confound help gzip? |
| M4 | `doge_chunk_tfidf_max − doge_chunk_tfidf_centroid` | Does max vs centroid explain the FreeLaw/USPTO split? |
| M5 | `doge_chunk_zstd_max − doge_chunk_gzip_max` | Is the result gzip-specific or compressor-general (zstd)? |
| M6 | `doge_chunk_mi_gzip_max − doge_chunk_gzip_max` | Does removing the NCD denominator (`1/max(C(d),C(v))`) improve alignment? |
| M7 | `doge_chunk_gzip_max − doge_chunk_dense_centroid` | Matched compression vs a small dense neural embedder (`bge-small-en-v1.5`) |

## 4. Frozen Predictions (before running)
- **M1:** Compression remains non-special at matched granularity & aggregation (`doge_chunk_gzip_max − doge_chunk_tfidf_max >= -0.005` on all 3 targets; no decisive gzip win).
- **M2:** DSIR matches or beats chunk gzip on at least 2/3 targets.
- **M3:** Chunk-level gzip modestly improves over 1,024-byte doc-prefix gzip (`-0.003` to `-0.012`), confirming granularity mattered slightly without rescuing compression specialness.
- **M4:** On Legal, switching TF-IDF from centroid to max narrows the FreeLaw vs USPTO gap (helping USPTO relative to centroid).
- **M5:** `zstd` performs within `±0.006` of `gzip` (not a gzip quirk).
- **M7:** Dense embeddings (`bge-small-en-v1.5`) match or beat gzip on all 3 targets.
