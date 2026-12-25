# Experiment 19 Pre-Registration: Non-Repeating 124M-Parameter Scale-Up (12-25-2026)

**Committed before streaming data or running any training on Sherlock.**

## 1. Motivation
All 875 runs in Experiments 04–16 trained 5.29M- or 29.5M-parameter models for 8.39M tokens sampled *with replacement* from a 13.2M-token pool (128-token context, 122–127 target evaluation blocks). As noted in `arxiv_2026_compression_not_special/main.tex` (Section 5), a non-repeating scale-up at $\ge 100$M parameters with longer context and larger evaluation sets is the primary remaining test of whether:
1. Generic within-domain validation alignment persists when **zero training chunks are repeated** (`0%` repetition rate via exact Efraimidis–Spirakis weighted sampling without replacement), and
2. Compression alignment (`chunk_gzip_max`) remains non-special compared to matched chunk-level lexical scorers (`chunk_tfidf_centroid`, `chunk_dsir`) at 124M parameters, 512-token context, and `250M` unique tokens per run (`~2.0` tokens/param, `30×` larger token budget and `4×` longer context than Exps 04–16).

## 2. Frozen Design
- **Corpus:** Freshly streamed from `monology/pile-uncopyrighted` across the same 10 Pile domains (`PubMed Abstracts`, `PubMed Central`, `FreeLaw`, `USPTO Backgrounds`, `Github`, `StackExchange`, `ArXiv`, `Wikipedia (en)`, `Pile-CC`, `DM Mathematics`), tokenized with GPT-2 BPE (`vocab_size=50257`, `seq_len=512`).
- **Pool & Decontamination:** `600,000` unique training chunks (`307.2M` tokens, `60,000` chunks/domain, packing consecutive short documents within each domain separated by `<|endoftext|>` so short PubMed Abstracts are preserved without length bias), SHA-256 exact-deduped and 13-gram word-decontaminated against `64` target development blocks (`PubMed Abstracts + PubMed Central`), **`1,024` held-out target evaluation blocks**, and **`2,048` held-out broad evaluation blocks** (over the 8 non-target domains).
- **Model:** 124.4M-parameter GPT-2 CausalLM (`d_model=768, n_layers=12, n_heads=12, d_ff=3072, vocab_size=50257, seq_len=512`, FlashAttention SDPA, `bf16`, AdamW `lr=6e-4`, cosine decay to `6e-5`, 5% warmup, weight decay `0.1`, grad clip `1.0`).
- **Training Budget:** `200M` strictly unique tokens per run (`390,625` unique 512-token chunks; `6,103` steps × batch `64` × `512` tokens), sampled **without replacement** (`repetition_rate == 0.0`, asserted in code and logged in `mixture.json`).
- **DoGE Proxy:** Clean 30M-parameter proxy (`d_model=512, n_layers=6, n_heads=8, d_ff=2048`) trained for `1,000` steps per seed; its learned domain weights are shared by all DoGE-stacked arms of that seed.
- **Arms (all matched 512-token chunk granularity):**
  1. `token_proportional` (uniform without replacement)
  2. `doge` (DoGE domain weights, uniform within domain without replacement)
  3. `doge_chunk_gzip_tilt4x` (DoGE domain weights + 4× within-domain rank tilt on matched 512-token chunk gzip `1 - NCD` max, without replacement)
  4. `doge_chunk_tfidf_tilt4x` (DoGE domain weights + 4× within-domain rank tilt on matched 512-token chunk TF-IDF centroid cosine, without replacement)
  5. `doge_chunk_dsir_tilt4x` (DoGE domain weights + 4× within-domain rank tilt on matched 512-token chunk DSIR hashed 1+2-gram importance weight, without replacement)
- **Seeds:** 3 independent fresh seeds (`200, 201, 202`) × 5 arms = **15 runs** (`3.75B` total non-repeating tokens trained).

## 3. Primary Contrasts & Decision Rules
All contrasts are `NLL_A - NLL_B` in nats/token on the `1,024` held-out target blocks (and `2,048` broad blocks), reporting both paired seed means/ranges and two-way (`seed × eval-block`) 95% CIs (20,000 draws):
- **S1 (Non-repeating within-domain gain on DoGE, lexical):** `doge_chunk_tfidf_tilt4x − doge`
- **S2 (Non-repeating within-domain gain on DoGE, compression):** `doge_chunk_gzip_tilt4x − doge`
- **S3 (Compression non-specialness at 124M non-repeating, vs TF-IDF):** `doge_chunk_gzip_tilt4x − doge_chunk_tfidf_tilt4x`
- **S4 (Compression non-specialness at 124M non-repeating, vs DSIR):** `doge_chunk_gzip_tilt4x − doge_chunk_dsir_tilt4x`
- **S5 (Broad retention guard):** broad NLL delta for each tilted arm vs `doge` (historical guard `+0.010` nats/token).

## 4. Frozen Predictions (before running)
- **S1 & S2:** Within-domain validation alignment persists without chunk repetition (`< -0.010` nats/token target gain over `doge`, two-way 95% CI excluding 0, `3/3` seeds).
- **S3 & S4:** Compression remains non-special at 124M non-repeating scale (`doge_chunk_gzip_tilt4x − doge_chunk_tfidf_tilt4x >= -0.005`; TF-IDF and DSIR match or beat gzip).
