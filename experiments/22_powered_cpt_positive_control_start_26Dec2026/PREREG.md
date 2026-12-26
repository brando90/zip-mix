# Pre-Registration: Experiment 22 — Powered Native-Tokenized Continual Pretraining Positive Control (`12-26-2026`)

**Status:** Pre-registered before any Sherlock data preparation or GPU training run.

## 1. Scientific Motivation & Confounds Resolved from Experiment 20
Experiment 20 (`Qwen/Qwen2.5-0.5B`, `50M` GPT-2-decoded chunks, DoGE vs uniform) suffered three limitations identified by adversarial `agy` QA:
1. **Null positive control:** `DoGE - token_proportional` moved biomedical accuracy by only `+0.08 pp [-0.42, +0.56]`, leaving zero power to discriminate among within-domain scorers.
2. **Cross-tokenizer & proxy mismatch:** Exp. 20 reused GPT-2 scores and a GPT-2 DoGE proxy, decoding and re-tokenizing chunks for Qwen2.5 with unlogged post-tokenization token counts.
3. **Macro-vs-pooled deviation:** Arm means were macro-averaged while contrasts were item-pooled without `per_seed` arrays.

## 2. Frozen Design (`15` Runs + `base_unmodified`)
- **Base model:** `Qwen/Qwen2.5-0.5B` (`bf16`, gradient checkpointing, AdamW `lr=2e-5`, cosine decay to 10%, effective batch `32 = 8 × 4`).
- **Native Qwen2.5 512-token pool:** Re-packed directly from Exp. 21's decontaminated `1.5M`-chunk pool using `Qwen/Qwen2.5-0.5B`'s native tokenizer (`vocab_size = 151,936`, stored as `int32`), yielding `~245,000+` native 512-token PubMed chunks (`PubMed Abstracts` + `PubMed Central`) and `~950,000+` native 512-token broad chunks, plus native 512-token PubMed dev (`64`), target eval (`1,024`), and broad eval (`2,048`) blocks.
- **Exact native token budget:** **`60.0M` exact native Qwen2.5 tokens/run** (`117,184` non-repeating 512-token Qwen chunks, `3,662` steps, `0.0%` repetition verified by assertion; `exact_qwen_tokens_trained` logged).
- **Zero GPT-2 proxy mismatch & strong biomedical positive control:** `target_only_flat` trains on `100%` PubMed (`60.0M` biomedical tokens) vs `token_proportional` (`20%` PubMed = `12.0M` biomedical tokens) — a `+48.0M` extra biomedical token shift (`~12×` stronger domain shift than Exp. 20's DoGE arm!).
- **Arms (`5` × `3` fresh seeds `310, 311, 312` = `15` runs + `base_unmodified`):**
  1. `token_proportional` (`20%` PubMed / `80%` broad, uniform)
  2. `target_only_flat` (`100%` PubMed, uniform within PubMed — positive control)
  3. `target_only_gzip_max_tilt4x` (`100%` PubMed, `4×` rank tilt by byte-level `chunk_gzip_max`)
  4. `target_only_tfidf_max_tilt4x` (`100%` PubMed, `4×` rank tilt by native Qwen2.5 `chunk_tfidf_max`)
  5. `target_only_dsir_tilt4x` (`100%` PubMed, `4×` rank tilt by native Qwen2.5 collision-free `chunk_dsir`: `151,936` exact unigrams + `131,072` separate bigrams)

## 3. Primary Contrasts & Metrics
Evaluated on held-out native Qwen2.5 PubMed & broad NLL plus all 5 deterministic multiple-choice benchmarks (`5,261` items: `PubMedQA`, `MedMCQA`, `MMLU-Biomedical`; `ARC-Challenge`, `HellaSwag`). **Primary downstream metric: macro-averaged biomedical accuracy (pp)** with two-way (seed × benchmark-stratified item) 95% CIs AND `per_seed` paired Student-$t_2$ 95% CIs (item-pooled reported alongside for continuity):
- `P0`: `target_only_flat - token_proportional` (positive control)
- `P1`: `target_only_gzip_max_tilt4x - target_only_tfidf_max_tilt4x`
- `P2`: `target_only_gzip_max_tilt4x - target_only_dsir_tilt4x`
- `P3a`: `target_only_tfidf_max_tilt4x - target_only_flat`
- `P3b`: `target_only_gzip_max_tilt4x - target_only_flat`
- `P3c`: `target_only_dsir_tilt4x - target_only_flat`
