# Pre-Registration: Experiment 23 — Powered Biomedical-QA Continual Pretraining Positive Control (`12-28-2026`)

**Status:** Pre-registered before any Sherlock data preparation, scoring, or GPU training run.

## 1. Scientific Motivation
In Experiment 22 (`Qwen/Qwen2.5-0.5B`, `60.0M` exact native Qwen2.5 tokens of raw PubMed text), `P0` (`100%` vs. `20%` PubMed) delivered a massive NLL positive control (`-0.02992` nats/token), yet **inverted on zero-shot biomedical MCQ accuracy** (`-0.47` pp, `t_2 [-0.64, -0.30]`) because 100% raw-text CPT induces format and broad-distribution shift (`+0.18620` broad NLL). As identified by Round-3 adversarial `agy` QA, testing whether compression alignment beats lexical scoring on downstream task accuracy requires a **working downstream MCQ positive control** (`Q0 >= +1.5 pp`, 3/3 seeds positive, CIs $> 0$) without broad-distribution collapse.

## 2. Frozen Design (`25` Runs + `base_unmodified`)
- **Base model:** `Qwen/Qwen2.5-0.5B` (`bf16`, gradient checkpointing, AdamW `lr=2e-5`, cosine decay to 10%, effective batch `32 = 8 × 4`, single pinned `torch 2.6.0+cu124`, `transformers 4.57.6`, `datasets 4.0.0` prep / `3.6.0` eval environment on Sherlock 48/80 GB GPUs).
- **Decontaminated native Qwen2.5 512-token Bio-QA pool:**
  - **Target sources (`2` sub-domains):** `openlifescienceai/medmcqa` (`train` split, `subdom=0`) and `qiaojin/PubMedQA` (`pqa_artificial` split, `subdom=1`), formatted as natural Q&A + explanation/abstract study text and packed into exact 512-token native Qwen2.5 chunks (`int32`).
  - **Strict global decontamination:** Every candidate training/dev/eval-NLL Bio-QA document AND every reused broad-pool chunk (`--broad-pool-dir`, emitting `clean_broad_indices.npy`) is filtered against **all `5,261` held-out benchmark evaluation items** (`PubMedQA pqa_labeled`, `MedMCQA validation`, `MMLU-Biomedical` 6 subjects, `ARC-Challenge test`, `HellaSwag validation`) by exact normalized question string (`>= 3` chars), template-invariant 8-gram question/question+choices overlap, AND 13-gram full-text/context overlap (zero overlap permitted across both sources and broad pool; counts logged in `qa_pool_manifest.json`).
  - **Document-disjoint dev & eval-NLL splits:** `64` native 512-token Bio-QA dev blocks (`32` MedMCQA-train holdout + `32` PubMedQA-artificial holdout) and `1,024` eval-target NLL blocks (`512` + `512`) are packed in isolated document-disjoint buffers (zero cross-boundary document bleed), frozen first, and globally 13-gram decontaminated across both sources from the Bio-QA training pool.
  - **Broad pool:** Reuses Exp. 22's `198,721` native Qwen2.5 broad Pile chunks (further filtered via `clean_broad_indices.npy` against the global Bio-QA + benchmark index) and `1,913` broad eval blocks (`exp22_qwen_pool/`).
- **Exact native token budget:** **`30.0M` exact native Qwen2.5 tokens/run** (`58,592` non-repeating 512-token Qwen chunks, `1,831` steps, `0.0%` repetition verified by assertion).
- **Arms (`5` × `5` strictly fresh seeds `320, 321, 322, 323, 324` = `25` runs + `base_unmodified`):**
  1. `tokprop_5pct` (`5%` Bio-QA [`2.5%` MedMCQA-train + `2.5%` PubMedQA-art] / `95%` broad Pile, flat — low-target anchor)
  2. `bioqa_50_flat` (`50%` Bio-QA [`25%` MedMCQA-train + `25%` PubMedQA-art] / `50%` broad Pile, flat — powered positive control)
  3. `bioqa_50_gzip_max_tilt4x` (`50%` Bio-QA tilted $4\times$ within each sub-domain by `chunk_gzip_max` / `50%` broad Pile)
  4. `bioqa_50_tfidf_cent_tilt4x` (`50%` Bio-QA tilted $4\times$ within each sub-domain by native Qwen `chunk_tfidf_centroid` / `50%` broad Pile)
  5. `bioqa_50_dsir_tilt4x` (`50%` Bio-QA tilted $4\times$ within each sub-domain by native Qwen collision-free `chunk_dsir` [`151,665` exact unigrams + `131,072` separate bigrams, $\alpha=0.01$] / `50%` broad Pile)
  - Hard assertion verifies **exact identical `(MedMCQA-train, PubMedQA-artificial, broad)` chunk counts** across arms 2–5 on every seed (`ValueError` if either sub-domain is undersized) and `0.0%` repetition on every run.

## 3. Primary Contrasts & Pre-Registered Decision Rule
Evaluated on held-out Bio-QA & broad NLL plus all 5 deterministic zero-shot MCQ benchmarks (`5,261` items; `MMLU-Biomedical` 1,089 items is strictly out-of-source biomedical MCQ transfer). Primary downstream metric: **macro-averaged biomedical accuracy (pp)** with two-way (seed × benchmark-stratified item) 95% CIs AND `per_seed` paired Student-$t_4$ 95% CIs (plus per-benchmark breakdown including OOD `MMLU-Biomedical`):
- `Q0`: `bioqa_50_flat - tokprop_5pct` (**Positive control gate:** requires $\ge +1.5$ pp biomedical macro accuracy, 5/5 seeds positive, and both two-way & paired $t_4$ 95% CIs $> 0$.)
- `Q1`: `bioqa_50_gzip_max_tilt4x - bioqa_50_dsir_tilt4x`
- `Q2`: `bioqa_50_gzip_max_tilt4x - bioqa_50_tfidf_cent_tilt4x`
- `Q3a`: `bioqa_50_dsir_tilt4x - bioqa_50_flat`
- `Q3b`: `bioqa_50_gzip_max_tilt4x - bioqa_50_flat`
- `Q3c`: `bioqa_50_tfidf_cent_tilt4x - bioqa_50_flat`

**Decision rule:** Conditional on `Q0` passing the positive-control gate, compression alignment demonstrates a downstream advantage only if `Q1` and `Q2` are both positive with paired $t_4$ and two-way 95% CIs excluding zero.
