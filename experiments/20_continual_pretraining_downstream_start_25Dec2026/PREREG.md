# Experiment 20 Pre-Registration: Non-Repeating Continual Pretraining & Downstream Benchmark Evaluation (12-25-2026)

**Committed before running any continual pretraining or downstream evaluation.**

## 1. Motivation
All prior experiments (Exps 04–16, 17, 19) evaluate from-scratch causal language models primarily via held-out negative log-likelihood (NLL). To test whether validation-guided within-domain alignment — and the non-specialness of compression vs lexical scorers — transfers to **real downstream task accuracy** on a capable pretrained language model, Experiment 20 runs **non-repeating continual pretraining (CPT)** of `Qwen/Qwen2.5-0.5B` on `50M` strictly unique tokens (`0%` chunk repetition) targeting biomedical text (`PubMed Abstracts + PubMed Central`), and evaluates both held-out NLL and five deterministic multiple-choice benchmarks.

## 2. Frozen Design
- **Base Model:** `Qwen/Qwen2.5-0.5B` (`bf16`, cosine LR `2e-5` -> `2e-6`, 5% warmup, weight decay `0.1`, effective batch size `32` × `512` tokens = `16,384` tokens/step, `3,052` steps = `50.0M` unique non-repeating tokens).
- **Data Pool:** Exact decontaminated non-repeating 10-domain Pile pool from Experiment 19 (`1,000,000` unique 512-token chunks), sampled **without replacement** (`repetition_rate == 0.0`) using Efraimidis–Spirakis weighted sampling.
- **Arms (all matched chunk-level granularity, 3 strictly fresh seeds `300, 301, 302`):**
  - `base_unmodified` (0-step reference)
  - `token_proportional` (uniform without replacement)
  - `doge` (DoGE domain weights from Exp 19, uniform within domain without replacement)
  - `doge_chunk_gzip_tilt4x` (DoGE + 4× within-domain rank tilt on matched chunk gzip `1-NCD` max, without replacement)
  - `doge_chunk_tfidf_tilt4x` (DoGE + 4× within-domain rank tilt on matched chunk TF-IDF centroid, without replacement)
  - `doge_chunk_dsir_tilt4x` (DoGE + 4× within-domain rank tilt on matched chunk DSIR, without replacement)
- **Evaluations:**
  1. **Held-out NLL (nats/token):** `1,024` held-out PubMed blocks (target) and `2,048` held-out non-target blocks (broad).
  2. **Downstream Biomedical Accuracy (percentage points, higher is better, deterministic length-normalized log-likelihood MCQ):**
     - `PubMedQA` (`qiaojin/PubMedQA`, `pqa_labeled`, `1,000` items)
     - `MedMCQA` (`openlifescienceai/medmcqa`, `validation`, first `1,000` items)
     - `MMLU-Biomedical` (`cais/mmlu`: `anatomy`, `clinical_knowledge`, `college_biology`, `college_medicine`, `medical_genetics`, `professional_medicine`, all `1,089` test items)
     - **Primary Downstream Metric:** Macro-average accuracy across the 3 biomedical benchmarks (`3,089` total items).
  3. **Downstream General-Retention Accuracy (pp, higher is better):**
     - `ARC-Challenge` (`allenai/ai2_arc`, test, `1,172` items)
     - `HellaSwag` (`Rowan/hellaswag`, validation, first `1,000` items)

## 3. Primary Contrasts & Predictions
Report paired seed means + two-way (`seed × item`) clustered 95% CIs (20,000 draws) on both NLL and downstream accuracy (pp):
- **D1 (Compression vs Lexical on Downstream Biomedical Accuracy):** `acc(doge_chunk_gzip_tilt4x) − acc(doge_chunk_tfidf_tilt4x)` (predicted: compression does NOT beat lexical; `<= +0.5 pp`).
- **D2 (Compression vs DSIR on Downstream Biomedical Accuracy):** `acc(doge_chunk_gzip_tilt4x) − acc(doge_chunk_dsir_tilt4x)` (predicted: tie or DSIR equal/better).
- **D3 (Within-domain NLL & Downstream Gain on DoGE):** `doge_chunk_tfidf_tilt4x − doge` and `doge_chunk_gzip_tilt4x − doge` on both held-out PubMed NLL and biomedical MCQ accuracy (predicted: held-out NLL improves clearly; downstream MCQ gain may be modest `0..+2 pp` at `50M` tokens and is reported honestly without cherry-picking).
- **D4 (General Retention):** General accuracy delta vs `doge` and `base_unmodified` on `ARC-Challenge` and `HellaSwag`.
