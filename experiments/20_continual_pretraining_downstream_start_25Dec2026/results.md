# Experiment 20 Results: Non-Repeating Continual Pretraining & Downstream MCQ Evaluation (12-26-2026)

**Status:** **15/15 CPT runs + `base_unmodified` complete** (`0` failures) on Stanford Sherlock `NVIDIA L40S` GPUs (Slurm job array `57075571_[300-302]`). Strictly fresh seeds `300, 301, 302`. **Verified `0.0%` chunk repetition across all 15 training runs** (`50.0M` strictly unique tokens per run).

**Pre-registration:** Committed before running in `8227470` ([PREREG.md](PREREG.md)). Unit tests (`1/1` passing): [test_exp20.py](test_exp20.py). Receipt: [results/analysis.json](results/analysis.json).

## 1. Setup & Benchmarks
- **Base Model:** `Qwen/Qwen2.5-0.5B` (`bf16`, `lr=2e-5` cosine to `2e-6`, `50M` unique non-repeating tokens from Exp 19's decontaminated 10-domain Pile pool via Efraimidis–Spirakis weighted sampling without replacement).
- **Held-Out NLL Splits:** `1,024` PubMed target blocks and `2,048` broad blocks (nats/token, lower is better).
- **Downstream Multiple-Choice Accuracy (percentage points, higher is better, deterministic length-normalized log-likelihood):**
  - **Biomedical Target (`3,089` total items):** `PubMedQA` (`pqa_labeled`, `1,000`), `MedMCQA` (`validation`, `1,000`), `MMLU-Biomedical` (`6` subjects, `1,089`).
  - **General Retention (`2,172` total items):** `ARC-Challenge` (`test`, `1,172`), `HellaSwag` (`validation`, `1,000`).

## 2. Arm Summary (3-Seed Means; `base_unmodified` is 0-Step Reference)

| Arm | Target NLL (↓) | Broad NLL (↓) | PubMedQA (%) | MedMCQA (%) | MMLU-Bio (%) | **Bio Macro (%)** | ARC-C (%) | HellaSwag (%) | **Gen Macro (%)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_unmodified` | `2.33627` | `2.31950` | `58.70` | `28.90` | `32.23` | `39.94` | `32.00` | `43.70` | `37.85` |
| `token_proportional` | `2.27494` | `2.20541` | `58.60` | `29.97` | `33.52` | `40.69` | `31.80` | `44.43` | `38.12` |
| `doge` | `2.26993` | `2.20926` | `58.60` | `30.27` | `33.46` | `40.77` | `31.63` | `44.53` | `38.08` |
| `doge_chunk_gzip_tilt4x` | `2.26952` | `2.21018` | `58.53` | `29.87` | `33.91` | `40.77` | `31.23` | `44.23` | `37.73` |
| `doge_chunk_tfidf_tilt4x` | `2.26958` | `2.21115` | `58.43` | `30.30` | `33.61` | `40.78` | `31.54` | `44.43` | `37.99` |
| `doge_chunk_dsir_tilt4x` | `2.26950` | `2.21133` | `58.10` | `30.53` | `33.64` | `40.76` | `31.51` | `44.17` | `37.84` |

## 3. Pre-Registered Contrasts (`A − B`, Two-Way `seed × block` / `seed × item` 95% CIs)

For NLL, negative favors A; for accuracy (percentage points, `pp`), positive favors A.

| ID | Contrast (`A − B`) | Target NLL Δ [2-way 95% CI] | Broad NLL Δ [2-way 95% CI] | Bio Pooled Acc Δ (pp) [2-way 95% CI] | Gen Pooled Acc Δ (pp) [2-way 95% CI] |
|---|---|---:|---:|---:|---:|
| **D1** | `doge_chunk_gzip_tilt4x − doge_chunk_tfidf_tilt4x` | `−0.00006` `[−0.00037, +0.00024]` | `−0.00097` `[−0.00143, −0.00050]` | **`+0.00`** `[−0.56, +0.55]` | `−0.26` `[−0.78, +0.26]` |
| **D2** | `doge_chunk_gzip_tilt4x − doge_chunk_dsir_tilt4x` | `+0.00001` `[−0.00030, +0.00033]` | `−0.00116` `[−0.00174, −0.00058]` | **`+0.02`** `[−0.65, +0.71]` | `−0.12` `[−0.58, +0.34]` |
| **D3a** | `doge_chunk_tfidf_tilt4x − doge` | **−0.00035** `[−0.00065, −0.00005]` | `+0.00189` `[+0.00143, +0.00237]` | `+0.01` `[−0.68, +0.71]` | `−0.09` `[−0.87, +0.60]` |
| **D3b** | `doge_chunk_gzip_tilt4x − doge` | **−0.00041** `[−0.00073, −0.00010]` | `+0.00092` `[+0.00045, +0.00142]` | `+0.01` `[−0.49, +0.52]` | `−0.35` `[−0.94, +0.18]` |
| **D3c** | `doge_chunk_dsir_tilt4x − doge` | **−0.00043** `[−0.00078, −0.00008]` | `+0.00208` `[+0.00153, +0.00266]` | `−0.01` `[−0.71, +0.66]` | `−0.23` `[−0.78, +0.29]` |
| **D4** | `doge − token_proportional` | **−0.00501** `[−0.00537, −0.00466]` | `+0.00385` `[+0.00342, +0.00427]` | `+0.08` `[−0.42, +0.56]` | `−0.05` `[−0.57, +0.48]` |

## 4. Honest Scientific Interpretation
1. **Continual pretraining works as expected:** `50M` non-repeating tokens improve `Qwen2.5-0.5B` over `base_unmodified` by `−0.067` nats/token on PubMed NLL and **`+0.83 pp`** on biomedical macro accuracy (`39.94% → 40.77%`, driven by `MedMCQA` `+1.37 pp` and `MMLU-Biomedical` `+1.23 pp`), with no general-capability forgetting (`37.85% → 38.08%`).
2. **All three within-domain scorers are indistinguishable in continual pretraining:** On top of DoGE, all three 4× tilts (`gzip`, `tfidf`, `dsir`) produce a tiny but statistically nonzero held-out PubMed NLL reduction (`−0.00035` to `−0.00043` nats/token), **tie each other to `0.00006` nats/token (`D1 = −0.00006`, `D2 = +0.00001`)**, and show **zero detectable downstream accuracy difference** (`+0.00 pp [−0.56, +0.55]` for `gzip − tfidf`; `+0.01 pp [−0.49, +0.52]` vs DoGE). At `50M` non-repeating tokens on a pretrained `0.5B` model, neither compression nor lexical tilting moves downstream MCQ accuracy beyond `±0.5 pp` noise — reinforcing that compression provides zero practical advantage over simple lexical scoring.
