# Experiment 20: Non-Repeating Continual Pretraining & Downstream Benchmark Evaluation

**Started:** 12-25-2026 (America/Los_Angeles)
**Compute:** Sherlock GPU (`sbatch`, 3 parallel GPU jobs, 1 per seed `300..302`).

## Purpose
Tests whether validation-guided within-domain alignment and compression non-specialness transfer from held-out NLL to **real downstream multiple-choice accuracy** (`PubMedQA`, `MedMCQA`, `MMLU-Biomedical`, plus general retention on `ARC-Challenge` and `HellaSwag`) when continually pretraining `Qwen/Qwen2.5-0.5B` on `50M` strictly non-repeating tokens (`0%` chunk repetition).

## Files
- [PREREG.md](PREREG.md): Frozen hypotheses, benchmarks, contrasts (D1–D4), and predictions.
- [eval_downstream.py](eval_downstream.py): Deterministic length-normalized log-likelihood MCQ evaluator saving per-item boolean predictions (`downstream_preds.npz`) for exact two-way (`seed × item`) bootstrap CIs.
- [train_cpt.py](train_cpt.py): `Qwen/Qwen2.5-0.5B` non-repeating CPT trainer (reusing Exp 19's decontaminated 10-domain pool and Efraimidis–Spirakis sampler without replacement).
- [analyze.py](analyze.py): Paired seed + two-way (`seed × item` / `seed × block`) 95% CIs for NLL and downstream accuracy (pp).
- [test_exp20.py](test_exp20.py): Deterministic unit tests.
