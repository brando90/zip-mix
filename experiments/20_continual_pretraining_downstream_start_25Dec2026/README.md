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

## Run log (Sherlock)
- First submission (array 57068819, seeds `300..302`, `afterok` on Exp 19 seed `200`) never ran: it was cancelled with `DependencyNeverSatisfied` because Exp 19 array 57068785 seed `200` failed on a non-contiguous `targets.view(-1)` (fixed in `ada9716`; details in Exp 19's README).
- Resubmitted as array **57075571** (`zm-e20-cpt`, seeds `300..302`, first dependent `afterok:57075550_200`, which completed `0:0`): 1 GPU, 8 CPUs, 48 GB memory, 6 h limit, Slurm mail (END,FAIL) to `brando.science@gmail.com`. All three seeds were running at 12-25-2026 18:03 PST (seed 300 had finished its `token_proportional` arm). Logs: `/scratch/users/brando9/zipmix_icml2027/logs/e20_s<seed>_57075571.{out,err}`.
