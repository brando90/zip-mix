# Experiment 23 Results: Powered Biomedical-QA Continual Pretraining Positive Control (`12-28-2026`)

**Status:** RUNNING (started `12-28-2026 13:50 CST`)
**Last updated:** `12-28-2026 13:50 CST`

## Phase Table

| Phase | Target / Scope | Status | Notes |
|---|---|---|---|
| Stage 0 | Pre-registration (`PREREG.md`) & unit tests (`test_exp23.py`) | DONE | Frozen before Sherlock launch |
| Stage 1 | Native Qwen2.5 Bio-QA pool prep, 13-gram decontam vs 5,261 MCQ items, and scoring (`prepare_qa_pool.py`) | PENDING | Launching on Sherlock `normal` (32 CPUs) |
| Stage 2 | `Qwen/Qwen2.5-0.5B` CPT (`30.0M` exact native Qwen tokens, 15 runs + base, seeds `320–322`) | PENDING | Launching 3 parallel 1-GPU jobs (`HPR\|LOV`) on Sherlock |
| Stage 3 | Two-way + paired-$t_2$ analysis (`analyze.py`) | PENDING | Pending Stage 2 |

**TLDR-end:** [zip-mix: Exp 23 powered Bio-QA CPT positive control] Pre-registered and unit-tested `23_powered_qa_cpt_positive_control_start_28Dec2026/`; launching Stage 1 prep/scoring and Stage 2 15-run `Qwen2.5-0.5B` CPT on Sherlock.
