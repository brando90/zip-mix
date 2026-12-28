# Experiment 23 Results: Powered Biomedical-QA Continual Pretraining Positive Control (`12-28-2026`)

**Status:** STAGED (Round-4 QA decontamination & 5-seed $t_4$ upgrades frozen before any GPU training; ready to run clean prep once Sherlock runner comes back online)
**Last updated:** `12-28-2026 14:25 CST`

## Phase Table

| Phase | Target / Scope | Status | Notes |
|---|---|---|---|
| Stage 0 | Pre-registration (`PREREG.md`) & unit tests (`test_exp23.py`, 3/3 passing) | DONE | Frozen pre-GPU with global 8/13-gram decontam, `--broad-pool-dir` audit, & 5 seeds (`320–324`, $t_4$) |
| Stage 1 | Native Qwen2.5 Bio-QA pool prep, global decontam vs 5,261 MCQ items + broad pool, and scoring (`prepare_qa_pool.py`) | STAGED | Re-run with patched `prepare_qa_pool.py --broad-pool-dir $WORK/exp22_qwen_pool` once Sherlock `sherlock-agent-bridge` restarts |
| Stage 2 | `Qwen/Qwen2.5-0.5B` CPT (`30.0M` exact native Qwen tokens, 25 runs + base, 5 seeds `320–324`) | PENDING | Submit 1-GPU jobs (`HPR\|LOV`) on Sherlock once `gpu` QOS slots open |
| Stage 3 | Two-way + paired-$t_4$ analysis (`analyze.py`) | PENDING | Pending Stage 2 |

**TLDR-end:** [zip-mix: Exp 23 powered Bio-QA CPT positive control] Pre-registered and unit-tested (`3/3` pytest) `23_powered_qa_cpt_positive_control_start_28Dec2026/` with Round-4 global decontamination and 5-seed $t_4$ power; staged for clean Sherlock Stage 1 prep and Stage 2 25-run `Qwen2.5-0.5B` CPT.
