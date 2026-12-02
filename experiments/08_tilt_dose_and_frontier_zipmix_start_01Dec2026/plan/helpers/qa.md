# Task: Cold QA Review of Zip-Mix `expt_v3` and `Exp 08` Protocols, Code, and Receipts

I want you to run a cold, adversarial QA pass on my repo `zip-mix` in a clean clone (or read-only working tree). Be exact first, fast second: read the actual files and run deterministic Python checks yourself; do not trust prose summaries. `ub9sc` and `ub9` mean ultimate brando9 scalable coworker, the assistant that works for Brando Miranda.

Before running any shell command, run:
`unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY`
Make zero paid API calls, do not edit `.gitignore`, do not create branches or PRs, and do not commit or push anything.

First read `AGENTS.md` (it wins over everything else), `README.md`, `experiments/README.md`, and `experiments/04_validation_guided_zipmix/expt_v2/PROTOCOL.md` + `expt_v2/train.py`. Then audit every file in:
1. `experiments/04_validation_guided_zipmix/expt_v3/`
2. `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/`

Check all of the following and try to break them:

1. **Data, split, and seed leakage:**
   - Verify `expt_v3` uses only fresh seeds `6..17` and `Exp 08` uses only fresh seeds `18..25`, with runtime guards that reject prior exploratory seeds `0..5` (and `0..17` for `Exp 08`).
   - Verify neither `train.py` nor `sampling_probabilities` ever reads `eval.npz` or `eval_window2.npz` before final-stage training finishes, and that `doge` touches only `train.npz` and `dev.npz` during its `512`-step proxy stage.
   - Verify `frozen_config.json` binds the SHA-256 of `config.json`, all input `.npz` arrays, the experiment's own `train.py`, and `expt_v2/train.py`.

2. **Protocol completeness and exact code match:**
   - Check that each `PROTOCOL.md` fixes one single `m = 1` primary contrast, subtraction order in words, primary split (`fresh_target` in `eval_window2.npz`, `n = 122` blocks), broad guardrail split (`fresh_broad`, `n = 508` blocks), metric and units (nats/token, lower NLL is better), `20,000`-draw paired-seed percentile bootstrap 95% CI with resampling unit = `training_seed` (never evaluation blocks), `SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED` cutoffs, failed/missing-run denominator policy, token/FLOPs/GPU-hour budget, and finite-pool repeat disclosures.
   - Check that `PREDICTIONS.md` exists in both folders, was written before measured results, and states concrete falsifiable ranges plus controls.
   - Compare every inequality (`<`, `<=`, `>`, `>=`), sign convention, bootstrap draw count (`20,000`), sign-test / Holm multiplicity (`m = 1`, `m = 5`, `m = 6`), and incomplete-denominator branch in `analyze.py` line by line against `PROTOCOL.md`. Flag any mismatch, edge-case crash (`n = 0`, `n = 1`, tied seeds, partial completion, failed reference run), or silent drop of failed runs.

3. **Mathematical invariants in `sampling_probabilities`:**
   - Verify `within_domain_conditional`, `tilt_2x`, `tilt_8x`, `tilt_16x`, and `tilt_4x_shuffled` preserve exact population `(domain, bucket)` joint masses (`< 1e-12` error), bounded within-stratum max/min weight ratio `<= K`, and that `tilt_4x_shuffled` matches `within_domain_conditional`'s exact effective sample size `1 / sum(p_i^2)` while permuting ranks inside each stratum across seeds.
   - Verify `domain_matched_zipmix` matches `zipmix_domain_bin`'s 10-domain marginals while staying uniform within each domain, and `mix_db_025/050/075` equal exact `(1 - lambda) * p_tok + lambda * p_db`, while `mix_db_050_tilt4x` tilts `4x` inside strata at the `lambda = 0.50` stratum masses.

4. **Deterministic tests, plots, and repo rules:**
   - Run `pytest -q` separately on `expt_v2/test_train.py`, `expt_v3/test_train.py`, and `08_tilt_dose_and_frontier_zipmix_start_01Dec2026/test_exp08.py` with `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`.
   - If `results/measured/` or `runs/` outputs exist, re-run `analyze.py` and verify every reported number in `results.md` / `analysis.md` matches raw `metrics.json` and `heldout_nll.npz`, `NOT_ESTABLISHED` / `NOT_SUPPORTED` and counterevidence are as visible as wins, and every number names split, `n`, metric, direction, subtraction order, interval + resampling unit, architecture, and harness.
   - Verify `ax.grid(True)` on every Matplotlib subplot, `cmp -s CLAUDE.md AGENTS.md` exits `0`, `git diff --check` is empty, no frozen file (`expt_v1/`, `expt_v2/`, `05_`–`07_`, `.gitignore`) was modified, `experiments/README.md` is updated, and no `__pycache__` or credentials exist.

Return a short results-first report opening with `VERDICT: SHIP | SHIP WITH FIXES | BLOCK`, then a numbered list of concrete `file:line` findings classified `CRITICAL` / `MAJOR` / `MINOR` with exact fixes, exact pytest output, and end with `TLDR-end: [zip-mix: qa] ...`.
