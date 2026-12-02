# Zip-Mix Stage 1 Execution, QA, and Next-Step Plan (12-01-2026)

**As of:** 12-01-2026 (America/Los_Angeles)

## 1. Audit Summary & Why `expt_v4` Was Dropped Before Any Run

1. **Folder layout (`AGENTS.md` §2 & Rule 88):**
   - `experiments/04_validation_guided_zipmix/expt_v3/` — valid next `expt_vN/` setup inside existing home `04_validation_guided_zipmix` (`4` methods × `12` fresh seeds `6..17` = `48` runs).
   - `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/` — valid next free experiment number (`08_`) with active `_start_01Dec2026` suffix and no `_end_` suffix (`12` variants × `8` fresh seeds `18..25` = `96` runs).
   - **Why `experiments/04_validation_guided_zipmix/expt_v4/` was dropped (deleted cleanly before any run, no empty directory left):**
     - `expt_v4` tested the identical primary contrast (`within_domain_conditional` minus `token_proportional` on `fresh_target`) on the identical seeds `6..17` and identical `sampling_seed_offset = 10000` as `expt_v3` (duplicating the exact first-`2,048`-step block draws of `expt_v3`), while simultaneously confounding four changes at once: `5.57x` model parameters (`5.29M -> 29.48M`, `0.57` tokens/parameter under-training), `2x` steps (`1.271` corpus epochs and `3.323` PubMed epochs on the tiny `103,123`-block pilot pool, introducing multi-epoch memorization), an uncalibrated learning-rate change (`5e-4 -> 3e-4`), and doubled warmup (`100 -> 200`).
     - At `11.1x` the FLOPs of `expt_v3`, running `expt_v4` beside `expt_v3` and `Exp 08` would have exceeded the `12.0` GPU-hour budget cap without clean scientific identification. A genuine scale-up requires expanding the underlying Pile shard beyond `14,341` documents first so larger models stay sub-epoch at `>= 20` tokens/parameter, calibrating learning rate on `dev`, and using fresh seeds (`>= 26`).
2. **Pre-run fixes documented in `PROTOCOL.md` before any data existed:**
   - Created missing [`experiments/04_validation_guided_zipmix/expt_v3/PREDICTIONS.md`](../experiments/04_validation_guided_zipmix/expt_v3/PREDICTIONS.md) and expanded [`experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PREDICTIONS.md`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PREDICTIONS.md) with `ml-research-practice.md` measurement-contract tables.
   - Fixed `expt_v3/train.py` so `frozen_config.json` hashes **both** `expt_v3/train.py` and `expt_v2/train.py` (`main = _v2.main` previously hashed only `expt_v2/train.py`) and added runtime `Config.validate()` guards rejecting seeds `0..5` in `expt_v3` and seeds `< 18` in `Exp 08`.
   - Fixed `expt_v3/analyze.py` so `SUPPORTED` requires full `48/48` manifest completion (`full_matrix_complete = true`) while `NOT_SUPPORTED` evaluates once `12/12` primary-contrast seeds finish.
   - Updated `Exp 08` `PROTOCOL.md` and `analyze.py` to freeze **one single `m = 1` primary headline contrast** (`within_domain_conditional` minus `tilt_4x_shuffled` on `fresh_target`) alongside co-registered sub-gates `Q8a` (`m = 5` Holm dose-response) and `Q8b` (frontier tradeoff), added the missing `m = 6` Holm-adjusted `variant minus doge` frontier table in `analyze.py`, fixed a single-seed smoke `None` CI edge case in `evaluate_q8b_gate`, and aligned all pool `maxE` figures to exact `train.npz` `sampling_probabilities()` outputs.

## 2. Active Runs, Stage 2 Finalization, and Next Experiments (with GPU-Hours)

### Active Stage 1 Gated Runs (in flight on `skampere1`, total `~7.0–8.2` GPU-hours `<= 12.0` GPU-hour cap)

| Study | Matrix & fresh seeds | Model & harness | GPU & peak reserved VRAM | Estimated GPU-hours |
|---|---|---|---|---:|
| `04_validation_guided_zipmix/expt_v3` | `4` methods × `12` seeds (`6..17`) = `48` runs (`8,388,608` final tokens/run) | `4`-layer `d_model=256` `CausalLM` (`5,289,472` params), custom PyTorch `train.py` on `skampere1` GPU 5, `bf16` | GPU 5 (`0.86` GB reserved; `50.8` GiB free at launch) | `2.0–2.6` GPU-h |
| `08_tilt_dose_and_frontier_zipmix_start_01Dec2026` | `12` variants × `8` seeds (`18..25`) = `96` runs (`88` static + `8` compact `doge`) | `4`-layer `d_model=256` `CausalLM` (`5,289,472` params), custom PyTorch `train.py` on `skampere1` GPU 2, `bf16` | GPU 2 (`1.40` GB reserved; `59.1` GiB free at launch) | `4.8–5.6` GPU-h |

GPUs `0, 6, 7` were left completely untouched.

### Stage 2 — Post-Run Export, Deterministic Regeneration, and QA (`0.0` GPU-hours)

Once both PIDs finish (`full_matrix_complete = true` in each `manifest.json`):
1. **Export compact whitelisted receipts (`0` `.pt` files) to `results/measured/`** inside both `expt_v3/` and `08_tilt_dose_and_frontier_zipmix_start_01Dec2026/`, mirroring `expt_v2/results/measured/`: copy `frozen_config.json`, sanitized `manifest.json` (relative `metrics_file` paths, no host-private paths), and per-run `metrics.json`, `mixture.json`, and `heldout_nll.npz`.
2. **Run deterministic analysis (`no LLM, python on skampere1`) directly on `results/measured/`:**
   ```bash
   unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 \
     experiments/04_validation_guided_zipmix/expt_v3/analyze.py \
     --output-dir experiments/04_validation_guided_zipmix/expt_v3/results/measured
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 \
     experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/analyze.py \
     --output-dir experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results/measured
   ```
3. **Update live ledgers and indexes:** Fill final numbers and exact gate verdicts (`SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED`) in `expt_v3/results.md`, `08_.../results.md`, `CKPT_expt_v3.md`, `CKPT_exp08.md`, `experiments/04_validation_guided_zipmix/README.md`, `experiments/README.md`, and root `README.md`.
4. **Run independent cold QA (`plan/helpers/qa.md`):**
   - *Suggested reviewer model + effort + harness (suggestion):* **Claude Opus / Fable (`claude-fable-5-1` / `max` effort) in Claude Code** or **GPT-6 Astra (`gpt-6-astra` / `ultra` effort) in Codex CLI** (opposite model family from Gemini 4 Carbon in Antigravity CLI).

### Stage 3 — Conditional Follow-Up Experiments (only after Stage 1 verdicts & QA)

- **If `Exp 08` Q8b is `SUPPORTED` while `variant minus doge` on `fresh_broad` stays positive (`~+0.08` to `+0.11` nats):** Test a parameter-free **domain-floor or uniform-domain-prior Boltzmann mixture** (`09_domain_floor_boltzmann_zipmix_start_<DDMonYYYY>`, `6` variants × `8` fresh seeds `26..33` = `48` runs, **`~2.8` GPU-hours** on `skampere1`) to check whether preventing `DM Mathematics` / `FreeLaw` / `Github` starvation closes the remaining broad-retention gap to compact `doge` at `1.00x` static FLOPs.
- **If `expt_v3` and `Exp 08` primary gates are `SUPPORTED`:** Prepare a fresh **`100,000`-document (`~65M`-token) decontaminated Pile shard** so a `30M`-parameter `CausalLM` (`d_model=512, n_layers=8`) can train sub-epoch (`< 1.0` epoch) after a separate `dev`-only learning-rate check (**`~8.0` GPU-hours**).
- **If either primary gate lands in `NOT_ESTABLISHED` or `NOT_SUPPORTED`:** Stop scaling static within-stratum compression rank tilts in pretraining; publish the negative/null replication with equal visibility alongside `expt_v2` and do not retune gates or `K`.

## 3. What Every `PROTOCOL.md` Must Freeze Before Any Run

1. **One single primary contrast (`m = 1`):** exact candidate and baseline names, subtraction order in words (`candidate` held-out NLL minus `baseline` held-out NLL), and favorable sign (`lower NLL is better`, negative favors `candidate`).
2. **Splits, counts, and decontamination provenance:** primary evaluation split (`fresh_target` in `eval_window2.npz`, `n = 122` blocks = `15,616` tokens), broad guardrail/tradeoff split (`fresh_broad` in `eval_window2.npz`, `n = 508` blocks = `65,024` tokens), continuity splits (`eval.npz`, `128` and `512` blocks), and input SHA-256 digests.
3. **Metric and units:** per-token cross-entropy negative log-likelihood in nats per next-token prediction (`perplexity = exp(mean NLL)`).
4. **Interval, hypothesis test, and resampling unit:** `20,000`-draw paired-seed percentile bootstrap 95% confidence interval (`resampling_unit = "training_seed"`, deterministic RNG seed `20261201 + offset`), paired Student-$t$ 95% CI, exact two-sided binomial sign test, and paired-seed sign-flip permutation test; evaluation-block counts never enter the resampling denominator.
5. **Disjoint training seeds:** `expt_v3` uses `6..17`, `Exp 08` uses `18..25` (enforced in `Config.validate()`; never touching `0..5` from `expt_v1/v2`).
6. **Three-way decision gate (`SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED`):** exact numerical cutoffs on mean target diff, bootstrap CI bound, p-value (Holm-adjusted where `m > 1`), and broad retention guardrail.
7. **Failed and missing run rule:** full `expected_cells` and `expected_seeds` stay in denominators; zero deletion or imputation; `max_recoveries = 1` for infrastructure interruptions only (`numerical` nonfinite losses never retried); incomplete matrices block `SUPPORTED`.
8. **Compute & repeat budget:** equal final-training tokens (`8,388,608` per run), separate end-to-end FLOPs including proxy/reference models (`3.411e+14` for `doge` vs `2.662e+14` static), GPU-hour ceiling, and finite-pool epoch / unique-coverage / max-block-draw counts.
9. **Pre-run `PREDICTIONS.md`:** point/interval predictions and the `ml-research-practice.md` measurement contract written before any training run.

## 4. Mandatory QA Checklist Before `git commit` & `git push origin main`

1. **Numbers match raw logs and arrays:** Every number in `results.md`, `analysis.md`, `README.md`, and `CKPT_*.md` matches `metrics.json`, `heldout_nll.npz`, `training.jsonl`, and `logs/*.log`; re-running `analyze.py --output-dir .../results/measured` regenerates `analysis.json`, `analysis.md`, and plots cleanly with zero errors.
2. **Claims match frozen gates:** Every headline claim uses the exact pre-registered `SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED` gate in `PROTOCOL.md` with zero post-hoc threshold changes, zero seed pooling across `0..5` / `6..17` / `18..25`, and complete denominators (`48/48` and `96/96`).
3. **`NOT_ESTABLISHED` and `NOT_SUPPORTED` as visible as wins:** Nulls, inconclusive intervals, broad regressions, and `doge` gaps appear in the first paragraph / `TLDR` and main tables with the same prominence as positive contrasts.
4. **Full reporting tuple on every number:** Split + file, `n` (paired training seeds and evaluation blocks), metric + units (`nats/token`), direction (`lower NLL is better`), subtraction order in words, interval type + resampling unit (`20,000`-draw paired-seed bootstrap 95% CI, `training_seed`), model/architecture (`4`-layer `d_model=256` `CausalLM`, `5,289,472` params), and harness (`custom PyTorch train.py on skampere1 GPU n, bf16`, or `no LLM, python on skampere1`).
5. **Plot check:** `ax.grid(True)` called and verified on every Matplotlib data subplot (`axes_grid_checked == [True, True]`).
6. **Instruction parity & diff hygiene:** `cmp -s CLAUDE.md AGENTS.md` exits `0` (byte-identical) and `git diff --check` is empty.
7. **No frozen file edited & clean staging:** `git status` / `git diff` confirms zero edits to `.gitignore`, `expt_v1/`, `expt_v2/`, `05_`, `06_`, or `07_`; zero `__pycache__` dirs, `.pt` checkpoints, logs, or credentials staged; local orchestration directory `plan/` is **not** staged (`AGENTS.md` §1 & Rule 49 forbid new root directories on `origin/main`).
8. **Index updated in the same commit:** [`experiments/README.md`](../experiments/README.md) and [`experiments/04_validation_guided_zipmix/README.md`](../experiments/04_validation_guided_zipmix/README.md) include the new `expt_v3` and `08_tilt_dose_and_frontier_zipmix_start_01Dec2026` entries in the exact same commit using explicit pathspecs (`git add -- experiments/README.md experiments/04_validation_guided_zipmix/README.md experiments/04_validation_guided_zipmix/expt_v3/... experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/...`).

**TLDR-end:** [zip-mix: stage-1 plan] Dropped confounded `expt_v4`, hardened and smoke-tested `expt_v3` (`48` runs, seeds `6..17`, GPU 5) and `Exp 08` (`96` runs, seeds `18..25`, GPU 2) within `~7–8` GPU-hours (`<= 12` GPU-h cap), and locked the Stage 2 receipt export and cold QA checklist before any commit to `main`.
