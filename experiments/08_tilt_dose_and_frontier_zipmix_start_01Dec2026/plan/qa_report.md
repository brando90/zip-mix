# Cold Adversarial QA Report — Zip-Mix `expt_v3` and `Exp 08` (12-01-2026)

**VERDICT: SHIP WITH FIXES**

**As of:** 12-01-2026 (America/Los_Angeles)
**QA reviewer model & harness:** Gemini 4 Carbon (Medium effort) in Antigravity CLI; deterministic checks executed via local CPU Python (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B`, zero paid application programming interface (API) calls).

## Executive Summary

All **144 measured graphics processing unit (GPU) training runs** (`48/48` in `experiments/04_validation_guided_zipmix/expt_v3` across fresh seeds `6..17`, and `96/96` in `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026` across fresh seeds `18..25`) are **scientifically valid, uncontaminated, and deterministically reproducible** from `results/measured/` with zero GPU re-runs required:
- **Zero data, split, or seed leakage:** Runtime seed guards reject prior exploratory seeds (`0..5` in `expt_v3`, `0..17` in `Exp 08`). `eval.npz` and `eval_window2.npz` are hashed as raw bytes at startup for `frozen_config.json` identity binding and are never deserialized (`np.load`) until `evaluate()` runs after all `2,048` final training steps (`8,388,608` optimizer tokens) complete under `@torch.no_grad()`. Domain Reweighting with Generalization Estimation (`doge`) touches only `train.npz` and `dev.npz` (`64` biomedical development blocks) during its `512`-step proxy stage.
- **Cryptographic provenance intact:** Recomputed Secure Hash Algorithm 256-bit (SHA-256) `fingerprint` digests match `frozen_config.json` and every `metrics.json` (`5652c68ff6f453f7...` for `expt_v3`, `7c9a6fc96d159080...` for `Exp 08`), binding `config.json` fields, all four `.npz` arrays against `expt_v2/data/manifest.json`, each study's `train.py`, and `expt_v2/train.py`. Both `PREDICTIONS.md` files carry pre-launch filesystem modification times (`15:54:12` and `15:56:29 PST`) strictly preceding `frozen_at` (`16:03:50 PST`).
- **Mathematical invariants exact (`< 1e-12` tolerance) on real `train.npz` (`103,123` blocks, `62` nonempty strata):** `tilt_2x`, `within_domain_conditional` (`4x`), `tilt_8x`, `tilt_16x`, and `tilt_4x_shuffled` preserve exact population `(domain, compression_bin)` joint masses (`max_err <= 2.78e-17`) and bounded within-stratum `max/min <= K`. `tilt_4x_shuffled` matches `within_domain_conditional`'s exact effective sample size (`N_eff / N = 86.5697%`, discrepancy `< 1e-12`) across all seeds `18..25` while permuting within-stratum ranks across seeds. `domain_matched_zipmix` matches `zipmix_domain_bin`'s 10-domain marginals (`max_err = 5.55e-17`) with zero within-domain variance. `mix_db_025/050/075` match `(1 - lambda) * p_tok + lambda * p_db` to `L1 <= 1.67e-16`, and `mix_db_050_tilt4x` preserves `mix_db_050` stratum masses (`max_err = 2.78e-17`) with `<= 4.0x` within-stratum tilt (`3.9988x`). Every pool coverage and maximum-draw figure in both `PROTOCOL.md` tables matches `train.npz` to the last printed digit.
- **Frozen verdicts verified:** Non-destructive re-execution of `analyze.py` on copies of `results/measured/` reproduces `results/measured/analysis.json`, `results/measured/analysis.md`, and `runs/skampere1_bf16_20261201/analysis.json` identically (`expt_v3` primary gate = `SUPPORTED`, `-0.03718` nats/token, `12/12` seeds; `Exp 08` Primary = `SUPPORTED` `-0.03879`, `Q8a` = `SUPPORTED`, `Q8b` = `SUPPORTED` at `65.17%` target retention vs `65%` floor), with `ax.grid(True)` verified on all subplots (`axes_grid_checked == [True, True]`).

**Why `SHIP WITH FIXES` (do not commit as-is):** Two **`CRITICAL`** repository-staging/layout violations (`6.3 GB` of unignored `.pt` checkpoints under `Exp 08/runs/` and the untracked `plan/` root directory violating `AGENTS.md:29`), six **`MAJOR`** code/reporting defects (two-sided sign-test wrong-direction bug in `evaluate_q8b_gate`, duplicate bootstrap random-number-generator (RNG) offsets printing two different 95% confidence intervals (CIs) for the same contrast in `Exp 08/results/measured/analysis.md`, factual misstatement of the Q8a broad clause in `Exp 08/results.md:14`, omitted `PREDICTIONS.md` miss disclosures in `expt_v3/results.md`, omitted promised continuity `eval.npz` splits in `Exp 08`, and stale `195`-run totals in `experiments/README.md:5` and root `README.md:5`), and four **`MINOR`** edge-case/ledger issues must be resolved before staging and pushing to `origin/main`.

---

## Ranked Findings (`CRITICAL` -> `MAJOR` -> `MINOR`)

### CRITICAL Findings (block `git add` / `git commit` until resolved)

1. **`CRITICAL` — `6.3 GB` (`104` `.pt` model checkpoints) and `.pid` / `.writer.lock` artifacts are unignored in the Git working tree.**
   - **Location:** `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/runs/skampere1_bf16_20261201/` (`96` `final_checkpoint.pt` + `8` `proxy_checkpoint.pt` = `6.3 GB`, plus `.writer.lock`), `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/logs/train_skampere1_bf16_20261201.pid`, `experiments/04_validation_guided_zipmix/expt_v3/logs/train_skampere1_bf16_20261201.pid`, and `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md:57`.
   - **Problem:** Root `.gitignore` does not ignore `*.pt`, `runs/`, `*.pid`, or `.writer.lock`. Whereas `04_validation_guided_zipmix/.gitignore` (`lines 1-8`) and `05_`–`07_` each define a folder-local `.gitignore` excluding `runs/` and `*.pt`, `08_tilt_dose_and_frontier_zipmix_start_01Dec2026/` has **no** local `.gitignore`. Consequently, `git status -uall` currently surfaces all `104` `.pt` files (`6.3 GB`) as untracked files ready to be staged if a directory pathspec is used, contradicting `AGENTS.md:28` (*"Raw corpora, model weights, checkpoints, and private host details stay gitignored or in an explicitly linked private store"*) and `Exp 08/results.md:57`.
   - **Exact fix:** Without touching root `.gitignore` (`AGENTS.md:47`), either relocate `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/runs/` and both `logs/*.pid` files to an outside-repo node-local directory (`/lfs/skampere1/0/brando9/...`) before committing, or (with Brando's approval) add `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/.gitignore` mirroring `04_validation_guided_zipmix/.gitignore`, and stage strictly explicit file pathspecs (`PROTOCOL.md`, `PREDICTIONS.md`, `README.md`, `config.json`, `train.py`, `analyze.py`, `test_exp08.py`, `CKPT_exp08.md`, `results.md`, `results/measured/`). Verify `git diff --cached --name-only | grep -E '\.(pt|pid|lock|log)$'` is empty before committing.

2. **`CRITICAL` — Untracked `plan/` directory at repository root violates the no-new-root-directory rule.**
   - **Location:** `plan/` (`plan/plan.md`, `plan/STAGE1_DONE.md`, `plan/helpers/qa.md`, `plan/qa_report.md`) vs `AGENTS.md:29`.
   - **Problem:** `AGENTS.md:29` explicitly states: *"Do not add a new root directory. New experiment material goes under `experiments/`."* (reinforcing `~/agents-config/rules/research.md` Trigger Rule 49). `plan/` currently sits untracked and unignored at the repository root.
   - **Exact fix:** Do not stage `plan/`. Before committing to `main`, move any permanent QA/audit receipt that should live in Git into `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/qa/` or `experiments/04_validation_guided_zipmix/qa/` (matching `experiments/04_validation_guided_zipmix/qa/opus55_max_review.md`), move ephemeral planning scratch to `<appDataDir>/brain/.../scratch/`, and delete the root `plan/` directory so `git status` is clean.

---

### MAJOR Findings (code correctness, protocol match, and result accuracy)

3. **`MAJOR` — `evaluate_q8b_gate` (`cond3`) uses a two-sided binomial sign test without checking sign counts or upper CI bound, allowing wrong-direction outliers to trigger false `SUPPORTED`.**
   - **Location:** `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/analyze.py:182-187` (via `expt_v3/analyze.py:97-100`).
   - **Problem:** `paired_summary` computes `binomtest(int((nonzero < 0).sum()), len(nonzero), p=0.5, alternative="two-sided")`, which is symmetric around `0.5`. Unlike `evaluate_confirmatory_gate` and `evaluate_q8a_gate` (which also require `ci95_boot20k[1] < 0.0`), `cond3` checks only `convex_t["mean"] < 0.0 and convex_t["p_value_sign_test"] < 0.05` (and same on `convex_b`). Adversarial test confirmed: with `12` seeds where `10/12` seeds lie **above** the linear chord (`+0.01`, concave/unfavorable) and `2/12` outlier seeds lie at `-0.15`, `mean = -0.0167 < 0.0` and two-sided `binomtest(2, 12, 0.5).pvalue = 0.03857 < 0.05`, causing `evaluate_q8b_gate` to return **`SUPPORTED`** when `10/12` seeds failed! (Does not change the measured `Exp 08` verdict because `8/8` measured seeds are strictly negative on both splits.)
   - **Exact fix:** In `Exp 08/analyze.py:182-187`, add `and convex_t["negative_seed_count"] > convex_t["positive_seed_count"] and convex_t["ci95_boot20k"][1] < 0.0` (and identically for `convex_b`), and add `primary_target["negative_seed_count"] > primary_target["positive_seed_count"]` to `expt_v3/analyze.py:162` and `Exp 08/analyze.py:92-108` (`shuf_pass` / `any_dose_pass`), plus a regression test in `test_exp08.py`.

4. **`MAJOR` — Duplicate paired-contrast calls with different bootstrap RNG offsets produce conflicting 95% CIs for identical contrasts inside `Exp 08` `analysis.md` and `analysis.json`.**
   - **Location:** `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/analyze.py:150-153, 394-395, 422-423` and `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results/measured/analysis.md:14-17, 30-33`.
   - **Problem:** `Exp 08/analyze.py` computes `arm minus token_proportional` three separate times with different `rng_offset` values: `1000 + idx` / `1100 + idx` in `q8a_target` / `q8a_broad`, `2000 + idx` / `2100 + idx` in `vs_tok_target` / `vs_tok_broad`, and `501..504` inside `evaluate_q8b_gate`. As a result, `Exp 08/results/measured/analysis.md` prints **different 20,000-draw bootstrap 95% CIs for the exact same paired differences** 15 lines apart:
     - `tilt_2x - token_proportional` (`fresh_target`): `[-0.02804, -0.01327]` (`line 14`) vs `[-0.02798, -0.01330]` (`line 30`).
     - `within_domain_conditional - token_proportional`: `[-0.04180, -0.03121]` (`line 15`) vs `[-0.04176, -0.03143]` (`line 31`).
     - `tilt_8x - token_proportional`: `[-0.05056, -0.04313]` (`line 16`) vs `[-0.05056, -0.04333]` (`line 32`).
     - `tilt_16x - token_proportional`: `[-0.07023, -0.05019]` (`line 17`) vs `[-0.07010, -0.05029]` (`line 33`).
     - `mix_db_050_tilt4x - token_proportional` (`fresh_broad`): `[+0.05969, +0.07098]` in `q8b_gate` (`results.md:15`) vs `[+0.05980, +0.07105]` in `variant_minus_token_proportional.broad`.
   - **Exact fix:** Compute each `(candidate, baseline, split)` paired summary **once** with a canonical deterministic `rng_offset` in `analyze()` and reuse that single dictionary in `q8a_target`, `q8a_broad`, `evaluate_q8b_gate`, and `variant_minus_token_proportional`, then regenerate `Exp 08/results/measured/analysis.json` and `analysis.md` after Brando authorizes post-QA receipt refresh.

5. **`MAJOR` — Factual misstatement of the Q8a broad guardrail clause in `Exp 08/results.md:14`.**
   - **Location:** `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md:14` vs `PROTOCOL.md:58` and `analyze.py:106`.
   - **Problem:** `Exp 08/results.md:14` states: *"`16x` is over the `+0.010` broad guard; `2x` is the one dose that passes the 'beats `token_proportional` without broad regression' clause"*. In `PROTOCOL.md:58` and `analyze.py:106`, that clause is defined as `fresh_broad` mean diff `<= +0.010` nats/token (not `<= 0.0`). **Three** doses pass the frozen Q8a clause: `tilt_2x` (`-0.00216 <= +0.010`), `within_domain_conditional` (`4x`, `+0.00502 <= +0.010`), and `tilt_8x` (`+0.00739 <= +0.010`); only `tilt_16x` (`+0.01491 > +0.010`) exceeds it (`2x` is merely the only dose with point-estimate negative broad change `< 0.0`).
   - **Exact fix:** Update `Exp 08/results.md:14` to state accurately that `2x`, `4x`, and `8x` all pass the frozen `<= +0.010` broad guardrail clause (`2x` is the only dose with point-estimate broad diff `< 0.0`, while `4x` `+0.00502`'s 95% CI `[+0.00035, +0.00941]` and `8x` `+0.00739`'s CI `[+0.00253, +0.01122]` show small positive broad costs inside `+0.010`, and `16x` `+0.01491` exceeds `+0.010`).

6. **`MAJOR` — `expt_v3/results.md` omits `PREDICTIONS.md` comparison (leaving two interval misses unstated), and `Exp 08/results.md` omits two secondary `PREDICTIONS.md` misses.**
   - **Location:** `experiments/04_validation_guided_zipmix/expt_v3/results.md:9-38` vs `expt_v3/PREDICTIONS.md:15, 26, 28`; and `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md:18-35` vs `Exp 08/PREDICTIONS.md:41, 48`.
   - **Problem:**
     - `expt_v3/PREDICTIONS.md` predicted `within_domain_conditional minus token_proportional` on `fresh_target` in **`-0.025` to `-0.036`** nats/token (`lines 15, 26`), whereas measured was **`-0.03718`** (outside the predicted range by `-0.00118` nats in the stronger direction); and predicted `zipmix_domain_bin minus domain_matched_zipmix` on `fresh_broad` in **`+0.002` to `+0.010`** (`line 28`), whereas measured was **`-0.00237`** (`[-0.00688, +0.00221]`, opposite sign). `expt_v3/results.md` contains no `Predictions versus outcome` section at all.
     - `Exp 08/results.md:20-34` commendably discloses 5 misses (`tilt_16x`, `mix_db_025/050/075/050_tilt4x` target gains, target chord `-0.03443`, and `65.2%` retention), but omits that `mix_db_050_tilt4x minus doge` on `fresh_target` (`+0.13226`) missed the `+0.09` to `+0.12` range in `PREDICTIONS.md:48` and that `mix_db_050_tilt4x`'s broad regression cut (`71.9%`, i.e., `1 - 0.2812`) slightly missed the parenthetical `~73–83%` cut in `PREDICTIONS.md:41`.
   - **Exact fix:** Add a concise `## Predictions versus outcome` section to `expt_v3/results.md` stating all hits and both interval misses plainly, and append the two secondary misses (`+0.13226` vs `+0.09..+0.12` vs `doge` target; `71.9%` vs `73–83%` broad regression cut) to `Exp 08/results.md:34`.

7. **`MAJOR` — `Exp 08` omits continuity `eval.npz` (`target` `n = 128`, `broad` `n = 512`) co-reporting promised in `PROTOCOL.md:48`.**
   - **Location:** `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PROTOCOL.md:48` vs `Exp 08/analyze.py:394-426, 483-522` and `Exp 08/results.md`.
   - **Problem:** `Exp 08/PROTOCOL.md:48` specifies *"with continuity `target` (`n = 128`) and `broad` (`n = 512`) co-reported."* While `Exp 08/analyze.py:370-376` stores per-arm `target_nll` and `broad_nll` in `analysis.json`, it computes zero paired contrasts on `target` or `broad` and omits both continuity splits completely from `analysis.md` and `Exp 08/results.md`.
   - **Exact fix:** Add continuity `target` (`eval.npz`, `n = 128`) and `broad` (`eval.npz`, `n = 512`) paired contrast summaries in `Exp 08/analyze.py` and report at least the headline contrast (`within_domain_conditional minus tilt_4x_shuffled`) and per-variant continuity `target`/`broad` table or summary row in `Exp 08/results.md` and `analysis.md`.

8. **`MAJOR` — Stale `195`-run total in `experiments/README.md:5` TLDR, un-updated root `README.md:5, 45`, and stale `In progress` / `Structure` rows in `experiments/04_validation_guided_zipmix/README.md`.**
   - **Location:** `experiments/README.md:5`, `README.md:5, 43-52`, and `experiments/04_validation_guided_zipmix/README.md:7, 26-28, 37-46`.
   - **Problem:**
     - `experiments/README.md` adds `expt_v3` (`48/48`) and `Exp 08` (`96/96`) in table rows `13` and `18`, yet its own `TLDR` at `line 5` still reads *"All `195` training runs across Experiments 04 (`v1` + `v2`), 05, 06, 07..."* instead of `339` runs (`195 + 48 + 96`) and omits both new results.
     - Root `README.md:5, 45` (`AGENTS.md:22`: *"Measured outcomes live in `README.md` and `experiments/README.md`"*) was not updated at all (`195` runs, no `expt_v3` or `Exp 08` row).
     - `experiments/04_validation_guided_zipmix/README.md:26-28` still lists data preparation and training implementation as `In progress`, and `Structure` (`lines 37-46`) lists only `expt_v1/`, omitting `expt_v2/` and `expt_v3/`.
   - **Exact fix:** Update `experiments/README.md:5` and root `README.md:5, 45` to `339` completed runs across `Experiments 04–08` (keeping counterevidence — `zipmix_domain_bin` null over `domain_matched_zipmix` and `doge` broad superiority — equally visible in the TLDR), and update `experiments/04_validation_guided_zipmix/README.md:26-28, 37-46`.

---

### MINOR Findings (edge-case guards, 1-ULP rounding, and checkpoint log hygiene)

9. **`MINOR` — `evaluate_q8a_gate` lacks `expected_seeds < 2` guard (`n = 1` misclassified as `NOT_SUPPORTED`), and Q8a/Q8b sub-gates do not check `full_matrix_complete` (`96/96`).**
   - **Location:** `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/analyze.py:77-128, 131-140` vs `Exp 08/PROTOCOL.md:49` and `expt_v3/analyze.py:98, 162`.
   - **Problem:**
     - On `expected_seeds = 1` (`ci95_boot20k is None`), `evaluate_confirmatory_gate` and `evaluate_q8b_gate` return `NOT_ESTABLISHED` (`complete_denominator=False`), whereas `evaluate_q8a_gate` falls through to `line 118` and returns `NOT_SUPPORTED` (`complete_denominator=True`).
     - `Exp 08/PROTOCOL.md:49` states *"All `96` runs stay in `expected_cells`... Incomplete denominators block `SUPPORTED`"*, whereas `evaluate_q8a_gate` checks only `48/48` Q8a runs and `evaluate_q8b_gate` checks only `56/56` Q8b runs.
     - In `expt_v3/analyze.py:98, 162`, if `6/12` seeds are negative and `6/12` are exact `0.0` ties, `binomtest(6, 6, 0.5)` gives `p = 0.03125 < 0.05` (`SUPPORTED`) despite `< 10/12` negative seeds (`expt_v3/PROTOCOL.md:61`).
   - **Exact fix:** Add `or expected_seeds < 2` to `evaluate_q8a_gate` (`line 78`), pass `full_matrix_complete` into `evaluate_q8a_gate` and `evaluate_q8b_gate` (blocking `SUPPORTED` if `not full_matrix_complete`, matching `evaluate_confirmatory_gate`), and require `negative_seed_count >= 10` (or `binomtest` with ties conservatively counted in the trial denominator) if exact-count ties are unintended.

10. **`MINOR` — 1-ULP (`0.00001`) manual rounding discrepancies and missing CIs/p-values in `Exp 08/results.md:20-34`.**
    - **Location:** `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md:26, 27, 30, 34`.
    - **Problem:** Subtracting 5-decimal-rounded per-variant means in `results.md` yielded `+0.00064` (`tilt_4x_shuffled`), `+0.02202` (`mix_db_025`), and `+0.23282` (`zipmix_domain_bin`) on `fresh_broad`, whereas the exact paired-seed means in `analysis.json` (`variant_minus_token_proportional.broad`) round to **`+0.00063`** (`+0.000632`), **`+0.02201`** (`+0.022015`), and **`+0.23281`** (`+0.232811`). Table rows `22-32` also report bare point differences without their 20,000-draw seed-bootstrap 95% CIs (`AGENTS.md` §4 / Hard Rule 11).
    - **Exact fix:** Replace those three entries with the exact paired values from `analysis.json` (`+0.00063`, `+0.02201`, `+0.23281`), include `[lo, hi]` 20k seed-bootstrap 95% CIs, and delete the workaround note in `results.md:34`.

11. **`MINOR` — `CKPT_expt_v3.md` and `CKPT_exp08.md` omit completion lines in `## Event log`, retain stale GPU-hour estimates, and `Exp 08/results/measured/analysis.md` omits split file/block counts.**
    - **Location:** `experiments/04_validation_guided_zipmix/expt_v3/CKPT_expt_v3.md:10, 39-48`, `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/CKPT_exp08.md:10, 39-48`, and `Exp 08/analyze.py:440, 483-522`.
    - **Problem:** Both `CKPT` headers mark `Status: COMPLETE` (`20:50 PST`), yet both `## Event log` sections end at `16:09 PST` (`7/48` and `3/96` in flight, missing the completion log line required by Trigger Rule 44). Actual summed GPU wall-clock in `metrics.json` was `0.635` GPU-hours (`38.1` min) for `expt_v3` and `2.761` GPU-hours (`165.6` min; static `57.9s–125.5s`, `doge` `157.4s–260.0s`) for `Exp 08` vs `~3.4–4.0` GPU-hours in `CKPT_exp08.md:10`. Also `Exp 08/analyze.py:483-522` (`analysis.md`) never names `eval_window2.npz` or block counts `n = 122` / `n = 508` and omits `n_heads=4, d_ff=1024, 5,289,472 params` in `harness_desc` (`line 440`).
    - **Exact fix:** Append the `16:41 PST` (`48/48`) and `18:49 PST` (`96/96`) completion lines to each `CKPT_*.md` event log, record measured GPU-hours alongside the pre-launch estimate, add the `results/measured` analysis command beside `runs/...`, and include `(eval_window2.npz, n=122 blocks)` / `(eval_window2.npz, n=508 blocks)` and full architecture metadata in `Exp 08/analyze.py`.

12. **`MINOR` — `expt_v3/train.py:67` seed guard checks `{0..5}` set intersection rather than `< 6`, and `frozen_config.json` hashes parsed `asdict(cfg)` without recording raw `config.json` file SHA-256.**
    - **Location:** `experiments/04_validation_guided_zipmix/expt_v3/train.py:67, 108-113` and `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/train.py:90, 223-228`.
    - **Problem:** `expt_v3/train.py:67` checks `set(self.seeds) & {0, 1, 2, 3, 4, 5}`, which rejects `0..5` as tested but would allow negative seeds (`-1`) or booleans (`True == 1` caught only because `1 in {0..5}`, whereas `False` caught; in `Exp 08`, `s < 18` catches negatives, though `isinstance(True, int)` is `True` in Python). Also `frozen_config.json` binds `asdict(cfg)` inside `fingerprint` (cryptographically locking every parsed hyperparameter) rather than storing a separate `config_file_sha256: sha256(args.config)` field.
    - **Exact fix:** Change seed validation to `[s for s in self.seeds if isinstance(s, bool) or not isinstance(s, int) or s < MIN_SEED]` (`MIN_SEED = 6` in `expt_v3`, `18` in `Exp 08`). Note: do **not** alter `identity` keys in `frozen_config.json` for already-completed `expt_v3` / `Exp 08` runs, as changing `identity` would invalidate the frozen `fingerprint` bound in all `144` `metrics.json` receipts.

---

## Deterministic Verification Log (`no LLM, python on skampere1`)

### 1. Pytest Suites (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`)

- `experiments/04_validation_guided_zipmix/expt_v2/test_train.py`:
  ```text
  ................s                                                        [100%]
  16 passed, 1 skipped in 12.14s
  ```
- `experiments/04_validation_guided_zipmix/expt_v3/test_train.py`:
  ```text
  ....                                                                     [100%]
  4 passed, 1 warning in 15.69s
  ```
- `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/test_exp08.py`:
  ```text
  .......................                                                  [100%]
  23 passed, 1 warning in 14.67s
  ```
  *(Note: the single `UserWarning` in `expt_v3` and `Exp 08` is an environment Matplotlib `Axes3D` import warning from system vs user `site-packages`, unrelated to repository code.)*

### 2. Receipt Regeneration, Mathematical Invariants, and Repo Hygiene Checks

- **Non-destructive `analyze.py` regeneration on copies of `results/measured/`:**
  - `expt_v3`: regenerated `analysis.json` == `results/measured/analysis.json` == `runs/skampere1_bf16_20261201/analysis.json` (`True`); `analysis.md` byte-identical (`True`); `axes_grid_checked == [True, True]`.
  - `Exp 08`: regenerated `analysis.json` == `results/measured/analysis.json` == `runs/skampere1_bf16_20261201/analysis.json` (`True`); `analysis.md` byte-identical (`True`); `axes_grid_checked == [True, True]`.
- **Instruction parity & diff hygiene:**
  - `cmp -s CLAUDE.md AGENTS.md` -> exit code `0` (byte-identical).
  - `git diff --check` -> empty (exit code `0`).
  - Frozen directories (`expt_v1/`, `expt_v2/`, `05_`, `06_`, `07_`, `.gitignore`, `AGENTS.md`, `CLAUDE.md`) -> `0` modified/untracked files.
  - Bytecode & secret scan -> `0` `__pycache__` or `.pyc` files; `0` API keys or credentials found.

## Suggested Next-Step Hand-Off (Suggestion)

- **Task:** Apply QA fixes (`CRITICAL` #1–#2 staging/layout cleanup, `MAJOR` #3–#8 `analyze.py` & Markdown/index updates, `MINOR` #9–#12), re-run deterministic CPU tests and `analyze.py` on `Exp 08/results/measured/`, verify staged file list has zero `.pt`/`plan/`/secret files, and commit/push to `origin/main`.
- **Suggested model + effort + harness (suggestion):** **Claude Fable / Opus (`claude-fable-5-1`, `high` effort) in Claude Code** or **Gemini 4 Carbon (`high` effort) in Antigravity CLI**.

**TLDR-end:** [zip-mix: qa] `VERDICT: SHIP WITH FIXES` — all `144` measured runs (`48/48` `expt_v3` seeds `6..17`, `96/96` `Exp 08` seeds `18..25`), `sampling_probabilities` invariants (`< 1e-12`), `frozen_config.json` hashes, and `SUPPORTED` gate verdicts reproduce cleanly with `43` passing CPU tests (`0` GPU re-runs needed), but `2` `CRITICAL` (`6.3 GB` unignored `Exp 08/runs/*.pt` checkpoints; root `plan/` directory violating `AGENTS.md:29`), `6` `MAJOR`, and `4` `MINOR` analyzer/reporting/index fixes are required before committing to `main`.
