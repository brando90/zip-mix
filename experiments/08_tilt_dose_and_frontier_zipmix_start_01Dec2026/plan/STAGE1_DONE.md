# Stage 1 Done — Zip-Mix Audit, Smoke Verification, and Gated GPU Launches (12-01-2026)

**As of:** 12-01-2026 16:10 PST

## 1. Files Created, Updated, and Removed

### Created / finalized in this session (uncommitted per QA gate)
- [`experiments/04_validation_guided_zipmix/expt_v3/PREDICTIONS.md`](../experiments/04_validation_guided_zipmix/expt_v3/PREDICTIONS.md) — pre-registered predictions and `ml-research-practice.md` measurement contract (created before any `expt_v3` run).
- [`experiments/04_validation_guided_zipmix/expt_v3/CKPT_expt_v3.md`](../experiments/04_validation_guided_zipmix/expt_v3/CKPT_expt_v3.md) — resumable checkpoint record for `PID 3163760` (GPU 5).
- [`experiments/04_validation_guided_zipmix/expt_v3/results.md`](../experiments/04_validation_guided_zipmix/expt_v3/results.md) — live `expt_v3` run ledger (`7/48` complete at 5-min check).
- [`experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/CKPT_exp08.md`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/CKPT_exp08.md) — resumable checkpoint record for `PID 3163762` (GPU 2).
- [`experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md) — live `Exp 08` run ledger (`3/96` complete at 5-min check).
- [`plan/plan.md`](plan.md) — `expt_v4` drop rationale, GPU-hour budget, frozen protocol rules, Stage 2/3 plan, and QA checklist.
- [`plan/helpers/qa.md`](helpers/qa.md) — self-contained cold QA prompt in Brando's first-person voice (including the `ub9sc` / `ub9` line).
- [`plan/STAGE1_DONE.md`](STAGE1_DONE.md) — this handoff receipt.

### Audited and hardened before any run (inherited untracked files from died session)
- [`experiments/04_validation_guided_zipmix/expt_v3/PROTOCOL.md`](../experiments/04_validation_guided_zipmix/expt_v3/PROTOCOL.md), [`README.md`](../experiments/04_validation_guided_zipmix/expt_v3/README.md), [`config.json`](../experiments/04_validation_guided_zipmix/expt_v3/config.json), [`train.py`](../experiments/04_validation_guided_zipmix/expt_v3/train.py), [`analyze.py`](../experiments/04_validation_guided_zipmix/expt_v3/analyze.py), [`test_train.py`](../experiments/04_validation_guided_zipmix/expt_v3/test_train.py).
- [`experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PROTOCOL.md`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PROTOCOL.md), [`PREDICTIONS.md`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/PREDICTIONS.md), [`README.md`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/README.md), [`config.json`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/config.json), [`train.py`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/train.py), [`analyze.py`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/analyze.py), [`test_exp08.py`](../experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/test_exp08.py).
- Index updates (only non-frozen index docs): [`experiments/README.md`](../experiments/README.md) and [`experiments/04_validation_guided_zipmix/README.md`](../experiments/04_validation_guided_zipmix/README.md).

### Removed cleanly (no empty folder left)
- `experiments/04_validation_guided_zipmix/expt_v4/` — dropped before any run (reused seeds `6..17` and confounded `5.57x` model scale, `1.27`-epoch finite-pool repetition, and an uncalibrated learning rate; documented in [`plan/plan.md`](plan.md)).
- All `__pycache__` directories and smoke `.pt` files removed (`PYTHONDONTWRITEBYTECODE=1` / `python3 -B` prevents regeneration).

## 2. Exact Launch Commands, PIDs, GPUs Used, and Expected Finish Times

GPUs `0, 6, 7` were left untouched. Pre-launch `nvidia-smi` confirmed `50,803 MiB` free on GPU 5 and `59,054 MiB` free on GPU 2 (`>= 20 GiB` threshold). Peak reserved VRAM is `1.40 GB` per process; combined compute is `~4.2–4.8` GPU-hours (`<= 12.0` GPU-hour budget cap).

### Run 1 — `experiments/04_validation_guided_zipmix/expt_v3` (`48` runs, fresh seeds `6..17`)
- **PID / Session:** `PID 3163760` (`PGID 3163760`, `SID 3163760`)
- **Run ID:** `exp04_v3_skampere1_gpu5_bf16_20261201`
- **GPU:** `skampere1` **GPU 5** (`CUDA_VISIBLE_DEVICES=5`, NVIDIA A100-SXM4-80GB, `bf16`)
- **Started:** `2026-12-01T16:03:45-08:00`
- **Expected finish:** **`2026-12-01 16:42–16:50 PST`** (`~38–45` min total at measured `42.6s–51.8s`/run; `~0.7` GPU-hours)
- **Exact launch command:**
  ```bash
  unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
  export PYTHONDONTWRITEBYTECODE=1
  CUDA_VISIBLE_DEVICES=5 ZIPMIX_RUN_ID=exp04_v3_skampere1_gpu5_bf16_20261201 \
    setsid nohup /usr/bin/python3 -B -u experiments/04_validation_guided_zipmix/expt_v3/train.py \
      --data-dir experiments/04_validation_guided_zipmix/expt_v2/data \
      --output-dir experiments/04_validation_guided_zipmix/expt_v3/runs/skampere1_bf16_20261201 \
      --config experiments/04_validation_guided_zipmix/expt_v3/config.json \
      </dev/null > experiments/04_validation_guided_zipmix/expt_v3/logs/train_skampere1_bf16_20261201.log 2>&1 &
  ```

### Run 2 — `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026` (`96` runs, fresh seeds `18..25`)
- **PID / Session:** `PID 3163762` (`PGID 3163762`, `SID 3163762`)
- **Run ID:** `exp08_skampere1_gpu2_bf16_20261201`
- **GPU:** `skampere1` **GPU 2** (`CUDA_VISIBLE_DEVICES=2`, NVIDIA A100-SXM4-80GB, `bf16`)
- **Started:** `2026-12-01T16:03:45-08:00`
- **Expected finish:** **`2026-12-01 19:30–20:05 PST`** (`~3.4–4.0` hours total at measured `114.2s–125.0s`/static run + `~250s`/compact `doge` run; `~3.6` GPU-hours)
- **Exact launch command:**
  ```bash
  unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
  export PYTHONDONTWRITEBYTECODE=1
  CUDA_VISIBLE_DEVICES=2 ZIPMIX_RUN_ID=exp08_skampere1_gpu2_bf16_20261201 \
    setsid nohup /usr/bin/python3 -B -u experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/train.py \
      --data-dir experiments/04_validation_guided_zipmix/expt_v2/data \
      --output-dir experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/runs/skampere1_bf16_20261201 \
      --config experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/config.json \
      </dev/null > experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/logs/train_skampere1_bf16_20261201.log 2>&1 &
  ```

## 3. One-Line Status Per Result (as of 5-minute check, 16:09 PST)

- **`04_validation_guided_zipmix/expt_v3`:** `RUNNING` (`7/48` runs complete on `skampere1` GPU 5 `bf16`, `4`-layer `d_model=256` `CausalLM`, `0` failed; gate=`NOT_ESTABLISHED` while in flight, with first `2/12` paired fresh seeds `6, 7` giving `within_domain_conditional` minus `token_proportional` = `-0.03444` and `-0.04405` nats/token on held-out `fresh_target` `eval_window2.npz` `n=122` blocks, lower NLL is better).
- **`08_tilt_dose_and_frontier_zipmix_start_01Dec2026`:** `RUNNING` (`3/96` runs complete on `skampere1` GPU 2 `bf16`, `4`-layer `d_model=256` `CausalLM`, `0` failed; `Primary`, `Q8a`, and `Q8b` gates=`NOT_ESTABLISHED` while in flight, with `seed18` `fresh_target` `eval_window2.npz` `n=122` NLL stepping monotonically `5.21197` (`1x`) -> `5.19593` (`2x`) -> `5.17444` (`4x`), lower NLL is better).
- **`04_validation_guided_zipmix/expt_v4`:** `DROPPED` before any run (removed cleanly; confounded `5.57x` model scale + multi-epoch pool repetition + uncalibrated LR while reusing seeds `6..17`).

**TLDR-end:** [zip-mix: stage-1 handoff] Audited protocols/predictions/code, dropped confounded `expt_v4`, passed `43` deterministic unit tests + `2` GPU `bf16` smoke runs, and verified 5-minute progress on `expt_v3` (`PID 3163760`, GPU 5, `7/48` done, ETA `~16:45 PST`) and `Exp 08` (`PID 3163762`, GPU 2, `3/96` done, ETA `~19:45 PST`), uncommitted for QA.
