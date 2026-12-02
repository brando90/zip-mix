# Checkpoint: Experiment 08 (`08_tilt_dose_and_frontier_zipmix_start_01Dec2026`)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/CKPT_exp08.md>

- **As of:** 12-01-2026 20:50 PST
- **Run ID:** `exp08_skampere1_gpu2_bf16_20261201`
- **Status:** `COMPLETE` (`96/96` runs complete, `0` failed, `0` interrupted, `0` recovered; finished `2026-12-01T18:49:33-08:00`; gate verdicts: Primary=`SUPPORTED`, Q8a=`SUPPORTED`, Q8b=`SUPPORTED`; receipts in `results/measured/`)
- **PID / Session ID:** `PID 3163762` (`PGID 3163762`, `SID 3163762`, detached via `setsid nohup /usr/bin/python3 -B -u`)
- **Started at:** `2026-12-01T16:03:45-08:00` (`2026-12-02T00:03:50Z` `frozen_at`)
- **Expected finish:** `~2026-12-01 19:30–20:05 PST` (`~3.4–4.0` hours wall-clock at measured `114.2s–125.0s` per static run across `88` static runs plus `~240s–300s` per compact `doge` run across `8` `doge` runs; `~3.4–4.0` GPU-hours)
- **Hardware, model & harness:** Custom PyTorch `train.py` on `skampere1` GPU 2 (`CUDA_VISIBLE_DEVICES=2`, NVIDIA A100-SXM4-80GB, `59,054 MiB` free at launch, `1,398.8 MB` peak reserved VRAM), `bf16` autocast with `fp32` master weights; `4`-layer `d_model=256` `CausalLM` (`5,289,472` parameters, `8,388,608` final predicted tokens/run; `512` proxy steps for `doge`)
- **Fingerprint (`frozen_config.json`):** `7c9a6fc96d1590802118994a3bb2f4246dce3c27c6ff1c284f194eaf7e4f0736` (`train.py` SHA-256 `34df1d0a5f986899...`, parent `expt_v2/train.py` SHA-256 `bb123a229af2b9c6...`)
- **Data dir:** `experiments/04_validation_guided_zipmix/expt_v2/data` (all SHA-256 digests verified against `manifest.json`)
- **Live run & log paths:**
  - Run dir (resumable step-`256` checkpoints): `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/runs/skampere1_bf16_20261201`
  - Log file (gitignored via `*.log`): `experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/logs/train_skampere1_bf16_20261201.log`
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
- **Exact resume / analysis commands:**
  ```bash
  # Resume after an infrastructure interruption (up to max_recoveries=1):
  unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
  CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -u \
    experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/train.py \
    --data-dir experiments/04_validation_guided_zipmix/expt_v2/data \
    --output-dir experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/runs/skampere1_bf16_20261201 \
    --config experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/config.json --retry-failed

  # Deterministic analysis (CPU only):
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B \
    experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/analyze.py \
    --output-dir experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/runs/skampere1_bf16_20261201
  ```

## Event log

- `12-01-2026 16:02 PST`: Deterministic test suite (`23/23` in `test_exp08.py`) and `16`-step (`8`-step proxy) `seed999` GPU 3 `bf16` smoke run across all `12` variants including compact `doge` (`12/12` complete, `1,398.8 MB` peak reserved VRAM, bit-identical `train_nll` to `expt_v3` on shared methods) passed; smoke `.pt` checkpoints cleaned.
- `12-01-2026 16:03 PST`: Launched full `12 × 8 = 96`-run study (`seeds 18..25`) under `PID 3163762` on `skampere1` GPU 2 (`bf16`).
- `12-01-2026 16:09 PST`: Verified 5-minute progress: `3/96` runs complete (`114.2s–125.0s`/run), `tilt_8x_seed18` running, `0` failures.
- `12-01-2026 18:49 PST`: All `96/96` runs complete (`0` failed, `0` interrupted, `0` recovered); `PID 3163762` exited cleanly. Measured cost: about `2.74` GPU-hours (summed stage wall time) on one `A100-SXM4-80GB`, `bf16`.
- `12-01-2026 20:50 PST`: Analysis and the QA pass finished; primary gate, Q8a and Q8b `SUPPORTED` (Q8b narrowly: `65.2%` retained against a `65%` floor); prediction misses are listed in [`results.md`](results.md). `analyze.py` run on the committed `results/measured/` receipts alone reproduces the original `analysis.json`.
