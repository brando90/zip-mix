# Checkpoint: Experiment 04 Version 3 (`expt_v3`)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v3/CKPT_expt_v3.md>

- **As of:** 12-01-2026 20:50 PST
- **Run ID:** `exp04_v3_skampere1_gpu5_bf16_20261201`
- **Status:** `COMPLETE` (`48/48` runs complete, `0` failed, `0` interrupted, `0` recovered; finished `2026-12-01T16:41:59-08:00`; gate verdict: **`SUPPORTED`**; receipts in `results/measured/`)
- **PID / Session ID:** `PID 3163760` (`PGID 3163760`, `SID 3163760`, detached via `setsid nohup /usr/bin/python3 -B -u`)
- **Started at:** `2026-12-01T16:03:45-08:00` (`2026-12-02T00:03:50Z` `frozen_at`)
- **Expected finish:** `~2026-12-01 16:42–16:50 PST` (`~38–45` minutes wall-clock at measured `42.6s–51.8s` per `2,048`-step run; `~0.65–0.75` GPU-hours)
- **Hardware, model & harness:** Custom PyTorch `train.py` on `skampere1` GPU 5 (`CUDA_VISIBLE_DEVICES=5`, NVIDIA A100-SXM4-80GB, `50,803 MiB` free at launch, `1,398.8 MB` peak reserved VRAM), `bf16` autocast with `fp32` master weights; `4`-layer `d_model=256` `CausalLM` (`5,289,472` parameters, `8,388,608` final predicted tokens/run)
- **Fingerprint (`frozen_config.json`):** `5652c68ff6f453f73d1d3b1e93bdf191c2a3ae5cda77c9c51d11ec1423d066be` (`train.py` SHA-256 `4d72f7c20ad983c1...`, parent `expt_v2/train.py` SHA-256 `bb123a229af2b9c6...`)
- **Data dir:** `experiments/04_validation_guided_zipmix/expt_v2/data` (all SHA-256 digests verified against `manifest.json`)
- **Live run & log paths (gitignored):**
  - Run dir (resumable step-`256` checkpoints): `experiments/04_validation_guided_zipmix/expt_v3/runs/skampere1_bf16_20261201`
  - Log file: `experiments/04_validation_guided_zipmix/expt_v3/logs/train_skampere1_bf16_20261201.log`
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
- **Exact resume / analysis commands:**
  ```bash
  # Resume after an infrastructure interruption (up to max_recoveries=1):
  unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
  CUDA_VISIBLE_DEVICES=5 PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -u \
    experiments/04_validation_guided_zipmix/expt_v3/train.py \
    --data-dir experiments/04_validation_guided_zipmix/expt_v2/data \
    --output-dir experiments/04_validation_guided_zipmix/expt_v3/runs/skampere1_bf16_20261201 \
    --config experiments/04_validation_guided_zipmix/expt_v3/config.json --retry-failed

  # Deterministic analysis (CPU only):
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B \
    experiments/04_validation_guided_zipmix/expt_v3/analyze.py \
    --output-dir experiments/04_validation_guided_zipmix/expt_v3/runs/skampere1_bf16_20261201
  ```

## Event log

- `12-01-2026 16:00 PST`: Deterministic test suite (`4/4` in `expt_v3/test_train.py`, `16/16` CPU in `expt_v2/test_train.py`) and `16`-step `seed999` GPU 4 `bf16` smoke run (`4/4` complete, `861.9 MB` peak reserved VRAM) passed; smoke `.pt` checkpoints cleaned.
- `12-01-2026 16:03 PST`: Launched full `4 × 12 = 48`-run confirmatory replication (`seeds 6..17`) under `PID 3163760` on `skampere1` GPU 5 (`bf16`).
- `12-01-2026 16:09 PST`: Verified 5-minute progress: `7/48` runs complete (`42.6s–51.8s`/run), `zipmix_domain_bin_seed7` running at step `256/2048`, `0` failures.
- `12-01-2026 16:41 PST`: All `48/48` runs complete (`0` failed, `0` interrupted, `0` recovered); `PID 3163760` exited cleanly. Measured cost: about `0.63` GPU-hours (summed stage wall time) on one `A100-SXM4-80GB`, `bf16`.
- `12-01-2026 18:00 PST`: `analyze.py` run on the committed `results/measured/` receipts reproduces the `analysis.json` of the original `runs/skampere1_bf16_20261201/` exactly. Frozen gate `SUPPORTED`; final numbers in [`results.md`](results.md). Regenerate: `CUDA_VISIBLE_DEVICES="" python3 -B experiments/04_validation_guided_zipmix/expt_v3/analyze.py --output-dir experiments/04_validation_guided_zipmix/expt_v3/results/measured`.
