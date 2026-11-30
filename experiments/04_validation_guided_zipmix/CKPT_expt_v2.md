# Checkpoint: Experiment 04 Version 2 (`expt_v2`)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/CKPT_expt_v2.md>

- **As of:** 11-29-2026 20:28 PT
- **Run ID:** `exp04_v2_mps_fp32_20261129`
- **Status:** LAUNCHED (`0/48` cells complete; ETA ~80 mins)
- **Hardware & config:** Local Apple Silicon MPS (`fp32`) via `experiments/04_validation_guided_zipmix/expt_v2/config_mps_fp32.json` (`8` arms × `6` seeds = `48` cells; `5.29M` params; `8,388,608` final tokens/cell; original `cuda`/`bf16` `config.json` preserved untouched)
- **Data dir:** `experiments/04_validation_guided_zipmix/expt_v2/data` (all 6 SHA-256 hashes verified against `data_manifest.json`)
- **Output dir (gitignored):** `experiments/04_validation_guided_zipmix/expt_v2/runs/mps_fp32_20261129`
- **Launch command:**
  ```bash
  PYTHONUNBUFFERED=1 ZIPMIX_RUN_ID=exp04_v2_mps_fp32_20261129 python3 experiments/04_validation_guided_zipmix/expt_v2/train.py \
    --data-dir experiments/04_validation_guided_zipmix/expt_v2/data \
    --output-dir experiments/04_validation_guided_zipmix/expt_v2/runs/mps_fp32_20261129 \
    --config experiments/04_validation_guided_zipmix/expt_v2/config_mps_fp32.json
  ```
- **Resume command (if interrupted):**
  ```bash
  PYTHONUNBUFFERED=1 python3 experiments/04_validation_guided_zipmix/expt_v2/train.py \
    --data-dir experiments/04_validation_guided_zipmix/expt_v2/data \
    --output-dir experiments/04_validation_guided_zipmix/expt_v2/runs/mps_fp32_20261129 \
    --config experiments/04_validation_guided_zipmix/expt_v2/config_mps_fp32.json \
    --retry-failed
  ```
