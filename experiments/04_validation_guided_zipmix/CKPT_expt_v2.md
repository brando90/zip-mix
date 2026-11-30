# Checkpoint: Experiment 04 Version 2 (`expt_v2`)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/CKPT_expt_v2.md>

- **As of:** 11-29-2026 23:56 PT
- **Run ID:** `exp04_v2_mps_fp32_20261129`
- **Status:** COMPLETE (`48/48` cells complete, `0` failed, `0` recovered, `full_clean_matrix=true`; `12,410.76s` invocation wall / `206.85 min`)
- **Hardware & config:** Local Apple Silicon MPS (`fp32`) via `experiments/04_validation_guided_zipmix/expt_v2/config_mps_fp32.json` (`8` arms × `6` seeds = `48` cells; `5.29M` params; `8,388,608` final tokens/cell; original `cuda`/`bf16` `config.json` preserved untouched)
- **Data dir:** `experiments/04_validation_guided_zipmix/expt_v2/data` (all 6 SHA-256 hashes verified against `data_manifest.json`)
- **Full run dir (gitignored, includes `.pt` checkpoints):** `experiments/04_validation_guided_zipmix/expt_v2/runs/mps_fp32_20261129`
- **Committed audited receipts:** `experiments/04_validation_guided_zipmix/expt_v2/results/measured/` (`analysis.json`, `analysis.md`, `manifest.json`, `frozen_config.json`, `paired_effects_v2.{png,pdf}`, and per-cell `metrics.json`, `mixture.json`, `heldout_nll.npz` verified by re-running `analyze.py`)
- **Regenerate analysis from committed receipts:**
  ```bash
  python3 experiments/04_validation_guided_zipmix/expt_v2/analyze.py \
    --output-dir experiments/04_validation_guided_zipmix/expt_v2/results/measured
  ```
