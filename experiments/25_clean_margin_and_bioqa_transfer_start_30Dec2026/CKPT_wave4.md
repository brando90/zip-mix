# Experiment 25 Wave 4 checkpoint, 12-31-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/CKPT_wave4.md>

Created: 12-31-2026 00:31 CST
Last updated: 12-31-2026 01:22 CST

## Goal
Finish the registered biomedical transfer study and issue Q0–Q2 only after 25/25 cells plus the base validate.
## What ran
Wave 4 harvested the Wave 3 mercury1 batches. No new training was launched. No paid calls. Existing PREREG at daf1147 remains the freeze.
## Results
20/25 training cells plus 1/1 base validated. Missing: the five `bioqa_50_dsir_tilt4x` seeds 320–324. Decision remains unset. No partial contrast is reported. The [progress receipt](results/batch_progress.csv) records the 23:12 Pacific cutoff and a later 23:17 Pacific harvest. At 23:17 Pacific, logs showed step 1,371/1,831 on seeds 320, 321, 322 and 324, and step 914/1,831 on seed 323. At 23:20 Pacific all five last-arm logs were at step 1,371/1,831.
## Stuck / blocked
Five finite tmux sessions `zm25_320`–`zm25_324` still train the last arm on mercury1 devices 4–8. Minute-45 polling stopped.
## Next steps
[p 9/10] Harvest finished cells at any time with the command below. Copy completed directories into `results/runs/`. Run the registered Q0–Q2 analysis only when 25/25 cells plus the base validate. Do not start a second writer.
## Brando to-do
None.
## Log
12-31-2026 00:31 CST -- Validated 20/25 cells. Last DSIR arm still training. No downstream decision.
12-31-2026 01:13 CST -- Minute-45 cutoff. Still 20/25. Last-arm logs at step 914 or 1,371 of 1,831. Devices 4–8 remain occupied by these batches.
12-31-2026 01:17 CST -- One wrap-up harvest. Still 20/25. Seeds 320, 321, 322 and 324 at step 1,371/1,831; seed 323 at 914/1,831. Devices 4–8 remain occupied. No Q0–Q2 analysis.
12-31-2026 01:20 CST -- Final wrap-up status. Still 20/25. All five DSIR logs at step 1,371/1,831. Jobs left running. No Q0–Q2 analysis.

## Harvest command

```bash
cd "$HOME/zipmix_wave3_30Dec" || exit 1
export PYTHONPATH="/dfs/scratch0/$USER/zipmix_icml2027/venv/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1
"$HOME/.local/share/uv/python/cpython-3.12.11-linux-x86_64-gnu/bin/python3.12" src/experiments/25_*/analyze25.py harvest . census.json
```
