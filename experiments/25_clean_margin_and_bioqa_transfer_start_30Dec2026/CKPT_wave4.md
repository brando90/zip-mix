# Experiment 25 Wave 4 checkpoint, 12-31-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/CKPT_wave4.md>

Created: 12-31-2026 00:31 CST
Last updated: 12-31-2026 15:08 CST

## Goal
Finish the registered biomedical transfer study and issue Q0–Q2 only after 25/25 cells plus the base validate.
## What ran
The coordinator verified the final five importance-resampling runs on mercury1 and matched all 20 retrieved files to their source hashes. All five sessions exited. The [registered analysis](PREREG.md) at daf1147 ran without retraining or additional spend.
## Results
The [final census](results/census.json) validated 25/25 training runs plus 1/1 base. Raising the biomedical question share from 5% to 50% improved accuracy by 1.173 percentage points on average across five paired seeds (paired 95% interval [+0.914, +1.433]). The gain fell short of the 1.5-point minimum. The [two gzip comparisons](results.md) remain descriptive.
## Stuck / blocked
None. The study is complete.
## Next steps
No further dispatch. The [runbook](RUNBOOK.md) reproduces the final analysis offline.
## Brando to-do
None.
## Log
12-31-2026 00:31 CST -- Validated 20/25 cells. Last DSIR arm still training. No downstream decision.
12-31-2026 01:13 CST -- Minute-45 cutoff. Still 20/25. Last-arm logs at step 914 or 1,371 of 1,831. Devices 4–8 remain occupied by these batches.
12-31-2026 01:17 CST -- One wrap-up harvest. Still 20/25. Seeds 320, 321, 322 and 324 at step 1,371/1,831; seed 323 at 914/1,831. Devices 4–8 remain occupied. No Q0–Q2 analysis.
12-31-2026 01:20 CST -- Final wrap-up status. Still 20/25. All five DSIR logs at step 1,371/1,831. Jobs left running. No Q0–Q2 analysis.
12-31-2026 14:58 CST -- Harvested seeds 320–324, checked the study inputs and scored the complete panel.

The [progress receipt](results/batch_progress.csv) covers the earlier 23:12 and 23:17 Pacific checks on 12-30-2026. At 23:17, logs showed step 1,371/1,831 on seeds 320, 321, 322 and 324, and step 914/1,831 on seed 323. At 23:20 all five logs showed step 1,371/1,831.

## Historical harvest command

```bash
cd "$HOME/zipmix_wave3_30Dec" || exit 1
export PYTHONPATH="/dfs/scratch0/$USER/zipmix_icml2027/venv/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1
"$HOME/.local/share/uv/python/cpython-3.12.11-linux-x86_64-gnu/bin/python3.12" src/experiments/25_*/analyze25.py harvest . census.json
```
