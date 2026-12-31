# Experiment 25 checkpoint, 12-30-2026

Created: 12-30-2026 18:29 CST
Last updated: 12-30-2026 18:55 CST

## Goal
Bound the clean loss gap and test downstream sensitivity on biomedical questions.
## What ran
Prior session and remote receipts inspected. Codex personal is the sole publisher and notifier. Existing included plan, remaining allowance unknown. No paid calls. Reserve one Stanford Claude pass, Grok fallback.
## Results
90/90 + base audited. Clean margin passes 1/2 (Holm p 0.01390 and 0.07657). Code retained 1,967/2,048 broad blocks.
## Stuck / blocked
Prior broad-pool filter inadequate. Sherlock has no staged training cells. Active gateway sockets verified. Use node-local storage for writes because shared storage is nearly full.
## Next steps
[p 9/10] Harvest with the command below. Preserve running batches. Stop polling by 19:09 CST.
## Brando to-do
None.
## Log
12-30-2026 18:29 CST -- Preserved Wave 2 data. Registered independent hardware variant and archived-data analysis.
12-30-2026 18:34 CST -- CPU audit and Code complete. Packed pool running in zm25_pool. No GPU launched.
12-30-2026 18:42 CST -- New 109,153-chunk pool scored on CPU. Next stage uses verified copies and identical framework versions.
12-30-2026 18:47 CST -- Training launched after all 25 schedules and the training-only check passed.

12-30-2026 18:55 CST -- Base recovered. Local census matches the remote output byte for byte.

## Biomedical transfer jobs

At 18:53 CST on 12-30-2026, [the census](results/census.json) recorded 0/25 training cells and 1/1 base evaluations complete. Five finite local batches started at 18:44 CST on SNAP, host `mercury1`. The tmux sessions `zm25_320`, `zm25_321`, `zm25_322`, `zm25_323` and `zm25_324` own devices 4–8 respectively. Seed 320 evaluated the base before training. All five first-arm training programs were active at the snapshot. These are direct foreground programs without Slurm job IDs or inference servers. Each batch logs its final process and device status. Active training must finish before release can be verified.

The [training-only check](results/sanity.json) verified 25/25 schedules. The fixed-batch loss fell from 2.2004 to 0.1034 nats/token over 12 steps. Those weights were discarded. The manifest inherits the Experiment 23 preparation code name. This is the separately registered A4000 variant. No trained model comparison is available.

The unmodified Qwen2.5-0.5B model scored **40.1717% biomedical** and **37.8130% general** macro accuracy. Higher is better. Equal-weight benchmark means use PubMedQA 587/1,000, MedMCQA 294/1,000 and MMLU biomedical 353/1,089, then ARC-Challenge 373/1,172 and HellaSwag 438/1,000. Held-out loss was 2.387016 nats/token on 1,024 target blocks and 2.374116 on 1,864 broad blocks, lower is better. This single base evaluation has no training-seed interval. [Metrics](results/runs/base_unmodified/metrics.json), [per-item correctness](results/runs/base_unmodified/downstream_preds.npz) and [per-block losses](results/runs/base_unmodified/heldout_nll.npz) reproduce the census locally.

Run this on the training host to collect all finished cells without changing the training runs.

```bash
cd "$HOME/zipmix_wave3_30Dec" || exit 1
export PYTHONPATH="/dfs/scratch0/$USER/zipmix_icml2027/venv/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1
"$HOME/.local/share/uv/python/cpython-3.12.11-linux-x86_64-gnu/bin/python3.12" src/experiments/25_*/analyze25.py harvest . census.json
```

Copy the census and completed directories in `runs/` to the experiment results. Check each exit log, device occupancy and per-cell receipts. Keep any failed or missing runs in the denominator. Only 25 validated training cells and the base unlock the registered analysis. See [runbook](RUNBOOK.md).
