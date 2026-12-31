# Experiment 25 runbook, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/RUNBOOK.md>

**TLDR:** A is complete. Reuse its receipts. For B, harvest before resuming. Never start a second writer on a live seed.

SNAP PRE-APPROVAL (Brando, 2026-09-14): you run with full access (permission prompts and sandbox bypassed). Every command, install, Docker/GPU use, file and git operation (branch, commit, push, PR, merge per Rule 46) and every budgeted experiment call needed for this task is already approved. Never stop to ask for permission or confirmation; treat any approval step as granted, proceed, and log what you did. Pause only for a real blocker (missing credential, exhausted budget, a human-only login step).

## Reproduce from the repository root

Use the offline Experiment 21–22 archive with the registered environment. Point ARCHIVE at its root (venv, hf_cache, pool_1p5m, qwen_pool, exp21_runs_legal_patent, sherlock_e21_npz and exp22_runs_clean_paired). DEST is a separate writable run directory. If the original interpreter is node-local, set EXPERIMENT_PYTHON to the local Python 3.12 binary and PYTHONPATH to the archive’s Python 3.12 site-packages. The trainer checks exact framework versions. The archive remains read-only. No paid service is required.

```bash
E=experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026
python3 "$E/analyze25.py" margin "$E/results/audit.json" margins.json
# Only when rebuilding from raw arrays into a new directory
bash "$E/cpu.sh" audit
bash "$E/cpu.sh" code
bash "$E/cpu.sh" pool
python3 "$E/provenance.py" "$ARCHIVE/exp22_runs_clean_paired" > provenance.json
# After checking device occupancy, on an empty RTX A4000
bash "$E/gpu.sh" "$GPU" sanity
# One empty card per independent seed. Seed 320 alone evaluates base.
bash "$E/gpu.sh" "$GPU" "$SEED"
# Read-only census until all 25 cells plus base validate
python3 "$E/analyze25.py" harvest "$DEST" census.json
```

The batch uses no inference server. Each seed runs at most five two-hour foreground commands, one per arm. An exit trap logs device state. Four training logs reached step 457 of 1,831 in 1,126–1,151 seconds. Linear extrapolation suggests about 75–77 minutes for the training loop alone, plus evaluation. This is an estimate. The launch check requires an empty device before each cell. The finite process exits if the card is occupied. Resume only the same seed with identical inputs, after confirming no active writer. The trainer checks hashes before skipping a finished cell.

## Checks before the sweep

Expect initial training loss between zero and uniform log vocabulary size and below blank-context loss, stable repeated base loss on identical tokens, finite gradients and decreasing loss on 12 fixed-batch steps. These discarded weights never enter an evaluation. Verify 25/25 quotas and distinct indices, the packed-pool digest, benchmark order and runtime. Check per-device status during work and after exit. Collect logs, mixture and metric JSON files and both per-cell arrays in a single directory tree for analysis. Keep private text, paths and model weights out of version control.

## Verify the archived snapshot offline, 12-30-2026

These checks read only the small committed files. The first checks the paired loss analysis. The second compares every available base prediction and loss array to the census, including all five benchmark denominators. A pending decision is expected while training is incomplete.

```bash
set -eu
E=experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/pool"
cp "$E/results/qa_pool_manifest.json" "$scratch/pool/"
ln -s "$PWD/$E/results/runs" "$scratch/runs"
python3 -B "$E/analyze25.py" margin "$E/results/audit.json" "$scratch/margins.json"
cmp "$scratch/margins.json" "$E/results/margins.json"
python3 -B "$E/analyze25.py" harvest "$scratch" "$scratch/census.json"
cmp "$scratch/census.json" "$E/results/census.json"
```
