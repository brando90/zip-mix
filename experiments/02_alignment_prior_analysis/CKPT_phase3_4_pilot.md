# CKPT phase 3-4 pilot

As of 11-29-2026 18:55 PT.

```
state: RUNNING
branch: cursor/exp02-phase3-4-pilot-56bd
procedure: experiments/02_alignment_prior_analysis/PROTOCOL.md
tests: 14 passed, python3 -m pytest -q experiments/02_alignment_prior_analysis/tests/test_prior_core.py
next command: python3 experiments/02_alignment_prior_analysis/scripts/02_compute_ncd.py --corpora fineweb_edu,dclm,pile --seeds 42,123,456 --n 5000 --val-n 200 --reference-seed 42 --workers 4
outputs: experiments/02_alignment_prior_analysis/results/ncd_pilot_*_seed*.csv
blocker: none
```

- 11-29-2026 18:55 PT: procedure committed locally before corpus scoring; unit tests passed; corpus run not started.
