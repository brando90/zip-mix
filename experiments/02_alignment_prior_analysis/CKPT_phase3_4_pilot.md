# CKPT phase 3-4 pilot

As of 11-29-2026 18:55 PT.

```
state: RUNNING
branch: cursor/exp02-phase3-4-pilot-56bd
procedure: experiments/02_alignment_prior_analysis/PROTOCOL.md
tests: 14 passed, python3 -m pytest -q experiments/02_alignment_prior_analysis/tests/test_prior_core.py
next command: wait for tmux exp02-ncd, then 03_compute_priors.py and 04_analysis.py
outputs: experiments/02_alignment_prior_analysis/results/ncd_pilot_*_seed*.csv
blocker: none
```

- 11-29-2026 18:55 PT: procedure committed locally before corpus scoring; unit tests passed; corpus run not started.
- 11-29-2026 19:05 PT: FineWeb-EDU seed 42 CSV written. ZIP-FIT MMLU excess −0.0451, mid-minus-high −0.0439. Scoring continues. Not the Q2 call.
