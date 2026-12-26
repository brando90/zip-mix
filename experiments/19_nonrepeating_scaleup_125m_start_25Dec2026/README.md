# Experiment 19: Non-Repeating 124M-Parameter Scale-Up

**Started:** 12-25-2026 (America/Los_Angeles)
**Compute:** Sherlock GPU (`sbatch`, 3 parallel GPU jobs, 1 per seed `200..202`).

## Purpose
Tests whether generic within-domain validation alignment persists and compression remains non-special at **124M parameters**, **512-token context**, **`250M` strictly non-repeating tokens per run (`0%` chunk repetition)**, and **`1,024` target / `2,048` broad held-out evaluation blocks** on `monology/pile-uncopyrighted`.

## Files
- [PREREG.md](PREREG.md): Frozen hypotheses, primary contrasts (S1–S5), and predictions.
- [prepare_nonrepeating.py](prepare_nonrepeating.py): Streams `monology/pile-uncopyrighted`, performs SHA-256 + 13-gram decontamination, builds a `1,000,000`-chunk (`512M`-token) pool + `64` dev + `1,024` target eval + `2,048` broad eval blocks, and precomputes matched 512-token `chunk_gzip_max`, `chunk_tfidf_centroid`, and `chunk_dsir` scores.
- [train_125m.py](train_125m.py): 124M GPT-2 CausalLM trainer with exact Efraimidis–Spirakis weighted sampling **without replacement** (`0%` chunk repetition asserted) and 30M DoGE proxy.
- [analyze.py](analyze.py): Paired seed + two-way (`seed × eval-block`) bootstrap 95% CIs over `1,024` target and `2,048` broad blocks.
- [test_exp19.py](test_exp19.py): Deterministic unit tests (non-repetition, decontamination, Efraimidis–Spirakis weighting, 124M param count).

## Run log (Sherlock, account `brando9`, partition `gpu`)
- **Array 57068785 (`zm-e19-124m`, submitted 12-25-2026 ~14:30 PST): failed, no output complete.** Seed `200` exited `1:0` after 31 s (14:34:49) at the first real step past the 30M DoGE proxy fit: `RuntimeError: view size is not compatible with input tensor's size and stride` at `targets.view(-1)` in `train_125m.py` (`GPT2CausalLM.forward`; the targets tensor was non-contiguous). Seeds `201`, `202` never started; they were cancelled while pending (14:48:07). Exp 20's array 57068819 (seeds `300..302`, chained `afterok` behind seed `200`) ended `DependencyNeverSatisfied` for the same reason.
- **Fix:** commit `ada9716` (`.view(-1)` -> `.reshape(-1)` in `GPT2CausalLM.forward`, plus a unit test in `test_exp19.py`). No other change to the design, seeds or PREREG.
- **Resubmission (all three seeds, from the same checkout at `ada9716`):** Exp 19 array **57075550** (`zm-e19-124m`, seeds `200..202`), Exp 20 array **57075571** (`zm-e20-cpt`, seeds `300..302`, first dependent `afterok:57075550_200`). Settings for both: 1 GPU, 8 CPUs, 48 GB memory, 6 h limit, `gpu` partition, Slurm mail (END,FAIL) to `brando.science@gmail.com`. Logs: `/scratch/users/brando9/zipmix_icml2027/logs/e19_s<seed>_57075550.{out,err}`; outputs: `/scratch/users/brando9/zipmix_icml2027/exp19_runs/`.
- **Status at 12-25-2026 18:03 PST:** 57075550_200 `COMPLETED 0:0` (2 h 14 m, 15:24-17:38, all five arms written: token_proportional, doge, and the gzip/tfidf/dsir `tilt4x` arms); 57075550_201 and _202 running (started 17:36 and 17:41); Exp 20 seeds 300-302 running. Results are not analysed here; analysis follows the PREREG after all seeds finish.
