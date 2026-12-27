# Experiment 22: Powered Native-Tokenized Qwen2.5-0.5B Continual Pretraining Positive Control (`12-26-2026`)

- **Protocol:** [PREREG.md](PREREG.md)
- **Unit tests (`2/2` passing):** [test_exp22.py](test_exp22.py)
- **Completed native Qwen2.5 pool & scoring receipt:** [results/qwen_pool_manifest.json](results/qwen_pool_manifest.json) (`294,420` native 512-token PubMed chunks + `198,721` broad chunks; `dsir` `6.08s`, `tfidf_max` `23.99s`, `gzip_max` `5,043.6` core-s).
- **GPU status & one-line launcher:** See [../21_stratified_collisionfree_125m_start_26Dec2026/CKPT_exp21_22.md](../21_stratified_collisionfree_125m_start_26Dec2026/CKPT_exp21_22.md).

## Sherlock job `57224970` (`zm-e22-cpt`) failure, checked 12-27-2026 12:13 PST (AT-4494)

- **Result:** `FAILED 1:0` after 51 s (node `sh04-07n11`, started 11:06:25, ended 11:07:16); `exp22_runs/` on Sherlock is empty, so no cell ran and nothing was lost.
- **Cause (environmental, not experiment code):** `train_exp22.py` line 98 -> `eval_downstream.load_benchmarks()` -> `load_dataset("qiaojin/PubMedQA", "pqa_labeled")` died with `ValueError: Invalid pattern: '**' can only be an entire path component`. The Sherlock `venvs/main` has `datasets 2.14.4` (transformers 4.57.6, torch 2.6.0+cu124), whose `fsspec` glob rejects the pattern. This is the same bug that killed the Exp 21 pool job `57155268`.
- **Fix, tested on the pool job:** `datasets 3.6.0` is already at `/scratch/users/brando9/zipmix_icml2027/pylib_ds3`; put `PYTHONPATH=/scratch/users/brando9/zipmix_icml2027/pylib_ds3` in front of the job's `python3` (the launcher in `CKPT_exp21_22.md` section 3 has no such `export`).
- **Not resubmitted (no duplicate):** the 12-27 10:22 PST checkpoint says Exp 22 (15 runs + `base_unmodified`, eff batch 32) is already running on `mercury2` GPUs 5-7, and it marks the Sherlock launchers as superseded. Same settings, so a second copy would double the compute. Mercury2 progress was not verifiable at 12:13 PST (SNAP Kerberos unreachable from the assistant). If the mercury2 run stalls, resubmit once with the `PYTHONPATH` fix above (`--time=14:00:00`, resumable per cell).
- **Note:** `57224967` (`zm-e21-lg`) did start on Sherlock at 11:08 and is RUNNING while the mercury2 `zipmix_m2_e21lg` session covers the same 25 Legal runs. That is a live duplicate; I cancelled nothing because it already started.
