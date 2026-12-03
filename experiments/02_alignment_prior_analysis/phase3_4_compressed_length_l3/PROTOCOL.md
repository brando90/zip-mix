# Experiment 02 condition L3 procedure

**As of:** 12-02-2026 (America/Los_Angeles).

The decision rule, the match definition, and the predicted calls are locked in [`PREREG.md`](PREREG.md). That file is the pre-registration. It is not edited after corpus scoring. This page is the runbook.

Condition L3 matches each reference block's gzip length to the document window's gzip length and scores `1 − NCD`. Condition L4 keeps the length-controlled 2,048-byte blocks and scores sum-normalized similarity. Condition L4b scores min-normalized similarity on those same blocks. ZIP-FIT is the mean. Zip-Mix is the maximum. The headline is ZIP-FIT on the window LZ4 compression ratio.

```bash
python3 -m pytest -q experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/test_compressed_length.py
python3 experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/run_compressed_length.py --references-only
python3 experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/run_compressed_length.py --workers 4
```

`--references-only` does not score a corpus document. The corpus command scores 9 draws of 5,000 windows, seeds 42, 123, and 456. A draw whose window hashes or replicated `1 − NCD` scores disagree with the length-controlled files is aborted and kept in the denominator as a failure.

Live ledger: [`results.md`](results.md). Checkpoint: [`CKPT_l3_compressed_length.md`](CKPT_l3_compressed_length.md).
