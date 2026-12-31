# Experiment 23 — Biomedical question-answering data preparation, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/23_powered_qa_cpt_positive_control_start_28Dec2026/results.md>

**Status:** SUPERSEDED after preparation. The original training design has 0/25 completed cells and no base evaluation.

**Last updated:** 12-30-2026 18:50 CST

The [12-29-2026 pool](results/qa_pool_manifest.json) cannot support a zero-overlap claim. The original broad screen looked only for 13-word matches. It missed the required eight-word and short-question checks, and the old trainer could fall back to unfiltered data if the index was missing. The manifest's `verified_global_decontam` field was hardcoded. **Do not train on that pool.** [Experiment 25](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) uses a separately registered replacement and reports its own training progress.

| Phase | State | Evidence |
|---|---|---|
| Design, 12-28-2026 | DONE | [Original plan](PREREG.md), five methods × seeds 320–324 plus one unmodified model |
| Original preparation, 12-29-2026 | DONE | [Historical counts and timing](results/qa_pool_manifest.json), incomplete overlap checks |
| Original training and inference | SUPERSEDED | No accuracy or loss result for this design |
| Replacement preparation, 12-30-2026 | DONE in Experiment 25 | [Packed-block audit, masks and hashes](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/qa_pool_manifest.json) |

## What the original run measured

The original script indexed 5,261 benchmark items. It produced 64 development and 1,024 target evaluation blocks. Each packed block contains 512 native Qwen2.5 tokens. The counts below reproduce the historical receipt. A retained block may still contain an overlap missed by that screen.

| Source | Documents retained after initial screen | Benchmark exclusions | Duplicate questions | Later holdout exclusions | Packed training blocks |
|---|---:|---:|---:|---:|---:|
| MedMCQA train | 148,777 | 3,709 | 30,326 | 3,216 | 45,210 |
| PubMedQA artificial | 211,040 | 82 | 147 | 90 | 65,000 |

The old broad screen retained 198,720/198,721 training blocks. Its evaluation path used all 1,913 inherited broad blocks. The 110,210 biomedical training blocks took 1.71 seconds to score by the Data Selection with Importance Resampling (DSIR) adaptation, 7.65 seconds by term frequency–inverse document frequency (TF-IDF) maximum and centroid together, and 83.86 seconds by maximum gzip with 16 workers. These are single elapsed timings from the 538.0-second preparation. DSIR used 151,665 exact unigrams and **131,072 hashed bigram bins** with smoothing 0.01.

Across those 110,210 blocks the Spearman correlations were 0.6074 for DSIR versus TF-IDF centroid, 0.2396 for gzip versus TF-IDF maximum, 0.1633 for gzip versus DSIR and 0.0972 for gzip versus TF-IDF centroid. Different rankings by themselves establish no difference in downstream accuracy.

## Replacement study and launch procedure

[Experiment 25's registration](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/PREREG.md) keeps the 50% versus 5% biomedical comparison but changes hardware and software. Experiment 23 specified 48/80 GB devices, Transformers 4.57.6 and a microbatch of eight accumulated four times. Experiment 25 uses 16 GB RTX A4000 devices, Transformers 4.51.3 and a microbatch of four accumulated eight times. Each new run requires 29,999,104 tokens. Results from the two designs must remain separate.

The [current preparation script](prepare_qa_pool.py) screens source documents and packed blocks, including short questions, question and choice eight-word matches, and full-text 13-word matches. The [trainer](train_exp23.py) checks the benchmark order, both masks and input hashes against the manifest. The replacement has 44,163 MedMCQA and 64,990 PubMedQA training blocks (109,153 total), 198,337/198,721 broad training blocks and 1,864/1,913 broad evaluation blocks. The biomedical documents were re-filtered and repacked, so the difference in pool sizes cannot be interpreted as the number of contaminated blocks in the old pool.

The old launcher used invalid arm names. The [Experiment 25 runbook](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/RUNBOOK.md), [frozen manifest](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/manifest.json) and [per-seed launcher](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/gpu.sh) supersede it. Check the [live ledger](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) before any recovery.

**TLDR-end:** [zip-mix: Experiment 23] The historical data preparation finished, but its screening was incomplete. The revised study belongs to Experiment 25. No original-design training result is claimed.
