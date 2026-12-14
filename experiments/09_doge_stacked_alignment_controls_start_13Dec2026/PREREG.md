# Experiment 09 PREREG — does compression alignment add anything on top of DoGE, and is compression special?

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/09_doge_stacked_alignment_controls_start_13Dec2026/PREREG.md>

**Written and committed:** 12-13-2026 (America/Los_Angeles), before any measured Experiment 09 run. Only a 16-step smoke run (seed 999, all 9 arms, 9/9 complete, outputs in /tmp and discarded) and 13/13 CPU tests in test_exp09.py ran before this commit.

## Why this experiment

The project's main hypothesis (README, AGENTS.md section 1): a small validation set can choose a pretraining mixture by compression alignment, before expensive training, and beat token-proportional sampling and learned-mixture methods such as DoGE at competitive cost. Experiments 04 v2/v3 and 08 established two facts on the compact 4-layer Pile setup:

1. Within fixed (domain, compression-bin) exposure, a 4x rank tilt toward chunks with high Zip-Mix score lowers held-out PubMed target NLL versus token-proportional sampling (v3: -0.03718 nats/token, 12/12 seeds) and versus a shuffled-rank tilt (Exp 08: -0.03879, 8/8 seeds), with no broad regression.
2. Reweighting across (domain, bin) cells (zipmix_domain_bin) only ties compact DoGE on target and is +0.27 nats/token worse on broad; the gain is domain matching, not compression bins.

So the compression score has only ever been shown to beat weak baselines. Two questions decide the main hypothesis: (Q9a) does the within-domain compression tilt still help when stacked on the strongest compact learned mixture (DoGE), and is it the ranking that helps; (Q9b) is compression alignment better than a cheap non-compression alignment signal computed from the same 64 development blocks (TF-IDF cosine)?

## Design (frozen)

- Data, model, optimizer, evaluation: identical to Experiment 08 / expt_v3 (expt_v2/data, 4-layer d_model=256 CausalLM, 5,289,472 parameters, 2,048 final steps x 32 x 128 = 8,388,608 predicted tokens per run; DoGE proxy 512 steps). Code: train.py imports the Experiment 08 trainer (which imports expt_v2/train.py) unchanged and only adds sampling rules.
- Seeds: 16 fresh training seeds 26..41 (disjoint from 0..25 used before). Run as 4 shards of 4 seeds (config_shard0..3.json, identical except seeds) on skampere1 A100 GPUs, bf16.
- Arms (9 x 16 = 144 runs): token_proportional, within_domain_conditional (Zip-Mix max score, 4x tilt, population cell masses), within_meanzip_tilt4x (ZIP-FIT mean score, same), within_tfidf_tilt4x (TF-IDF cosine to the dev centroid, same), doge, doge_tilt4x (DoGE domain weights spread over cells by chunk count, then the 4x Zip-Mix tilt), doge_tilt4x_shuffled (same cell masses, scores permuted inside each cell), domain_matched_zipmix, zipmix_domain_bin.
- doge_tilt arms reuse the same seed's doge proxy weights, so doge_tilt4x minus doge isolates the tilt. The proxy compute is charged to all three DoGE-based arms.
- Diagnostic before the commit: Spearman(TF-IDF, Zip-Mix max) = 0.486 over the pool, 0.175 inside PubMed; Spearman(Zip-Mix max, ZIP-FIT mean) = 0.959.

## Metrics and tests (frozen)

Held-out NLL in nats/token, lower is better. fresh_target = eval_window2.npz target (n = 122 PubMed blocks); fresh_broad = eval_window2.npz broad (n = 508 blocks, 8 non-target domains). Differences are "first arm minus second arm" paired by seed; negative favors the first arm. 95% CI = 20,000-draw paired seed bootstrap (numpy seed 0). Exact two-sided sign test; paired t-test reported beside it. Holm over the primary family (m = 3) on the sign-test p.

Primary family (fresh_target):
- P1: doge_tilt4x - doge
- P2: doge_tilt4x - doge_tilt4x_shuffled
- P3: within_domain_conditional - within_tfidf_tilt4x

Broad guard: doge_tilt4x - doge on fresh_broad, 95% CI upper bound <= +0.010.

## Decision rule for the main hypothesis (frozen, implemented in analyze.py)

- REFUTED_no_gain_beyond_doge: P1 not (Holm sign p < 0.05 and CI upper < 0).
- REFUTED_gain_not_from_alignment: P1 passes, P2 does not.
- PARTIAL_target_gain_with_broad_cost: P1 and P2 pass, broad guard fails.
- PARTIAL_alignment_helps_but_compression_worse_than_tfidf: P1, P2, guard pass; P3 mean > +0.010, Holm sign p < 0.05, CI lower > 0.
- CONFIRMED: P1, P2, guard pass and P3 CI upper < +0.010 (compression not worse than TF-IDF by more than 0.010).
- PARTIAL_alignment_helps_compression_not_distinguishable_from_tfidf: anything else with P1, P2, guard passing.

CONFIRMED here means the competitive form of the hypothesis on this compact setup only: one PubMed target, 5.3M-parameter models, 8.4M tokens per run.

## Predictions (written before any measured run)

| Quantity (16 seeds) | Prediction |
|---|---|
| P1 doge_tilt4x - doge, fresh_target | -0.015 to -0.035, at least 14/16 seeds negative |
| doge_tilt4x - doge, fresh_broad | -0.003 to +0.008 (guard passes) |
| P2 doge_tilt4x - doge_tilt4x_shuffled, fresh_target | -0.015 to -0.040 |
| P3 within_domain_conditional - within_tfidf_tilt4x, fresh_target | -0.010 to +0.010, CI includes 0 |
| within_domain_conditional - within_meanzip_tilt4x, fresh_target | -0.008 to +0.008 |
| within_domain_conditional - token_proportional, fresh_target | -0.030 to -0.045 (third replication) |
| zipmix_domain_bin - doge, fresh_target / fresh_broad | -0.008 to +0.008 / +0.24 to +0.30 |
| zipmix_domain_bin - domain_matched_zipmix, fresh_target | -0.005 to +0.005 |
| Predicted verdict | PARTIAL_alignment_helps_compression_not_distinguishable_from_tfidf (about 50%), CONFIRMED (about 30%), REFUTED (about 20%) |

## Cost and stopping

Expected about 95 s per static run and about 200 s per doge run on an uncontended A100 (Experiment 08 receipts), about 4.2 GPU-hours total, about 1.1 to 2 hours wall-clock over 4 shards. Failed cells stay in the denominator; max_recoveries = 1 for infrastructure failures only. If a shard is not done in 10 hours it is stopped and reported as incomplete; no early stopping on results.

## Commands

    python3 -m pytest -q experiments/09_doge_stacked_alignment_controls_start_13Dec2026/test_exp09.py
    CUDA_VISIBLE_DEVICES=<gpu> python3 -B -u experiments/09_doge_stacked_alignment_controls_start_13Dec2026/train.py \
      --data-dir experiments/04_validation_guided_zipmix/expt_v2/data \
      --output-dir experiments/09_doge_stacked_alignment_controls_start_13Dec2026/runs/shard<k> \
      --config experiments/09_doge_stacked_alignment_controls_start_13Dec2026/config_shard<k>.json
    CUDA_VISIBLE_DEVICES="" python3 -B experiments/09_doge_stacked_alignment_controls_start_13Dec2026/analyze.py \
      --output-dir runs/shard0 runs/shard1 runs/shard2 runs/shard3 --write-to results/measured

