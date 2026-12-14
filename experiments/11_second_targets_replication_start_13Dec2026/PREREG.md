# Experiment 11 PREREG — does the DoGE-stacked alignment tilt generalize to two new targets, and is compression special there?

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/11_second_targets_replication_start_13Dec2026/PREREG.md>

**Written and committed:** 12-13-2026 (America/Los_Angeles), before the retargeted data were built and before any Experiment 11 run.

## Why

Experiment 09, on the PubMed target, found that a within-domain Zip-Mix tilt stacked on compact DoGE lowers held-out target NLL versus DoGE by −0.01847 nats/token (16/16 seeds). The ranking matters: shuffled ranks give −0.01652. A TF-IDF tilt does as well. Both design reviewers (Cursor; Gemini via agy) said one target cannot decide the main hypothesis, and asked for a symmetric TF-IDF-on-DoGE arm. This experiment adds both.

## Design (frozen)

- Data: prepare_retarget.py rebuilds the expt_v2 setup with a new target. The Pile cache (sha256 9c7f882d...), identity split, decontaminated training pool, tokenizer and 128-token training blocks are identical to expt_v2/data. The target changes: Zip-Mix/ZIP-FIT scores against the new target's first 64 development documents (expt_v1 alignment(), unchanged), dev.npz, and the target/broad partition of the same held-out test documents (eval.npz tokens 0:129, eval_window2.npz tokens 129:258). A built-in check must reproduce the frozen PubMed scores exactly on 300 documents, or the build aborts.
- Targets: T1 legal_patent = {FreeLaw, USPTO Backgrounds}; T2 code_qa = {Github, StackExchange}. Each has 2 domains, so 64 dev documents, as in the PubMed target.
- Arms (9): token_proportional, within_domain_conditional, within_tfidf_tilt4x, doge, doge_tilt4x, doge_tilt4x_shuffled, doge_tfidf_tilt4x (new: DoGE cell masses with the TF-IDF 4x tilt), domain_matched_zipmix, zipmix_domain_bin.
- Seeds: 12 fresh seeds 42..53 per target. 2 targets x 9 arms x 12 seeds = 216 runs. Model, optimizer and evaluation are identical to Experiment 09 (train.py = Experiment 09 trainer + doge_tfidf_tilt4x).
- Metrics: fresh_target and fresh_broad NLL (eval_window2.npz), nats/token, lower is better. Paired by seed, 20,000-draw seed bootstrap, exact sign test, and paired t-test reported beside it.

## Primary family (Holm over 2 targets x 3 contrasts = 6, on the sign test)

Per target, on fresh_target:
- G1: doge_tilt4x − doge
- G2: doge_tilt4x − doge_tilt4x_shuffled
- G3: doge_tilt4x − doge_tfidf_tilt4x (compression versus TF-IDF on equal footing)

Co-primary broad: doge_tilt4x − doge on fresh_broad, with 95% CI upper bound ≤ +0.010.

## Overall decision rule (frozen; uses the Experiment 09 PubMed result as the third target)

- does_not_generalize: G1 fails (not Holm sign p < 0.05 with CI upper < 0) on either new target.
- compression_specific_gain_generalizes: G1 and G2 pass on both new targets, the broad co-primary passes on both, and G3 is significantly negative (Holm p < 0.05, CI upper < 0) on both new targets.
- alignment_gain_generalizes_not_compression_specific: G1 and G2 pass on both new targets and G3 is not significantly negative on at least one. Suffix _with_broad_cost if the broad co-primary fails on any target.
- mixed: anything else.

The main hypothesis is the competitive, compression-specific form: compression alignment picks a better pretraining mixture than strong baselines. It counts as supported only under compression_specific_gain_generalizes.

## Predictions

| Quantity | Prediction |
|---|---|
| G1 per target | −0.005 to −0.030, ≥ 10/12 seeds negative on both targets |
| G2 per target | negative, CI excludes 0 on at least one target |
| G3 per target | −0.008 to +0.008, CI includes 0 |
| Broad co-primary | +0.000 to +0.012 |
| Overall call | alignment_gain_generalizes_not_compression_specific (about 50%), mixed (about 25%), does_not_generalize (about 20%), compression_specific (about 5%) |

## Compute

skampere1 A100s, already shared with other users' jobs, about 1.4 GB VRAM per shard. Expected about 30 to 70 s per run, so about 1 hour wall-clock on 4 shards (2 per target). No cloud credits.
