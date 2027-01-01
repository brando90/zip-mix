# Zip-Mix and validation-guided training data selection

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/README.md>

**12-31-2026 · Wave 4.** Selecting examples within a domain often improved held-out loss at fixed domain counts. Whether to pay for gzip depends on the target. In a descriptive reanalysis on PubMed, the cheaper lexical selector met our tolerance of 0.005 nats per token, about 0.5% in perplexity. On Legal the data still allow a larger benefit from gzip. **The joint test failed.** Neither study of continued pretraining on articles established a reliable gain on biomedical questions. In the separate question-training study, all 25 runs and the base validated. Increasing the share of biomedical questions improved accuracy on each seed but fell short of the required 1.5 points on average.

[Anonymous ICML paper](paper_latex_and_notes/icml_2027_compression_not_special/icml2027_anon.pdf) · [Anonymous supplement](paper_latex_and_notes/icml_2027_compression_not_special/icml2027_anonymous_supplement.zip) · [Author PDF](paper_latex_and_notes/icml_2027_compression_not_special/main.pdf) · [17-part technical report](paper_latex_and_notes/mega_tech_report.pdf) · [Dated Google Doc](https://docs.google.com/document/d/1Eq0iNrOo4EEL--WYsYVqfis1vOvm5zAIOrqNBfVM3GA/edit) · [Results](experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) · [Checkpoint and harvest command](experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/CKPT_wave4.md) · [Light QA](experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/QA.md) · [Experiment index](experiments/README.md)

[Experiment 26](experiments/26_train_val_calibration_start_31Dec2026/PREREG.md) checks whether a clean, source- and compression-balanced validation split can support a future positive control for validation-guided training-data selection.

[Experiment 27](experiments/27_joint_positive_control_power_start_01Jan2027/results.md) simulates whether the fixed positive-control rule could detect a prospective gain from changing the training-data mixture on the validation target. Its original simulation shared seed effects across sources. See the [independent-source sensitivity check](experiments/27_joint_positive_control_power_start_01Jan2027/expt_v1/README.md) for the protocol deviation and its effect on power.

## Submission verdict on 12-31-2026

**ICML 2027 main track 5/10, hold. Target venue Transactions on Machine Learning Research (TMLR) 7/10 after revision. Award NO.** These scores are editorial judgments. The strongest contribution is the controlled comparison of example selection with domain reweighting. A claim that compression is generally unnecessary would go beyond the evidence. The 124M comparison covers two targets with five independent seeds per target. A hardware repeat reuses the Legal seeds. Experiment 25B missed its minimum gain, leaving selector advantages unresolved. The [12-31-2026 assessment](paper_latex_and_notes/icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-31-2026.md) records this verdict. The [12-29-2026 assessment](paper_latex_and_notes/icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-29-2026.md) records the earlier evidence.

**[Experiment 25B](experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) as of 12-31-2026.** With five paired seeds, the 50% mixture gained 1.173 percentage points over the 5% mixture. The paired 95% interval was [+0.914, +1.433] and the seed and item interval was [+0.481, +1.877]. The mean missed the 1.5-point minimum. Neither gzip comparison qualifies for a claim.

**Registration and disclosure.** [daf1147](https://github.com/brando90/zip-mix/commit/daf1147) froze [Experiment 25](experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/PREREG.md) before new scoring or tests. We had seen the original runs, the first Legal mask and the earlier biomedical pool. Part A is a conditional reanalysis. The original intervals already fell on different sides of the decision rule. Its p-values are descriptive and its 95% intervals are unadjusted for multiplicity. We withdraw the protocol’s combined 0.05 error-control claim. Only the prospective Part B uses a confirmatory 0.025 family level. Part B uses a corrected pool and a separately registered hardware variant. For the [ICML 2027 p-hacking question](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/), answer **Yes** because the paper includes generated and simulated controls. The repository records do not constitute an independent anonymous registration. Leave the optional registry link blank absent a verified deposit.

## Ranked evidence

Rows are ordered by importance to the submission decision. Each link identifies a study folder and a commit containing its evidence or design. The 1,210 primary runs count pretraining and continued pretraining through Experiment 22. The 25 biomedical question runs, 25 Legal repeats, fine-tuning pilots, rescoring, base evaluations and unfinished studies are separate.

Unless named otherwise, differences are held-out negative log-likelihood (NLL) in nats per token, first method minus second, lower is better. Accuracy differences are percentage points (pp), higher is better. Intervals are 95%. “Two-way” resamples training seeds and evaluation blocks or benchmark items. Paired Student intervals use training seeds. DSIR denotes a Data Selection with Importance Resampling adaptation. The large stratified study used exact unigrams and hashed bigrams. DoGE is Domain Reweighting with Generalization Estimation.

| Rank | Experiment Folder & Commit | Reviewer Objection Tested | Measured Result (n, CI/p) | Section/Appendix Placement |
|---:|---|---|---|---|
| 1 | [25 · Clean margins and transfer](experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/) · [ce4df00](https://github.com/brando90/zip-mix/commit/ce4df00) | Can a meaningful gzip benefit be excluded after filtering overlaps? Can question training move biomedical accuracy? | 90/90 archived runs plus base. Five seed pairs per target, gzip minus DSIR. PubMed +0.001125 [−0.002942, +0.005192], Legal −0.002886 [−0.006220, +0.000448], paired Student. Holm p against −0.005 is 0.01390 and 0.07657. 1/2 passed. Biomedical training 25/25 plus base. Gain +1.173 points, below 1.5. | §6.1, Fig. 5, Apps. D–E |
| 2 | [21 · Stratified 124M](experiments/21_stratified_collisionfree_125m_start_26Dec2026/) · [833b033](https://github.com/brando90/zip-mix/commit/833b033) | Does the effect survive fixed counts and no repeated chunks? | 50/50 primary and 25/25 same-seed repeats. Original gzip minus DSIR, five pairs each. PubMed +0.0009 [−0.0032, +0.0050], Legal −0.0033 [−0.0068, +0.0001], paired Student. | §6.1, Table 3 |
| 3 | [17 · Matched chunks](experiments/17_matched_granularity_and_baselines_start_25Dec2026/) · [7c353c7](https://github.com/brando90/zip-mix/commit/7c353c7) | Do methods score comparable spans? | 240/240 runs, eight seeds per target. PubMed gzip minus DSIR +0.02140, two-way [+0.00708, +0.03876]. Holm sign p = 0.0547. | §5.2, App. B |
| 4 | [22 · Native Qwen tokens](experiments/22_powered_cpt_positive_control_start_26Dec2026/) · [833b033](https://github.com/brando90/zip-mix/commit/833b033) | Does improved article loss translate to question answering? | 15/15 plus base, three pairs, 5,261 items. 100% minus 20% PubMed −0.02994 NLL and −0.54 biomedical pp, two-way [−1.34, +0.26]. Ten training receipts lack library versions. | §6.2, Table 4, App. C |
| 5 | [24 · Overlap and mechanism](experiments/24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026/) · [833b033](https://github.com/brando90/zip-mix/commit/833b033) | Are small effects stable to exclusions and changes to the scoring implementation? | 1/5 joint criteria passed. Removing 214/5,261 benchmark items moved macro contrasts by ≤0.144 pp. Broad NLL contrast shifted 0.00114, above 0.001. Full replay in 25. | §4, Apps. D–E |
| 6 | [18 · Gzip mechanism](experiments/18_ncd_mechanistic_theory_start_25Dec2026/) · [0cc9b60](https://github.com/brando90/zip-mix/commit/0cc9b60) | Does similarity necessarily measure shared content? | 470,208 pairs across three targets. Max identity error 1.11×10⁻¹⁶. Even independent strings can save bytes when joined. Deterministic check. | §4, App. A |
| 7 | [23 · Question pool design](experiments/23_powered_qa_cpt_positive_control_start_28Dec2026/) · [833b033](https://github.com/brando90/zip-mix/commit/833b033) | Was the original pool screened after packing? | 0/25 trained. Excluded the 110,210-chunk pool. Experiment 25 retained 109,153 after stricter checks. No effect estimate. | §7, App. E |
| 8 | [19 · Nonrepeating pilot](experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/) · [d9c8475](https://github.com/brando90/zip-mix/commit/d9c8475) | Could a weak lexical baseline change the conclusion? | 15/15, three pairs. PubMed gzip minus 10k-bucket DSIR −0.00672, two-way [−0.00926, −0.00419]. Scoring and pool changed together in 21. | §6.1, App. C |
| 9 | [13 · PubMed control](experiments/13_pubmed_doge_tfidf_fill_in_start_14Dec2026/) · [2a50245](https://github.com/brando90/zip-mix/commit/2a50245) | Could cheap lexical selection improve on the early method? | 128/128, 32 pairs. Document gzip minus chunk TF-IDF +0.01264, two-way [+0.00568, +0.01966]. Span also differs. | §5.1, Table 1 |
| 10 | [14 · Evaluation uncertainty](experiments/14_seed_block_clustered_cis_start_14Dec2026/) · [30ff993](https://github.com/brando90/zip-mix/commit/30ff993) | Does seed resampling miss evaluation uncertainty? | PubMed, 16 seed pairs. Tilted minus plain DoGE broad NLL +0.0089, two-way [+0.0020, +0.0158]. Upper bound exceeds 0.010. | §3, §5.1 |
| 11 | [16 · 29.5M Legal and Code](experiments/16_capacity_check_30m_legal_code_start_14Dec2026/) · [0051299](https://github.com/brando90/zip-mix/commit/0051299) | Does within-domain selection transfer at larger capacity? | 96/96, eight pairs per target. Tilt minus token-proportional, Legal −0.0459 [−0.0603, −0.0328], Code −0.0345 [−0.0517, −0.0161], two-way. | §5.1, Table 1 |
| 12 | [15 · 29.5M PubMed](experiments/15_capacity_check_30m_pubmed_start_14Dec2026/) · [989bda7](https://github.com/brando90/zip-mix/commit/989bda7) | Does the compact result survive more parameters? | 72/72, 12 pairs. Within-domain tilt minus token-proportional −0.03665, two-way [−0.04916, −0.02217]. | §5.1, Table 1 |
| 13 | [11 · Second targets](experiments/11_second_targets_replication_start_13Dec2026/) · [30ff993](https://github.com/brando90/zip-mix/commit/30ff993) | Is the improvement confined to PubMed? | 216/216, 12 pairs per target. Legal tilted minus plain DoGE −0.03042, seed bootstrap [−0.03713, −0.02358]. | §5.1 |
| 14 | [09 · DoGE controls](experiments/09_doge_stacked_alignment_controls_start_13Dec2026/) · [78ac2d3](https://github.com/brando90/zip-mix/commit/78ac2d3) | Can selection add to domain weighting? | 144/144, 16 pairs. PubMed tilted minus plain DoGE −0.01847, seed bootstrap [−0.02286, −0.01382]. | §5.1 |
| 15 | [20 · Initial Qwen transfer](experiments/20_continual_pretraining_downstream_start_25Dec2026/) · [d9c8475](https://github.com/brando90/zip-mix/commit/d9c8475) | Can the earlier mixture establish a positive accuracy control? | 15/15, three seeds, 5,261 items. DoGE minus token-proportional +0.08 biomedical pp [−0.42, +0.56] under the original pooled analysis. | §6.2, App. C |
| 16 | [10 · Unrelated references](experiments/10_nontopical_reference_control_start_13Dec2026/) · [78ac2d3](https://github.com/brando90/zip-mix/commit/78ac2d3) | How much of the compression pattern is generic? | 54 comparisons. Median nontopical divided by topical compression-bin gap 0.52. Descriptive. | §1, §5.1 |
| 17 | [08 · Tilt intensity](experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/) · [249e199](https://github.com/brando90/zip-mix/commit/249e199) | Does shuffling ranks remove the effect? | 96/96, eight pairs. Ordered minus shuffled tilt −0.03879, seed bootstrap [−0.04205, −0.03524]. | §5.1 |
| 18 | [04 · Pretraining screens](experiments/04_validation_guided_zipmix/) · [6212fdc](https://github.com/brando90/zip-mix/commit/6212fdc) | Is the early effect reproducible? | 123/123 across three screens. Third screen tilt minus token-proportional −0.03718, 12/12 favorable seeds. | §5.1 |
| 19 | [06 · Source matching](experiments/06_contrastive_validation_zipmix/) · [449a98f](https://github.com/brando90/zip-mix/commit/449a98f) | Does alignment beat matched source proportions in fine-tuning? | 9/9, three seed pairs. Science accuracy contrastive minus source matched −1.733 pp, paired Student [−10.625, +7.159]. | Project history |
| 20 | [07 · Training calibration](experiments/07_training_calibration/) · [7b5f994](https://github.com/brando90/zip-mix/commit/7b5f994) | Can tuning restore headroom? | 35/35 primary runs. Five pairs, aligned minus permuted rank +0.8 target pp [−0.32, +1.92], Holm p = 1.0. | Project history |
| 21 | [05 · Supervised pilot](experiments/05_validation_guided_sft/) · [449a98f](https://github.com/brando90/zip-mix/commit/449a98f) | Does the target used for selection matter? | 21/21, three pairs on 500 science questions. Aligned minus shuffled +1.87 pp, paired Student [+0.43, +3.30]. Sign p = 0.25. | Project history |
| 22 | [02 · Compression priors](experiments/02_alignment_prior_analysis/) · [b612426](https://github.com/brando90/zip-mix/commit/b612426) | Is there a universal middle-band optimum? | 45,000 disjoint prefixes in v2. Monotonic decline on 9/9 checks, descriptive. No trained gain inferred. | §5.1 background |
| 23 | [12 · Historical synthesis](experiments/12_final_conclusion_start_13Dec2026/) · [d9831d5](https://github.com/brando90/zip-mix/commit/d9831d5) | What did the earlier frozen decision rule say? | No new runs. The early compression-specific criterion failed. Later matched comparisons qualify that assessment. | Project history |
| 24 | [07 · Alternative calibration](experiments/07_calibrated_conditional_sft_zipmix/) · [7c8885f](https://github.com/brando90/zip-mix/commit/7c8885f) | Is the second implementation an independent replication? | 15 diagnostic cells. Prospective main study unrun. No replication claim. | Project history |
| 25 | [03 · Proxy design](experiments/03_zipmix_fixes_doremi_proxy_mixtures/) · [2e9a3b7](https://github.com/brando90/zip-mix/commit/2e9a3b7) | Was a large proxy comparison executed? | Design only, zero training cells. | Project history |
| 26 | [01 · Threshold proposal](experiments/01_compression_threshold_buckets/) · [09ee31e](https://github.com/brando90/zip-mix/commit/09ee31e) | Where did the bucket hypothesis originate? | Concept only, no confirmatory comparison. | Project history |
| 27 | [00 · Literature notes](experiments/00_related_work/) · [09ee31e](https://github.com/brando90/zip-mix/commit/09ee31e) | Which prior methods motivated the design? | Literature only, no run count or inference. | §2 background |

## Research question

Can validation-aligned compression buckets improve generalization over token-proportional sampling, Domain Reweighting with Minimax Optimization (DoReMi), Domain Reweighting with Generalization Estimation (DoGE), and strong modern data-selection methods at competitive total cost?

A small validation set describes a chosen target distribution. Success on that distribution does not establish universal optimality or artificial general intelligence. We separate unseen examples of the same target, retention on other domains, and genuinely new task-family transfer.

## Original hypothesis

The May 2026 proposal motivated the comparisons above. The evidence differs across targets.

> **You already know what you want the model to be good at — so let that goal choose the pre-training data.**

A practitioner can specify their goal *concretely*: through **examples / data**, or through a **rubric / constitution** (which can itself be generated as **synthetic data**). That specification is enough to assemble a small **validation "benchmark" set** that operationalizes the goal — a compact, machine-checkable picture of what "good" looks like.

Given that benchmark and the **entire** (pre-)training corpus, Compel-ZipMix assigns **every** piece of training data a **weight according to how well it aligns with the goal**, then trains on the resulting goal-aligned mixture. The guiding principle:

> **benchmark ≈ pre-train → best performance.**

This turns mixture design from a fixed, hand-tuned recipe into a **goal-conditioned** one. Change the validation benchmark — e.g. swap general MMLU for Lean / MiniF2F / a synthetic rubric — re-score the corpus, and you get a *new* mixture targeted at the *new* goal, for the cost of a single CPU-only scoring pass. No human-defined domains, no uniform prior, no retraining the data pipeline.

**How "alignment to the goal" is measured cheaply — the ZipMix mechanism.** Scoring a whole corpus against the goal has to be fast and model-free, so ZipMix uses **compression** as the alignment signal:

1. **Compression buckets** partition the corpus by compression ratio `CR(d) = bytes_zip(d) / bytes_raw(d)`, a model-free proxy for information density.
2. **Alignment prior** weights each bucket by its **ZIP-FIT** similarity (normalized compression distance) to the validation benchmark `V` — i.e. how "goal-like" the data in that bucket is.

Two project goals motivate this (see the [idea deck & research journal](https://docs.google.com/presentation/d/1cI569bcyQpxB66MUnflvBBXJKxe26GDodLig1xQ1iEI/edit?slide=id.g372a0b56031_0_223#slide=id.g372a0b56031_0_223)):

- **Goal 1 — fix DoReMi's failure modes.** Choose mixture weights for *general intelligence* + *self-improvement* + *domain-specific* skills (e.g. coding / Lean), instead of DoReMi's uniform prior over coarse, hand-defined domains. Human-labeled mixtures vs. unsupervised, information-density/compression-based ones.
- **Goal 2 — pre-train a general + domain-specific model.** Concretely, a foundation model for Lean: translate a large Python corpus to Lean (via the VeriBench agent), filter by compilation, mix into FineWeb-Edu, and let the goal-aligned weighting do the rest.

📊 **Full idea, motivation, and running research journal:** <https://docs.google.com/presentation/d/1cI569bcyQpxB66MUnflvBBXJKxe26GDodLig1xQ1iEI/edit?slide=id.g372a0b56031_0_223#slide=id.g372a0b56031_0_223>

## Earlier experiments (Exp02–08)

| Experiment | Purpose | Latest status |
|---|---|---|
| [04: validation-guided pretraining](experiments/04_validation_guided_zipmix/README.md) | From-scratch screens (`expt_v1`: 9 × 3 seeds; `expt_v2`: 8 × 6 seeds dual-window) | `expt_v1` `27/27` complete ([results](experiments/04_validation_guided_zipmix/results.md)). `expt_v3` `48/48` (seeds `6..17`) replicates the within-stratum gain (`-0.03718` fresh target, `12/12` seeds, gate `SUPPORTED`; [v3 results](experiments/04_validation_guided_zipmix/expt_v3/results.md)). `expt_v2` `48/48` complete (11-29-2026): `zipmix_domain_bin` matches compact `DoGE` on fresh target (`4.81711` vs `4.81753`), matches `domain_matched_zipmix`, regresses `+0.276` on broad; `within_domain_conditional` beats `token_proportional` in `6/6` seeds (`-0.03075` fresh, `raw p=0.03125`) ([v2 results](experiments/04_validation_guided_zipmix/expt_v2/results.md)) |
| [08: tilt dose and frontier](experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/README.md) | Twelve variants × eight fresh seeds (`18..25`, `96` runs): rank-tilt dose-response with a shuffled-rank control, and a `(token_proportional, zipmix_domain_bin)` mixture frontier next to compact `DoGE` | `96/96` complete (custom PyTorch, `skampere1` `bf16`, 12-01-2026): `within_domain_conditional` minus `tilt_4x_shuffled` on fresh target `-0.03879` nats/token (CI `[-0.04205, -0.03524]`, `8/8` seeds), dose-response and frontier `SUPPORTED` (frontier retention `65.2%` vs the `65%` floor); compact `DoGE` still beats every static mixture on broad ([results](experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md)) |
| [05: validation-guided supervised fine-tuning](experiments/05_validation_guided_sft/README.md) | Pretrained-model benchmark accuracy with fixed labeled-token budgets | 21/21 complete; positive shuffled/wrong-target contrasts, below unchanged base |
| [06: contrastive validation-guided selection](experiments/06_contrastive_validation_zipmix/README.md) | True-minus-wrong development alignment with a source-matched control | 9/9 complete; no demonstrated benefit beyond matching source proportions |
| [07: training calibration](experiments/07_training_calibration/README.md) | Fresh calibration split, four learning rates × five seeds, then within-stratum alignment at five seeds on fresh held-out questions | 35/35 complete; Stage B advance=false, +0.8 pp vs both controls under the 2 pp bar; exploratory Exp07b (`40` cells) finds low SciQ headroom; a second, never-run implementation with a `15`-cell diagnostic at `lr 5e-6` is in [07_calibrated_conditional_sft_zipmix](experiments/07_calibrated_conditional_sft_zipmix/README.md) |
| [02: prior analysis](experiments/02_alignment_prior_analysis/README.md) | Compression distributions & length controls from public corpus pilots | Phase 2 (`60,000` docs, 10-24-2026); Phase 3–4 (`45,000` docs, `Q2 not_supported`); `phase3_4_length_controlled` (`45,000` × `2,048`-B windows: `literal_pass_not_goldilocks` / `still_refuted`); `expt_v2` (`45,000` disjoint `1,024`-B prefixes: `cr_lz4_win` `supported` `9/9` ABC, monotonic decline with CR, `+1.04`–`+1.79` pp excess) ([v2 results](experiments/02_alignment_prior_analysis/expt_v2/results.md)) |
| [03: proxy-mixture proposal](experiments/03_zipmix_fixes_doremi_proxy_mixtures/README.md) | Earlier larger pretraining design (grounded redesign 10-05-2026) | Preserved proposal, designed, not run |

[Experiment index](experiments/README.md) · [Research plan and current literature](experiments/04_validation_guided_zipmix/research_design.md) · [Pretraining v1](experiments/04_validation_guided_zipmix/results.md) · [Pretraining v2](experiments/04_validation_guided_zipmix/expt_v2/results.md) · [Fine-tuning results](experiments/05_validation_guided_sft/results.md) · [All fine-tuning comparisons](experiments/06_contrastive_validation_zipmix/cross_experiment/comparison.md)

## What the earlier screen supported (historical, before Exp09–14)

The strongest positive signal is development-target choice in fine-tuning: Zip-Mix improves science accuracy by **1.87 [0.43, 3.30] percentage points** over shuffled alignment and **3.13 [1.70, 4.57]** over the wrong target. Both exact two-sided sign-test p-values are **0.25**, testing equal probability of either method winning among non-tied seeds. Intervals are descriptive 95% Student-t intervals over three paired training seeds, conditional on 500 fixed science questions; these exploratory results do not establish significance or general superiority. All 21 fine-tuned models remain below the unchanged base on science accuracy.

The from-scratch study does not support a competitive advantage: Zip-Mix's target negative log likelihood is **0.41265 [0.39285, 0.43246] nats/token higher** than the compact DoGE comparator (same three-seed interval convention; exact sign-test p-val=0.25). Lower is better. The nine-run contrastive follow-up likewise fails to improve on its source-matched control: target difference **−1.733 [−10.625, 7.159] percentage points**, p-val=1.0. Full tables, costs and controls are in the linked reports.

The next useful step is to calibrate the fine-tuning recipe on a separate training/validation partition, then test alignment within fixed source-by-compression groups on fresh uninspected evaluation questions. The [next-stage design](experiments/04_validation_guided_zipmix/NEXT_STAGE_DESIGN.md) is prospective and has not been launched. The requested [single Opus 5.5 maximum-effort review](experiments/04_validation_guided_zipmix/qa/opus55_max_review.md) prompted six fixes and a scoring redesign; later verification is deterministic.

## Method and important distinctions

For document `d`, compression ratio is compressed bytes divided by raw bytes. Compression bins partition the corpus. A bucket prior sums nonnegative development-alignment scores and then normalizes across nonempty buckets. A hierarchical sampler selects a bucket and then training data within it.

The historical Zip-Mix draft uses maximum similarity over development examples. The published ZIP-FIT algorithm uses mean similarity; experiments label these separately. The runnable pretraining screen uses equal-length token blocks and weights by their mass, a documented extension of the draft's document-level sampler.

```mermaid
flowchart LR
    T[Candidate training data] --> B[Compression bins]
    T --> A[Compression similarity]
    D[Separate development target] --> A
    A --> W[Sampling weights per bin]
    B --> W
    W --> M[Train a fresh model]
    C[Population and learned-mixture controls] --> M
    M --> E[Evaluate unused target and retention examples]
```

**Development targeting must improve outcomes on unused examples.** Evaluation scores never feed back into the frozen mixture, training budget, or stopping decision. Fixed training seeds pair methods; separate costs account for preprocessing and learned-mixture reference/proxy training.

When alignment scores are nearly constant, the sum-of-scores prior is almost the population prior. A concentrated histogram alone therefore cannot demonstrate useful targeting. Comparisons include population sampling, uniform buckets, Compel, direct compression alignment, and a shuffled-alignment control.

DoReMi uses a trained reference and **excess loss**, not simply raw loss on difficult data. DoGE uses gradient alignment with a target development distribution. Compact local adaptations are labeled explicitly; paper-scale reproductions and competitive tuning remain necessary for claims against those methods. Equal final-training tokens are reported separately from total cost, including reference/proxy models, scoring and tuning.

## Layout and execution

```text
experiments/             # plans, experiment-specific code, manifests, reports
paper_latex_and_notes/   # current ICML 2027 draft (icml_2027_compression_not_special/) + mega_tech_report.pdf + earlier drafts
AGENTS.md, CLAUDE.md     # byte-identical project instructions
.cursor/rules/           # Cursor always-on rules; same policy as AGENTS.md
```

Each active experiment owns its runnable commands, frozen configuration, data provenance, deterministic checks and live results. Large corpora, checkpoints and private host receipts stay outside Git. Follow the experiment runbook rather than launching an unconstrained corpus-scale run from this overview.

## References and project materials

- [DoReMi paper](https://arxiv.org/abs/2305.10429) and [official implementation](https://github.com/sangmichaelxie/doremi)
- [DoGE paper](https://arxiv.org/abs/2310.15393) and [official implementation](https://github.com/Olivia-fsm/DoGE)
- [Aioli implementation](https://github.com/HazyResearch/aioli), [Olmix](https://arxiv.org/abs/2602.12237), [On-Policy Mix](https://arxiv.org/abs/2605.15220): relevant modern comparisons, currently researched rather than reproduced
- [Earlier literature notes](experiments/00_related_work/README.md), containing historical claims that require source verification
- [Paper workspace](https://www.overleaf.com/project/6861da6f7c236a3466d7e749), [slides](https://docs.google.com/presentation/d/1XoQ24_KofQUOeSxLE_lNVjYAw0lMtsm9spF6ertwL7s/edit), [research journal](https://docs.google.com/presentation/d/1cI569bcyQpxB66MUnflvBBXJKxe26GDodLig1xQ1iEI/edit)

Project contributors: Brando Miranda, Elyas Obbad and Sanmi Koyejo.
