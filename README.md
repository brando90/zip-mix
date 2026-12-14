# Zip-Mix: validation-guided training-data mixtures

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/README.md>

**TLDR (final verdict, 12-14-2026):** The main hypothesis, that gzip compression alignment (Zip-Mix = max over a 64-block target dev set of 1 − NCD) picks a better pretraining mixture *because of compression*, is **refuted**. A plain TF-IDF cosine to the same dev blocks matches or beats Zip-Mix on all three targets (on top of DoGE: PubMed +0.0126 nats/token in TF-IDF's favor, 29/32 seeds, Exp13; legal +0.0235, Exp11; code tie). Compression-ratio bins add nothing beyond domain matching, and there is **no mid-CR "Goldilocks" band** (monotone trend; non-topical web text reproduces a median 52% of the B4–B5 edge, Exp02/Exp10). What survives is a **generic** result: tilting sampling *within* each domain toward the chunks most aligned with the target dev set lowers held-out target NLL by 0.030–0.037 nats/token vs token-proportional and by 0.013–0.034 on top of DoGE across PubMed, legal and code (every seed vs token-proportional; 71/72 seeds on DoGE); shuffled ranks lose the gain, and on PubMed the 4x tilt costs broad NLL right at the +0.010 guard (2x stays inside it). All of this is at small scale (5.29M parameters, 8.4M tokens per run). Seed x block bootstrap CIs (Exp14) keep every target headline.

- **Preprint draft:** [paper_latex_and_notes/arxiv_2026_compression_not_special/main.pdf](paper_latex_and_notes/arxiv_2026_compression_not_special/main.pdf) ("Compression Alignment Is Not Special: A Negative Result on Validation-Guided Pretraining Mixtures"). Not yet submitted to arXiv or SDR.
- **Final synthesis:** [experiments/12_final_conclusion_start_13Dec2026/results.md](experiments/12_final_conclusion_start_13Dec2026/results.md).

| Experiment (pre-registered) | Question | Result |
|---|---|---|
| [09](experiments/09_doge_stacked_alignment_controls_start_13Dec2026/results.md) DoGE-stacked tilt + alignment controls (PubMed, 144 runs) | Does the Zip-Mix tilt add to DoGE; is compression special? | Target −0.0185 (16/16) but broad +0.0089 [+0.0059, +0.0119] crosses the +0.010 guard; ties TF-IDF tilt (+0.0021); CR bins = domain matching |
| [10](experiments/10_nontopical_reference_control_start_13Dec2026/results.md) non-topical reference control (CPU) | Is the B4–B5 > B6–B7 edge target alignment? | Mostly not: non-topical web text reproduces a median 52% |
| [11](experiments/11_second_targets_replication_start_13Dec2026/results.md) legal + code targets (216 runs) | Does it generalize? | Within-domain gain generalizes (−0.030/−0.034 on DoGE, guard passes); TF-IDF beats Zip-Mix on legal (+0.0235), ties on code |
| [12](experiments/12_final_conclusion_start_13Dec2026/results.md) final synthesis | Verdict under a frozen rule | REFUTED as compression-specific; PARTIAL generic within-domain alignment; Q2 REFUTED (Cursor + Gemini agree) |
| [13](experiments/13_pubmed_doge_tfidf_fill_in_start_14Dec2026/results.md) PubMed TF-IDF-on-DoGE (128 runs) | Last gap in "compression is not special" | TF-IDF better by +0.0126 [+0.0096, +0.0155], 29/32 seeds; call N1_holds_pubmed_stacked |
| [14](experiments/14_seed_block_clustered_cis_start_14Dec2026/README.md) seed x block CIs | Do headlines survive eval-set resampling? | Yes for all target headlines; PubMed broad cost widens to [+0.002, +0.016] |
| [15](experiments/15_capacity_check_30m_pubmed_start_14Dec2026/results.md) ~29.5M-param capacity check (72 runs) | Do the claims flip with a 5.6x larger model? | No: within-domain gain −0.037 (12/12); TF-IDF beats Zip-Mix +0.017 (12/12); Zip tilt on DoGE weakens to −0.009 (not clearly ≠ 0) |
| [16](experiments/16_capacity_check_30m_legal_code_start_14Dec2026/results.md) ~29.5M-param capacity check on legal + code (96 runs) | Does the Exp15 picture hold on the other targets? | Within-domain gain −0.046 / −0.035 (8/8); Zip tilt on DoGE −0.023 / −0.040 (8/8, unlike PubMed's −0.009); TF-IDF better on legal (+0.034), tie on code |

The sections below describe the original project framing and the earlier screens (Exp02–08). They are kept for history; where they conflict with the table above, the table wins.

## Research question

Can validation-aligned compression buckets improve generalization over token-proportional sampling, Domain Reweighting with Minimax Optimization (DoReMi), Domain Reweighting with Generalization Estimation (DoGE), and strong modern data-selection methods at competitive total cost?

A small validation set describes a chosen target distribution. Success on that distribution does not establish universal optimality or artificial general intelligence. We separate unseen examples of the same target, retention on other domains, and genuinely new task-family transfer.

## Core idea (original framing; the compression-specific part is refuted, see TLDR)

Project framing ported from the May-2026 README (the hypothesis being tested, not a measured result; see the TLDR above for what the completed runs support).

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
paper_latex_and_notes/   # current preprint (arxiv_2026_compression_not_special/) + superseded drafts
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
