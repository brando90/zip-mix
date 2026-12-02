# Zip-Mix: validation-guided training-data mixtures

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/README.md>

**TLDR:** All `339` completed training runs (`Experiments 04–08`) and `195,000` scored alignment documents/windows (`Experiment 02`) are audited on `main`. Marginal compression-bin `zipmix_static` (`expt_v1`, `27/27`) trails compact Domain Reweighting with Generalization Estimation (DoGE) by `+0.41265` nats/token due to a `23.5496%` PubMed capacity ceiling. Removing that ceiling via joint `(domain, compression_bin)` Boltzmann weighting (`expt_v2`, `48/48` complete 11-29-2026) matches DoGE on held-out target NLL (`4.81711` vs `4.81753`, `p=1.0`), though domain-matched weighting accounts for the target gain (`-0.00130` diff, `p=0.6875`) with `+0.27588` broad regression; meanwhile fixed-exposure `within_domain_conditional` wins all `6/6` seeds over `token_proportional` (`-0.03075` fresh / `-0.03858` continuity nats, `raw p=0.03125`) without broad loss regression. Fine-tuning calibration (`Exp 07`, `SciQ`) stops under a low-headroom `+2 pp` bar (`+0.76/+0.80 pp` at `lr 2e-6`). A fresh-seed replication (`expt_v3`, `48/48`) confirms the within-stratum gain (`-0.03718` fresh-target nats, `12/12` seeds), and `Exp 08` (`96/96`) shows that gain and the broad regression both grow with tilt strength (`-0.01987` to `-0.06022` fresh target, `-0.00216` to `+0.01491` broad from `2x` to `16x`).

Zip-Mix builds on [Compel](https://openreview.net/forum?id=KFafeqE5fe), which filters pretraining data using compression ratios, and [ZIP-FIT](https://arxiv.org/abs/2410.18194), which estimates target alignment using compression distance. The intended benefit is inexpensive, target-aware data selection before expensive model training.

## Research question

Can validation-aligned compression buckets improve generalization over token-proportional sampling, Domain Reweighting with Minimax Optimization (DoReMi), Domain Reweighting with Generalization Estimation (DoGE), and strong modern data-selection methods at competitive total cost?

A small validation set describes a chosen target distribution. Success on that distribution does not establish universal optimality or artificial general intelligence. We separate unseen examples of the same target, retention on other domains, and genuinely new task-family transfer.

## Core idea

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

## Current work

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

## What the completed screen supports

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
paper_latex_and_notes/   # historical paper drafts and research notes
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
