# Experiment 25 — Clean loss margins and biomedical transfer, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md>

**Status:** Complete on 12-31-2026. The registered positive control missed its 1.5-point minimum.

**Last updated:** 12-31-2026 14:58 CST

In the descriptive reanalysis, the cheaper lexical selector met the chosen 0.005 nats/token loss tolerance on **one of two** targets. The Legal result still allows a useful compression benefit. The [registration](PREREG.md) at [daf1147](https://github.com/brando90/zip-mix/commit/daf1147) followed prior access to the unfiltered results and the primary Legal mask. This is an analysis of existing runs. The biomedical training study is separate.

| Phase | State | Evidence |
|---|---|---|
| A. Full audit | DONE | [90/90 training runs and base](results/audit.json), four cohorts |
| A. Margin | DONE | [1/2 pass](results/margins.json), joint criterion missed |
| Code split | DONE | [1,967/2,048 broad blocks retained](results/code_split.json) |
| B. Biomedical pool | DONE | [109,153 biomedical and 198,337 broad training chunks](results/qa_pool_manifest.json) |
| B. Training | DONE | All 25/25 runs and 1/1 unmodified base validated. |

## Clean target loss

Held-out negative log-likelihood in nats per token, gzip maximum minus the Data Selection with Importance Resampling (DSIR) adaptation with exact unigrams and hashed bigrams. Negative favors gzip. Each row uses all five paired seeds 210–214 for the 124 million parameter model. Intervals are two-sided 95% paired Student intervals (4 degrees of freedom) and 20,000-draw two-way seed and block percentile intervals. The latter resample blocks, which may share documents. Neither measures uncertainty across new domains. The second Legal run repeats the seeds.

| Target | Retained test blocks | Mean [paired interval] | Two-way interval | One-sided p | Holm p | Within tolerance |
|---|---:|---:|---:|---:|---:|---|
| PubMed | 1,012/1,024 | +0.001125 [−0.002942, +0.005192] | [−0.001695, +0.004108] | 0.00695 | 0.01390 | Yes |
| Legal | 901/1,024 | −0.002886 [−0.006220, +0.000448] | [−0.005616, −0.000186] | 0.07657 | 0.07657 | No |
| Legal, hardware repeat | 901/1,024 | −0.003151 [−0.007584, +0.001282] | [−0.006614, −0.000242] | n/a | n/a | Descriptive |

The one-sided null is a gzip advantage of at least 0.005 nats/token (about 0.5% perplexity). We compared the two Holm-adjusted p-values to 0.025. All reported intervals are unadjusted for multiplicity. The largest lexical loss compatible with the paired intervals is 0.002942 on PubMed and 0.006220 on primary Legal. Both Legal two-way intervals fall below zero, while both paired intervals cross zero. The bootstrap is a descriptive sensitivity analysis. With only five seeds and correlated blocks, it may understate uncertainty. The tolerance is a cost trade-off chosen for this study. Smaller gains remain possible.

### Interpretation of the registration, 12-30-2026

**Deviation from the planned error claim.** We withdraw the combined 0.05 family-error claim in the frozen protocol. The original unfiltered paired intervals already excluded −0.005 on PubMed and included it on Legal. Part A's estimates and adjusted p-values describe those data conditional on the analysis choices. They do not provide independent confirmation. Only the prospective downstream tests in B retain a confirmatory Holm family level of 0.025 under the test assumptions. The tolerance appeared in [Experiment 17 M1](../17_matched_granularity_and_baselines_start_25Dec2026/PREREG.md) and [Experiment 19 S3/S4](../19_nonrepeating_scaleup_125m_start_25Dec2026/PREREG.md) before this reanalysis. Both protocols used it for an earlier comparison.

The [Experiment 21 checkpoint](../21_stratified_collisionfree_125m_start_26Dec2026/CKPT_exp21_22.md#2b-wave-2-derisking-execution-12-28-2026-1414-cst) already identified the 48 GB run as the hardware replication. The original 16 GB Legal run is primary. The new registration says “primary Legal” without spelling out the device. The five seeds are shared.

[Light QA and resolutions](QA.md) record the changes to interpretation and reporting.

## Recovered cohorts and data checks

* The earlier Experiment 24 receipt omitted PubMed, the Legal hardware repeat and the unmodified base from the clean comparison. The [full replay](results/audit.json) includes seven contrasts on both target and broad loss for all three 25-cell cohorts. Maximum absolute shifts were 0.000662, 0.000544 and 0.000401 nats/token respectively for PubMed, primary Legal and the repeat (rounded upward). The earlier joint gate still fails. In the 15-cell Qwen study the 100% minus 20% PubMed broad-loss contrast moved by 0.001140, above 0.0010.
* For Qwen, 5,047/5,261 benchmark items survived. The same biomedical accuracy difference was −0.6801 percentage points (higher is better, three seeds, paired 95% interval [−0.7648, −0.5953], two-way [−1.5070, +0.1457]). The largest macro shift was 0.1438 points, below 0.30. The unmodified base scored 40.4701% on the cleaned biomedical macro, a single evaluation. See [all six contrasts, masks and base](results/audit.json). The masks remove exact or lexical hits. They cannot establish absence of paraphrases or undo prior selection on development data.
* [Per-cell receipts](results/exp22_provenance.json) record Transformers 4.51.3 and PyTorch 2.6.0+cu124 on all five seed-311 cells and the base. Seeds 310 and 312 lack these fields in all ten metrics files. The original reduction precision was unlogged. No software identity is inferred from a filename.
* Code retained its 64 development blocks, 1,024 target blocks and existing score arrays. The fresh exact-row and 13-word check removed 81 broad blocks matching training. No new Code training occurred.

## Biomedical data preparation

The strict packed-block scan removed 242/44,405 MedMCQA chunks, 10/65,000 PubMedQA chunks and 384/198,721 broad training chunks. It retained 1,864/1,913 broad evaluation blocks, excluding one benchmark or holdout match and 48 training matches. The new selector input contains 44,163 MedMCQA and 64,990 PubMedQA blocks, with 64 development and 1,024 target evaluation blocks. For this single run, gzip scoring took 82.89 seconds with 16 workers and lexical importance scoring took 1.64 seconds. This is preprocessing evidence only.

## Biomedical transfer as of 12-31-2026

Increasing the biomedical question share from 5% to 50% raised average accuracy by **1.173 percentage points** on five of five matched seeds. This fell short of the [registered minimum](PREREG.md) of 1.5 points. Both intervals exclude zero, but the decision also requires the minimum effect. The study therefore cannot establish whether gzip improves accuracy over either lexical selector.

All [25 training runs plus the base](results/census.json) passed the [reader](analyze25.py). Each Qwen2.5-0.5B run used 29,999,104 tokens. Seeds 320–324 pair the five policies. We average accuracy on PubMedQA (1,000 questions), MedMCQA (1,000) and MMLU biomedical (1,089) with equal benchmark weights. Higher is better. Each contrast below is first minus second in percentage points.

| Comparison | Mean | Paired 95% interval | Seed and item 95% interval | One-sided p | Holm p |
|---|---:|---:|---:|---:|---:|
| Uniform 50% minus 5% | +1.173 | [+0.914, +1.433] | [+0.481, +1.877] | 0.000116 | 0.000347 |
| gzip minus importance resampling | −0.131 | [−0.572, +0.310] | [−0.548, +0.259] | 0.772394 | 1.000 |
| gzip minus lexical centroid | −0.084 | [−0.407, +0.238] | [−0.453, +0.282] | 0.746067 | 1.000 |

The last two comparisons use a fixed 50% share and are descriptive because the control missed its minimum. We used paired Student t intervals over five seeds and percentile intervals from 20,000 two-way bootstrap draws (seed 0, shared sampled seeds across benchmarks, items resampled within each benchmark). The one-sided paired tests compare gains with zero. Holm adjustment covers all three tests at 0.025. Neither interval measures transfer to new domains. The [full record](results/census.json) includes every seed, the general benchmarks and losses. The 25 new runs are separate from the 1,210 primary runs through Experiment 22.

## Historical cutoff before the final five runs arrived

At 00:31 CST on 12-31-2026, [the interim census](https://github.com/brando90/zip-mix/blob/901e8de/experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/census.json) recorded 20/25 training cells and 1/1 base evaluations complete. The five missing cells were `bioqa_50_dsir_tilt4x` on seeds 320–324. Five finite local batches started at 16:44 Pacific on 12-30-2026 on SNAP, host `mercury1`. The tmux sessions `zm25_320`, `zm25_321`, `zm25_322`, `zm25_323` and `zm25_324` own devices 4–8 respectively. These are direct foreground programs without Slurm job IDs or inference servers. Each batch logs its final process and device status. Active training must finish before release can be verified. No downstream contrast is computed from the incomplete set.

The 20 completed cells passed the registered receipt checks: Qwen2.5-0.5B, Transformers 4.51.3, PyTorch 2.6.0+cu124, 29,999,104 tokens, zero repetition, and the frozen pool digest. The last-arm directories contain mixture records and no metrics files yet. The [progress receipt](results/batch_progress.csv) now holds the 23:12 Pacific cutoff rows, recovered from the still-present training logs, and a 23:17 Pacific harvest. At 23:12 Pacific the logs showed step 914/1,831 on seeds 320, 321 and 323, and step 1,371/1,831 on seeds 322 and 324. At 23:17 Pacific the logs showed step 1,371/1,831 on seeds 320, 321, 322 and 324, and step 914/1,831 on seed 323. At 23:20 Pacific all five last-arm logs were at step 1,371/1,831. Devices 4–8 remained at 99–100% utilization. Polling then stopped. The jobs release devices on exit. No server was started. New paid API spend was $0.00.

The [training-only check](results/sanity.json) verified 25/25 schedules. The fixed-batch loss fell from 2.2004 to 0.1034 nats/token over 12 steps. Those weights were discarded. The manifest inherits the Experiment 23 preparation code name. This is the separately registered A4000 variant. No comparison was available at that cutoff.

The unmodified Qwen2.5-0.5B model scored **40.1717% biomedical** and **37.8130% general** macro accuracy. Higher is better. Equal-weight benchmark means use PubMedQA 587/1,000, MedMCQA 294/1,000 and MMLU biomedical 353/1,089, then ARC-Challenge 373/1,172 and HellaSwag 438/1,000. Held-out loss was 2.387016 nats/token on 1,024 target blocks and 2.374116 on 1,864 broad blocks, lower is better. This single base evaluation has no training-seed interval. [Metrics](results/runs/base_unmodified/metrics.json), [per-item correctness](results/runs/base_unmodified/downstream_preds.npz) and [per-block losses](results/runs/base_unmodified/heldout_nll.npz) reproduce the census locally.

The [runbook](RUNBOOK.md) reproduces the analysis offline. See the [review history](QA.md).

**TLDR-end:** [zip-mix: biomedical transfer] The 1.173-point gain missed the 1.5-point minimum. All 25 training runs and the base validated.
