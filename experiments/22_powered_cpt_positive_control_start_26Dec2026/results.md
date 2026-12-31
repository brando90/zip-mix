# Experiment 22 — Native-token continual pretraining of Qwen2.5-0.5B, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/22_powered_cpt_positive_control_start_26Dec2026/results.md>

**Status:** COMPLETE, 15/15 training cells plus the unmodified base. Framework provenance is partial.

**Last updated:** 12-30-2026 18:49 CST

Training on 100% instead of 20% PubMed lowered held-out target loss by 0.02994 nats per token but gave no clear gain in biomedical multiple-choice accuracy. **Use Section 4 for the revised primary comparison.** The original results in Sections 2–3 precede the seed-311 rerun.

| Phase | State | Evidence |
|---|---|---|
| Initial 15 cells and base, 12-28-2026 | DONE | [Original results](results/analysis.json), mixed environment reported for seed 311 |
| Replace five seed-311 cells and base, 12-29-2026 | DONE | [Revised results](results/analysis_clean_seed311.json), still three independent training seeds |
| Later sensitivity analysis, 12-30-2026 | DONE | [Experiment 25 overlap audit](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/audit.json) and [software records](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/exp22_provenance.json) |

## 1. Design and limitations

Each of five arms used seeds 310–312 and 59,998,208 native tokens per run. The [pool](results/qwen_pool_manifest.json) contained 294,420 PubMed and 198,721 broad training chunks, 64 development blocks, 1,024 target and 1,913 broad evaluation blocks. The [registration](PREREG.md) anticipated about 950,000 broad chunks, 2,048 broad evaluation blocks and a 151,936-entry vocabulary. The tokenizer exposed 151,665 entries. The training run used a microbatch of four and eight accumulation steps, preserving the planned effective batch of 32.

Lower negative log-likelihood (NLL) in nats per token and higher accuracy are better. Differences subtract the second named arm from the first. P0 compares 100% flat PubMed with 20% PubMed plus 80% broad text. Other contrasts compare selection methods within 100% PubMed. DSIR denotes the Data Selection with Importance Resampling adaptation with exact unigrams and 131,072 hashed bigram bins. TF-IDF denotes term frequency–inverse document frequency. Scoring the 294,420 PubMed chunks took 157.61 seconds for gzip, 6.08 for DSIR and 23.99 for TF-IDF in a single timing run. The earlier 830× ratio compares nominal gzip worker-seconds with DSIR wall time. Gzip took 25.9× as long by elapsed time.

The primary biomedical macro gives equal weight to PubMedQA (1,000), MedMCQA (1,000) and MMLU-Biomedical (1,089). General macro averages ARC-Challenge (1,172) and HellaSwag (1,000). Accuracy differences use percentage points (pp). The secondary pooled analysis weights all items in each group equally. Two-way 95% confidence intervals resample seeds and blocks or items with 20,000 draws, stratifying by benchmark for macro accuracy. Paired Student intervals use the three seed differences (2 degrees of freedom).

## 2. Original arm means on 1,024 target and 1,913 broad evaluation blocks, 12-28-2026

| Arm (`59,998,208` exact native Qwen2.5 tokens, `0.0%` rep.) | Tgt NLL | Brd NLL | PubMedQA | MedMCQA | MMLU-Bio | **Bio Macro** | ARC-C | HellaSwag | **Gen Macro** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_unmodified` (0 steps) | 2.3906 | 2.3716 | 58.10 | 29.40 | 32.51 | 40.00 | 31.83 | 43.90 | 37.86 |
| `token_proportional` (20% PM / 80% brd) | 2.2876 | **2.2090** | **58.17** | **30.13** | **33.91** | **40.74** | 31.11 | 44.50 | 37.81 |
| `target_only_flat` (100% PM, flat) | 2.2577 | 2.3952 | 58.00 | 29.10 | 33.70 | 40.27 | **31.29** | 44.77 | **38.03** |
| `target_only_gzip_max_tilt4x` (100% PM) | **2.2570** | 2.3958 | 56.23 | 29.13 | 33.06 | 39.47 | 31.06 | **44.83** | 37.95 |
| `target_only_tfidf_max_tilt4x` (100% PM) | 2.2577 | 2.3960 | 56.87 | 29.23 | 33.33 | 39.81 | 30.69 | 44.67 | 37.68 |
| `target_only_dsir_tilt4x` (100% PM) | 2.2575 | 2.3958 | 56.97 | 29.03 | 33.46 | 39.82 | 30.97 | 44.50 | 37.74 |

## 3. Original item-pooled contrasts with two-way 95% intervals

| ID | Contrast (`A − B`) | Tgt NLL Δ (95% CI) | Brd NLL Δ | Bio Pooled Δ pp (95% CI) | Gen Pooled Δ pp (95% CI) |
|---|---|---:|---:|---:|---:|
| `P0` | `target_only_flat − tokprop` | **−0.02992** `[−0.03104, −0.02882]` | +0.18620 | −0.46 `[−1.26, +0.33]` | +0.21 `[−0.81, +1.26]` |
| `P1` | `gzip_max − tfidf_max` | −0.00071 `[−0.00118, −0.00024]` | −0.00017 | −0.33 `[−1.04, +0.31]` | +0.28 `[−0.32, +0.84]` |
| `P2` | `gzip_max − dsir` | −0.00049 `[−0.00096, −0.00002]` | +0.00003 | −0.35 `[−1.01, +0.32]` | +0.20 `[−0.41, +0.86]` |
| `P3a` | `tfidf_max − flat` | +0.00005 `[−0.00040, +0.00051]` | +0.00082 | −0.45 `[−1.08, +0.13]` | −0.37 `[−1.01, +0.28]` |
| `P3b` | `gzip_max − flat` | −0.00065 `[−0.00113, −0.00017]` | +0.00064 | −0.79 `[−1.83, +0.06]` | −0.09 `[−0.58, +0.40]` |
| `P3c` | `dsir − flat` | −0.00016 `[−0.00065, +0.00033]` | +0.00062 | −0.44 `[−1.13, +0.23]` | −0.29 `[−1.00, +0.35]` |

## 4. Primary macro comparison after rerunning seed 311, 12-29-2026

The original log describes a Transformers version change within seed 311. The [replacement records](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/exp22_provenance.json) show Transformers 4.51.3 and PyTorch 2.6.0+cu124 on **five of fifteen** training cells, all from seed 311, plus the base. All ten records from seeds 310 and 312 lack both versions. No record specifies the original loss reduction precision. Pairing is by seed. A common software environment across all cells cannot be verified.

| Arm (15/15 runs with seed 311 replaced) | Tgt NLL | Brd NLL | PubMedQA | MedMCQA | MMLU-Bio | **Bio Macro (%)** | ARC-C | HellaSwag | **Gen Macro (%)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_unmodified` (`tf 4.51.3`) | 2.3906 | 2.3716 | 58.70 | 29.40 | 32.42 | 40.17 | 31.83 | 43.80 | 37.81 |
| `token_proportional` (`20%` PM) | 2.2876 | **2.2090** | **58.17** | **30.23** | **33.76** | **40.72** | **31.23** | 44.37 | 37.80 |
| `target_only_flat` (`100%` PM) | 2.2577 | 2.3952 | 57.83 | 29.23 | 33.49 | 40.18 | 31.17 | 44.67 | **37.92** |
| `target_only_gzip_max_tilt4x` | **2.2570** | 2.3958 | 56.37 | 29.20 | 33.15 | 39.57 | 31.00 | **44.83** | **37.92** |
| `target_only_tfidf_max_tilt4x` | 2.2577 | 2.3960 | 56.63 | 29.23 | 33.36 | 39.74 | 30.75 | 44.67 | 37.71 |
| `target_only_dsir_tilt4x` | 2.2575 | 2.3957 | 56.93 | 28.97 | 33.39 | 39.76 | 30.92 | 44.57 | 37.74 |

| ID | Revised contrast (`A − B`) | Tgt NLL Δ (Paired $t_2$ 95% CI) | Brd NLL Δ | Bio Macro Δ pp (Paired $t_2$ / Two-Way 95% CI) | Gen Macro Δ pp (Paired $t_2$ 95% CI) |
|---|---|---:|---:|---:|---:|
| `P0` | `target_only_flat − tokprop` | **−0.02994** `[−0.03099, −0.02888]` | +0.18613 | −0.54 `[−0.65, −0.42]` / `[−1.34, +0.26]` | +0.12 `[−1.04, +1.28]` |
| `P1` | `gzip_max − tfidf_max` | −0.00073 `[−0.00125, −0.00020]` | −0.00020 | −0.17 `[−0.80, +0.46]` / `[−0.71, +0.34]` | +0.21 `[−0.91, +1.33]` |
| `P2` | `gzip_max − dsir` | −0.00048 `[−0.00113, +0.00016]` | +0.00009 | −0.19 `[−1.06, +0.68]` / `[−0.76, +0.38]` | +0.18 `[−1.07, +1.42]` |
| `P3a` | `tfidf_max − flat` | +0.00003 `[−0.00029, +0.00035]` | +0.00087 | −0.44 `[−1.30, +0.41]` / `[−1.03, +0.13]` | −0.21 `[−1.83, +1.40]` |
| `P3b` | `gzip_max − flat` | −0.00070 `[−0.00091, −0.00048]` | +0.00067 | −0.61 `[−2.01, +0.79]` / `[−1.41, +0.07]` | −0.00 `[−0.55, +0.55]` |
| `P3c` | `dsir − flat` | −0.00021 `[−0.00078, +0.00035]` | +0.00058 | −0.42 `[−1.58, +0.74]` / `[−1.10, +0.25]` | −0.18 `[−1.55, +1.19]` |

Gzip minus DSIR changed biomedical accuracy by −0.19 pp (paired 95% interval [−1.06, +0.68], two-way [−0.76, +0.38]). The target loss difference was −0.00048 nats/token [−0.00113, +0.00016] across seeds. The measurements allow small differences in either direction.

## 5. Filtered replay, 12-30-2026

The [later audit](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) evaluated the same predictions on 1,013/1,024 target blocks, 1,866/1,913 broad blocks and 5,047/5,261 benchmark items after lexical overlap exclusions. The biomedical macro retained 977 PubMedQA, 969 MedMCQA and 948 MMLU-Biomedical items. The base scored 40.4701% on those three benchmarks averaged equally, a single evaluation.

| P0, 100% minus 20% PubMed | Filtered mean | Paired 95% interval | Two-way 95% interval |
|---|---:|---:|---:|
| Target NLL, nats/token | −0.029948 | [−0.031072, −0.028824] | [−0.031057, −0.028840] |
| Broad NLL, nats/token | +0.187266 | [+0.185760, +0.188771] | [+0.179831, +0.194893] |
| Biomedical macro, pp | −0.6801 | [−0.7648, −0.5953] | [−1.5070, +0.1457] |

The broad loss difference moved by 0.001140 nats/token. This exceeds the [Experiment 24](../24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026/PREREG.md) stability limit of 0.0010. Filtering cannot rule out paraphrases or remove the effect of training on overlapping examples.

**TLDR-end:** [zip-mix: Experiment 22] Across three paired seeds the revised biomedical difference was −0.54 pp (paired 95% interval [−0.65, −0.42], two-way [−1.34, +0.26]). The loss improvement did not establish improved biomedical accuracy.
