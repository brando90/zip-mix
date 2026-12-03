# Experiment 04 expt_v2 — Joint Domain × Compression-Bin Pretraining Mixture Results (A100 run)

**Status:** COMPLETE (`48/48` cells, 0 failed, 0 recovered, `full_clean_matrix=true`). Run on SNAP `skampere1` (NVIDIA A100, CUDA), run dir `runs/cuda_a100_skampere1_20261129`, started 11-29-2026 20:51 PT, finished 21:35 PT. Source repo commit on the run host: `d94e936`. Frozen-matrix fingerprint `0f2752740ec7441aa4c5e15fc22c4816af8d520735ecface0f2451589b51b53c`.

All numbers below come from the run's `analysis.json`/`analysis.md` (nats per next-token prediction; lower is better; 6 seeds; 95% Student-t intervals; exact two-sided sign tests; Holm correction over the 7 target contrasts).

## Bottom line (read this before the tables)

- **Fresh target: `zipmix_domain_bin` is tied with `doge` and `domain_matched_zipmix`.** Fresh target NLL 4.81711 vs doge 4.81446 (paired diff +0.00265 [-0.00927, +0.01458], raw p=1, Holm p=1) and vs domain_matched_zipmix 4.81840 (diff -0.00128 [-0.00810, +0.00553], raw p=0.6875, Holm p=1). No evidence it beats either.
- **Fresh broad: `zipmix_domain_bin` is worse than doge.** 5.16112 vs 4.88333 (diff +0.27779 [+0.26347, +0.29211], raw p=0.03125). It is also slightly worse than domain_matched_zipmix on fresh broad (+0.00670 [+0.00283, +0.01056]).
- **It does beat the weaker baselines on fresh target in all 6/6 seeds** (token_proportional, zipmix_static, shuffled_domain_bin, within_domain_conditional, doremi; diffs -0.35518 to -0.46935), but with 6 seeds the smallest possible two-sided sign-test p is 0.03125, and after Holm correction across 7 contrasts it is 0.21875, so none of these is significant at 0.05 after correction.
- Because the domain-matched arm does as well, the target gain is consistent with coming from the domain exposure, not within-domain compression binning.
- Claim limit: compact mechanism test (6 seeds), not a competitive-superiority claim.

## Full analysis (verbatim from analysis.md)

Completed 48/48 frozen cells; recovered cells: 0; full clean matrix: True.

Negative log-likelihood (NLL) is measured in nats per next-token prediction; lower is better.
Across 6 independent training seeds, the minimum possible two-sided exact binomial sign-test p-value is 0.03125.

## Per-Arm Held-Out Negative Log-Likelihood

| Arm | Complete seeds | Fresh Target W2 NLL [95% CI] | Fresh Broad W2 NLL [95% CI] | Continuity Target W1 NLL [95% CI] | Continuity Broad W1 NLL [95% CI] |
|---|---:|---|---|---|---|
| `token_proportional` | 6/6 | 5.20321 [5.19067, 5.21575] | 4.91929 [4.91367, 4.92491] | 5.17843 [5.16779, 5.18906] | 4.82011 [4.81546, 4.82476] |
| `zipmix_static` | 6/6 | 5.19266 [5.18807, 5.19725] | 4.92139 [4.91153, 4.93124] | 5.16309 [5.15554, 5.17063] | 4.82321 [4.81145, 4.83497] |
| `zipmix_domain_bin` | 6/6 | 4.81711 [4.80916, 4.82507] | 5.16112 [5.14993, 5.17230] | 4.76836 [4.75586, 4.78087] | 5.07295 [5.06036, 5.08554] |
| `domain_matched_zipmix` | 6/6 | 4.81840 [4.80727, 4.82952] | 5.15442 [5.14246, 5.16638] | 4.76353 [4.75336, 4.77371] | 5.06483 [5.05375, 5.07590] |
| `shuffled_domain_bin` | 6/6 | 5.25941 [5.10339, 5.41543] | 4.93805 [4.89539, 4.98072] | 5.22548 [5.06237, 5.38859] | 4.84588 [4.79326, 4.89850] |
| `within_domain_conditional` | 6/6 | 5.17230 [5.16166, 5.18293] | 4.92063 [4.91118, 4.93007] | 5.14004 [5.12963, 5.15044] | 4.82304 [4.81367, 4.83241] |
| `doremi` | 6/6 | 5.28646 [5.24021, 5.33272] | 4.90912 [4.89649, 4.92174] | 5.27496 [5.22394, 5.32598] | 4.82996 [4.81515, 4.84477] |
| `doge` | 6/6 | 4.81446 [4.80351, 4.82541] | 4.88333 [4.87252, 4.89415] | 4.75747 [4.74431, 4.77063] | 4.77896 [4.76602, 4.79189] |

## Primary Paired Comparisons (`zipmix_domain_bin` minus baseline)

| Baseline | Paired seeds | Fresh Target W2 diff [95% CI] | Fresh W2 raw p | Fresh W2 Holm p | Continuity Target W1 diff [95% CI] | W1 raw p | W1 Holm p | Fresh Broad W2 diff [95% CI] |
|---|---:|---|---:|---:|---|---:|---:|---|
| `token_proportional` | 6/6 | -0.38610 [-0.39536, -0.37684] | 0.03125 | 0.21875 | -0.41007 [-0.42398, -0.39615] | 0.03125 | 0.21875 | 0.24183 [0.23085, 0.25282] |
| `zipmix_static` | 6/6 | -0.37555 [-0.38097, -0.37013] | 0.03125 | 0.21875 | -0.39472 [-0.40588, -0.38357] | 0.03125 | 0.21875 | 0.23973 [0.22978, 0.24968] |
| `domain_matched_zipmix` | 6/6 | -0.00128 [-0.00810, 0.00553] | 0.6875 | 1 | 0.00483 [-0.00715, 0.01680] | 0.21875 | 0.4375 | 0.00670 [0.00283, 0.01056] |
| `shuffled_domain_bin` | 6/6 | -0.44229 [-0.59546, -0.28913] | 0.03125 | 0.21875 | -0.45712 [-0.61579, -0.29844] | 0.03125 | 0.21875 | 0.22306 [0.18313, 0.26299] |
| `within_domain_conditional` | 6/6 | -0.35518 [-0.36313, -0.34724] | 0.03125 | 0.21875 | -0.37167 [-0.38180, -0.36155] | 0.03125 | 0.21875 | 0.24049 [0.23323, 0.24775] |
| `doremi` | 6/6 | -0.46935 [-0.50990, -0.42880] | 0.03125 | 0.21875 | -0.50660 [-0.54575, -0.46745] | 0.03125 | 0.21875 | 0.25200 [0.23733, 0.26667] |
| `doge` | 6/6 | 0.00265 [-0.00927, 0.01458] | 1 | 1 | 0.01089 [-0.00837, 0.03015] | 0.21875 | 0.4375 | 0.27779 [0.26347, 0.29211] |

## Fixed-Exposure Within-Stratum Comparison (`within_domain_conditional` minus `token_proportional`)

- `target` (6/6 seeds): `-0.03839 [-0.04620, -0.03058]` nats/token, sign-test `p-val=0.03125`
- `broad` (6/6 seeds): `0.00294 [-0.00493, 0.01081]` nats/token, sign-test `p-val=0.6875`
- `fresh_target` (6/6 seeds): `-0.03092 [-0.04214, -0.01969]` nats/token, sign-test `p-val=0.03125`
- `fresh_broad` (6/6 seeds): `0.00134 [-0.00512, 0.00780]` nats/token, sign-test `p-val=0.6875`

**TLDR-end:** [zip-mix: joint domain-bin pretraining v2] All frozen pretraining cells completed and passed deterministic audit.

**Snapshot:**
`complete=48 expected=48; primary_arm=zipmix_domain_bin`

## Provenance and notes

- Receipts on SNAP: `/lfs/skampere1/0/brando9/zip-mix-exp04v2-11-29-2026/experiments/04_validation_guided_zipmix/expt_v2/runs/cuda_a100_skampere1_20261129/` (`analysis.md`, `analysis.json`, `manifest.json`, `frozen_config.json`).
- An earlier Apple Silicon MPS (fp32) run of the same matrix produced near-identical but not identical numbers (e.g. fresh target 4.81711 for zipmix_domain_bin vs 4.81753 for doge in that run); it is preserved in git history (commit 01fda83). This A100 run is the authoritative result.
