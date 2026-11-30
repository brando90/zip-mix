# Experiment 04 v2 — Joint Domain × Compression-Bin Pretraining Mixture Comparison

Completed 48/48 frozen cells; recovered cells: 0; full clean matrix: True.

Negative log-likelihood (NLL) is measured in nats per next-token prediction; lower is better.
Across 6 independent training seeds, the minimum possible two-sided exact binomial sign-test p-value is 0.03125.

## Per-Arm Held-Out Negative Log-Likelihood

| Arm | Complete seeds | Fresh Target W2 NLL [95% CI] | Fresh Broad W2 NLL [95% CI] | Continuity Target W1 NLL [95% CI] | Continuity Broad W1 NLL [95% CI] |
|---|---:|---|---|---|---|
| `token_proportional` | 6/6 | 5.20310 [5.19044, 5.21577] | 4.91922 [4.91366, 4.92478] | 5.17852 [5.16779, 5.18925] | 4.82001 [4.81532, 4.82471] |
| `zipmix_static` | 6/6 | 5.19263 [5.18809, 5.19718] | 4.92141 [4.91146, 4.93135] | 5.16301 [5.15536, 5.17065] | 4.82322 [4.81136, 4.83507] |
| `zipmix_domain_bin` | 6/6 | 4.81711 [4.80919, 4.82502] | 5.16108 [5.14993, 5.17222] | 4.76833 [4.75591, 4.78075] | 5.07290 [5.06035, 5.08546] |
| `domain_matched_zipmix` | 6/6 | 4.81840 [4.80743, 4.82938] | 5.15434 [5.14251, 5.16617] | 4.76343 [4.75351, 4.77335] | 5.06475 [5.05375, 5.07575] |
| `shuffled_domain_bin` | 6/6 | 5.25928 [5.10327, 5.41529] | 4.93781 [4.89538, 4.98024] | 5.22546 [5.06222, 5.38870] | 4.84558 [4.79327, 4.89788] |
| `within_domain_conditional` | 6/6 | 5.17236 [5.16163, 5.18308] | 4.92053 [4.91096, 4.93010] | 5.13994 [5.12945, 5.15043] | 4.82303 [4.81358, 4.83248] |
| `doremi` | 6/6 | 5.27716 [5.23471, 5.31960] | 4.90173 [4.89084, 4.91261] | 5.26131 [5.21754, 5.30507] | 4.82123 [4.80718, 4.83529] |
| `doge` | 6/6 | 4.81753 [4.80195, 4.83311] | 4.88520 [4.87853, 4.89187] | 4.76224 [4.74789, 4.77658] | 4.77819 [4.77183, 4.78456] |

## Primary Paired Comparisons (`zipmix_domain_bin` minus baseline)

| Baseline | Paired seeds | Fresh Target W2 diff [95% CI] | Fresh W2 raw p | Fresh W2 Holm p | Continuity Target W1 diff [95% CI] | W1 raw p | W1 Holm p | Fresh Broad W2 diff [95% CI] |
|---|---:|---|---:|---:|---|---:|---:|---|
| `token_proportional` | 6/6 | -0.38600 [-0.39533, -0.37667] | 0.03125 | 0.21875 | -0.41019 [-0.42396, -0.39642] | 0.03125 | 0.21875 | 0.24186 [0.23117, 0.25254] |
| `zipmix_static` | 6/6 | -0.37552 [-0.38085, -0.37020] | 0.03125 | 0.21875 | -0.39468 [-0.40578, -0.38357] | 0.03125 | 0.21875 | 0.23967 [0.22956, 0.24978] |
| `domain_matched_zipmix` | 6/6 | -0.00130 [-0.00825, 0.00566] | 0.6875 | 1 | 0.00490 [-0.00705, 0.01685] | 0.21875 | 0.4375 | 0.00674 [0.00271, 0.01076] |
| `shuffled_domain_bin` | 6/6 | -0.44217 [-0.59536, -0.28898] | 0.03125 | 0.21875 | -0.45713 [-0.61597, -0.29829] | 0.03125 | 0.21875 | 0.22327 [0.18356, 0.26298] |
| `within_domain_conditional` | 6/6 | -0.35525 [-0.36330, -0.34720] | 0.03125 | 0.21875 | -0.37161 [-0.38161, -0.36161] | 0.03125 | 0.21875 | 0.24055 [0.23322, 0.24788] |
| `doremi` | 6/6 | -0.46005 [-0.49660, -0.42350] | 0.03125 | 0.21875 | -0.49298 [-0.52511, -0.46084] | 0.03125 | 0.21875 | 0.25935 [0.24359, 0.27512] |
| `doge` | 6/6 | -0.00042 [-0.01807, 0.01722] | 1 | 1 | 0.00609 [-0.01256, 0.02475] | 0.21875 | 0.4375 | 0.27588 [0.26263, 0.28913] |

## Fixed-Exposure Within-Stratum Comparison (`within_domain_conditional` minus `token_proportional`)

- `target` (6/6 seeds): `-0.03858 [-0.04647, -0.03069]` nats/token, sign-test `p-val=0.03125`
- `broad` (6/6 seeds): `0.00302 [-0.00486, 0.01090]` nats/token, sign-test `p-val=0.6875`
- `fresh_target` (6/6 seeds): `-0.03075 [-0.04192, -0.01958]` nats/token, sign-test `p-val=0.03125`
- `fresh_broad` (6/6 seeds): `0.00131 [-0.00497, 0.00759]` nats/token, sign-test `p-val=0.6875`

**TLDR-end:** [zip-mix: joint domain-bin pretraining v2] All frozen pretraining cells completed and passed deterministic audit.

**Snapshot:**
`complete=48 expected=48; primary_arm=zipmix_domain_bin`
