# Experiment 27 source independence sensitivity · 01-01-2027

This post hoc check assesses how the source dependence assumption affects planning for the validation comparison of uniform 50% minus uniform 5% biomedical question share. It uses the two archived variance scenarios, fixed alternatives, decision rule, 4,096 panels, 20,000 bootstrap draws and nuisance grid from the [original protocol](../PREREG.md). The original implementation and CSV remain unchanged.

## Deviation from the source model

The [preregistration](../PREREG.md#variance-and-sensitivity-assumptions) specified independent sources. The [original simulator](../simulate.py#L70-L85) shared one seed effect across both sources. Its item draws are independent across sources conditional on that common effect. The label `independent` in [power.csv](../power.csv) refers to different seed pairs and different items within a source.

For a single paired seed, let *s* be the standard deviation of that common seed effect and *u* the standard error of the equal-source item mean. Each source’s item mean has variance 2*u*². The two source-level accuracy differences share only the seed effect, giving covariance *s*² and correlation *s*² / (*s*² + 2*u*²). At archived *s* = 0.20887 percentage points (pp), this gives 1.00000 with seed variation alone and 0.15583 with *u* = 0.34375 pp. The [correlation audit](source_correlations.csv) uses the first paired seed in each of 4,096 simulated validation panels, one observation per panel. In the five-pair reference model these correlations were 1.00000 and 0.17428. Under the independent-source models the population correlation is zero. Absolute sample correlations stayed below 0.027 across their 32 settings.

## Independent-source models

Each source here draws its own seed, item and nuisance effects. We compare two interpretations of the archived standard deviation (SD) of paired seed differences.

- `fixed_macro_sd` preserves the archived standard deviation for the equal-source average. Each independent source uses √2 times that standard deviation.
- `fixed_source_sd` assigns the archived standard deviation to each source. Averaging independent sources divides that standard deviation by √2.

Both preserve the archived standard error of the equal-source item mean. Both use the same paired seed resampling weights across sources and retain the original simplified comparison cutoff and positive-control margin. This check uses only the checksum-pinned archived aggregate. Experiment 25B remains a failed control, the real split remains unopened and submission remains on hold.

## Five-pair planning results

Power is the probability of passing all five original gates on the same simulated validation panel. Higher accuracy favors the 50% biomedical question share over 5%. Each true difference is 50% minus 5%, measured in percentage points. The table holds the two nuisance p-values at one for Holm adjustment, with independent seed pairs and independent items within each source. Entries show passes out of 4,096 panels, percent and 95% Wilson Monte Carlo interval in percent. Each panel has 32 items per source. The intervals condition on the model and the fixed 20,000 bootstrap draws and exclude uncertainty in transferring historical variance to validation.

| Variation | Source model | +1.50 pp | +1.58 pp | +1.80 pp |
| --- | --- | ---: | ---: | ---: |
| Seed only | Historical shared seed | 2,061 · 50.32 [48.79, 51.85] | 3,292 · 80.37 [79.13, 81.56] | 4,093 · 99.93 [99.78, 99.98] |
| Seed only | Independent, fixed average SD | 2,064 · 50.39 [48.86, 51.92] | 3,313 · 80.88 [79.65, 82.06] | 4,093 · 99.93 [99.78, 99.98] |
| Seed only | Independent, fixed source SD | 2,064 · 50.39 [48.86, 51.92] | 3,637 · 88.79 [87.79, 89.72] | 4,096 · 100.00 [99.91, 100.00] |
| Seed and item | Historical shared seed | 2,067 · 50.46 [48.93, 51.99] | 2,397 · 58.52 [57.00, 60.02] | 3,307 · 80.74 [79.50, 81.92] |
| Seed and item | Independent, fixed average SD | 2,027 · 49.49 [47.96, 51.02] | 2,425 · 59.20 [57.69, 60.70] | 3,293 · 80.40 [79.15, 81.58] |
| Seed and item | Independent, fixed source SD | 2,037 · 49.73 [48.20, 51.26] | 2,420 · 59.08 [57.57, 60.58] | 3,306 · 80.71 [79.48, 81.89] |

Holding the SD of the equal-source average fixed preserves the Gaussian distribution of the macro seed effect. The small differences from [the historical estimates](../results.md) reflect Monte Carlo variation. At +1.58 pp with seed variation alone, both the original and fixed-average intervals contain 80%. Holding each source's SD fixed reduces the variance of the average and raises power to 88.79%. At +1.80 pp with item variation, the item mean already contributes most of the variance, so power changes little. Neither the archive nor this simulation identifies the actual source dependence of a future split.

## Reproduce offline

The [script](source_sensitivity.py) uses random streams keyed by `[20270101, pairs, dependence_index, source_index]` with zero-based indices. From each stream it retains one 32-item block of the archived generator and draws independent source-specific Q0, Q1 and Q2 noise across sources. Within each source, each seed pair sees the same item panel. The stress condition preserves seed correlation 0.25 and item correlation 0.50 within groups of four. Nuisance contrast correlations remain 0 or 0.50 as registered. Sources share the same bootstrap seed indices and use separate item weights. The [960 rows](independent_power.csv) include both scaling assumptions, all original cells, marginal and sole failure counts, and paired comparisons to the historical simplified event. The CSV's `dependence` field describes dependence within sources. The scaling choices reuse random draws.

From the repository root with the [original dependencies](../README.md#reproduce-offline), verify both outputs and the full test suite.

```bash
set -eo pipefail
study=experiments/27_joint_positive_control_power_start_01Jan2027
src=68f79b9810281c95427a51cbb42f50c21c959a9e:experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/census.json
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m unittest discover -s "$study"
git show "$src" | python3 -B "$study/expt_v1/source_sensitivity.py" --correlations | cmp "$study/expt_v1/source_correlations.csv" -
git show "$src" | python3 -B "$study/expt_v1/source_sensitivity.py" | cmp "$study/expt_v1/independent_power.csv" -
```
