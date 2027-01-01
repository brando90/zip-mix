# Experiment 27 joint positive-control power, 01-01-2027

**As of 01-01-2027.** In the five-pair simulation with independent seed effects, the old 80% planning values held within Monte Carlo error. Joint pass probability was **80.37%** at a true +1.58-point gain in the seed-only scenario and **80.74%** at +1.80 in the archived shared-item scenario. Correlating the seed effects reduced the first estimate to **72.80%**. Experiment 25B's failure, the submission hold and the unopened real split remain in force.

## Simulation findings

The estimand is the probability a complete panel would clear all five gates at a fixed true validation accuracy difference, uniform 50% minus uniform 5%, equal-weighted across two synthetic sources and measured in percentage points (pp), higher is better. Each panel has 32 synthetic items per source and the stated number of paired seeds. Each of the 480 reporting rows uses 4,096 outer draws. Fixed alternatives and nuisance configurations reuse panels within each setting. Each two-way percentile calculation uses 20,000 joint seed-and-item bootstrap draws. Brackets below give 95% Wilson Monte Carlo intervals over panels, conditional on the model and the fixed bootstrap weight draws. The intervals do not include uncertainty in the archived variance or its transfer to validation.

The five-pair comparison below includes the fixed +1.50-point boundary and the old rounded +1.58 and +1.80 planning values. All five nuisance configurations gave the same joint counts. The table uses the conservative family and brackets report probability in percent. Each count has denominator 4,096.

| Variance scenario | Seed and item dependence | True +1.50 pp | True +1.58 pp | True +1.80 pp |
|---|---|---:|---:|---:|
| Seed only | Independent | 2,061 · 50.32 [48.79, 51.85] | 3,292 · 80.37 [79.13, 81.56] | 4,093 · 99.93 [99.78, 99.98] |
| Seed only | Correlated | 2,052 · 50.10 [48.57, 51.63] | 2,982 · 72.80 [71.42, 74.14] | 4,056 · 99.02 [98.67, 99.28] |
| Archived shared item | Independent | 2,067 · 50.46 [48.93, 51.99] | 2,397 · 58.52 [57.00, 60.02] | 3,307 · 80.74 [79.50, 81.92] |
| Archived shared item | Correlated | 2,041 · 49.83 [48.30, 51.36] | 2,417 · 59.01 [57.49, 60.51] | 3,255 · 79.47 [78.20, 80.68] |

At the boundary a symmetric continuous estimate meets the point minimum half the time in expectation, which caps true joint power there at 50%. All four five-pair intervals cover that value. At true +1.58 points under independent seed-only variation, simulated power rose from 80.37% with 5 pairs to 99.27% [98.96, 99.49] (4,066/4,096) with 40 pairs. With correlated seed effects it reached 77.17% [75.86, 78.43] (3,161/4,096) at 40. At +1.80 under independent seed and shared-item variation, 40 pairs gave 80.93% [79.70, 82.11] (3,315/4,096). The shared item mean carries the same variance at each seed count. These comparisons use the fixed grid and give no real split size, training budget or eligibility decision.

## What failed

These are marginal failure counts in the five-pair independent model with conservative Holm handling. They can overlap. The [complete CSV](power.csv) gives marginal and sole failure counts, joint passes and Monte Carlo intervals for all alternatives, dependence conditions, nuisance configurations and seed counts. In every reporting cell, the simulated joint event agreed panel by panel with the old simplified event. In this grid, the minimum was also the only criterion that ever failed alone.

| Variance scenario | True gain (pp) | Minimum | All seeds positive | Paired interval | Two-way interval | Holm |
|---|---:|---:|---:|---:|---:|---:|
| Seed only | 0.00 | 4,096 | 3,973 | 3,998 | 3,781 | 4,055 |
| Seed only | 1.50 | 2,035 | 0 | 0 | 0 | 0 |
| Seed only | 1.58 | 804 | 0 | 0 | 0 | 0 |
| Seed only | 1.80 | 3 | 0 | 0 | 0 | 0 |
| Archived shared item | 0.00 | 4,096 | 3,040 | 3,049 | 3,965 | 3,385 |
| Archived shared item | 1.20 | 3,259 | 21 | 21 | 266 | 46 |
| Archived shared item | 1.50 | 2,029 | 2 | 2 | 38 | 6 |
| Archived shared item | 1.58 | 1,699 | 0 | 0 | 20 | 3 |
| Archived shared item | 1.80 | 789 | 0 | 0 | 5 | 0 |

Synthetic Q1 and Q2 values changed the Holm failure count in 25 of the 96 seed-count, variance, dependence and Q0-effect settings. For example, among 4,096 five-pair independent shared-item panels with true Q0 = 0, Holm failed 3,385 times with the conservative cutoff, 3,338 with independent null nuisances, 3,303 with correlated null nuisances and 3,049 with either positive nuisance configuration. All 4,096 missed the +1.5-point minimum. This is a sensitivity of the Student test to a shared panel shift and the Holm ordering. It is conditional on a Gaussian model, with no evidence on the power or effect of either selector contrast. At true zero there were no full joint passes in any setting (each 0/4,096, 95% Wilson interval [0.00%, 0.09%]).

## Assumptions and remaining evidence

The [archived census](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/census.json) contributes a seed standard deviation of 0.20887 pp and an optional standard error of 0.34375 pp for the shared item mean, recovered by the [Experiment 26 recipe](../26_train_val_calibration_start_31Dec2026/PREREG.md#archived-variance-planning). For both simulations the item effect, when present, is common to all paired seeds using that synthetic panel. In the stress condition, 0.25 correlation between seed effects leaves a common seed component as the number of pairs grows. Shared-item variation places 0.50 correlation within synthetic groups of four while holding the macro item mean variance fixed. The registered Student tests and individual-pair/item resampling continue to treat their resampled units as independent. Their independence assumptions fail under the stress model and the Student intervals alone omit the shared item uncertainty. The observed lack of extra gate failures after the minimum is conditional on these synthetic assumptions. Seed-by-item interactions, source imbalance, bounded accuracy differences and the dependence of real seed and question outcomes remain unmeasured.

The archive measured a distinct held-out estimand across three benchmark sources. Experiment 25B's uniform 50% minus 5% accuracy gain was +1.173 pp over five paired seeds and 3,089 held-out questions, below +1.5 pp. Its paired 95% interval was [+0.914, +1.433] pp and its two-way 95% interval was [+0.481, +1.877] pp, with all five paired differences positive and Holm-adjusted one-sided p = 0.000347 against zero. That is a failed positive control. The [12-31-2026 receipts](../26_train_val_calibration_start_31Dec2026/results.md) provide historical aggregates. Real validation size, source and compression balance, duplicate counts, protected isolation and variance remain unverified. The owner-approved exports and provenance receipt must pass the [existing audit](../26_train_val_calibration_start_31Dec2026/README.md#audit-the-approved-exports) before the real split can be frozen. Submission remains on hold.

## Implementation verification

The 13 deterministic tests use synthetic fixtures for archive decoding, bootstrap weighting, strict thresholds, Holm ordering, failure accounting and a repeatable reduced grid. The full pinned-input execution produced 480 rows and 85,168 bytes. The [offline command](README.md#reproduce-offline) checks the full receipt byte for byte. These checks verify the implementation without producing new validation observations.
