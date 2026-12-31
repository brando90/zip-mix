# Experiment 26 planning and implementation results, 12-31-2026

**As of 12-31-2026.** The offline audit is implemented and verified on synthetic data. **WIP: real split certification.** The owner-approved candidate and protected exports and their provenance receipt are pending. The submission hold remains in effect.

## Scientific evidence and planning

The [completed Experiment 25B panel](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) validated 25/25 training runs plus the unmodified base. Uniform 50% minus uniform 5% gained **+1.173 percentage points** in equally weighted held-out biomedical accuracy (higher is better). The comparison used five paired training seeds and 3,089 questions across three benchmarks. The paired-seed Student 95% interval was [+0.914, +1.433] and the 20,000-draw seed-and-item 95% interval was [+0.481, +1.877]. The archived one-sided paired test against zero had Holm-adjusted p = 0.000347. All five differences were positive. The mean missed the fixed +1.5-point minimum. The archived panel determines this verdict. Experiment 26 ran no new outcome tests.

The pinned [census](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/census.json) implies a paired-seed standard deviation of **0.209 percentage points** for its contrast. The two-way interval gives a normal-equivalent standard error of 0.356 points, of which 0.344 points are modeled as a shared item component in the item-noise sensitivity. No variance estimate for the proposed validation split is available. The estimated item contribution comes from archived held-out data and need not carry over. Five seeds also give limited information about seed variation.

Each number below is a true validation accuracy difference in percentage points (uniform 50% minus uniform 5%, higher is better). Values give approximate 80% detection under the preregistered normal scenarios. The zero test uses one-sided alpha 0.025/3. The last two columns also require the estimate to reach +1.5 points. The approximation omits the separate interval checks, all-positive criterion and variance estimation. At a true value exactly equal to 1.5, estimate noise alone gives at most a 50% chance of reaching the point minimum under these symmetric scenarios.

| Hypothetical seed pairs | Against zero, seeds only | Against zero, archived item sensitivity | With minimum, seeds only | With minimum, archived item sensitivity |
|---:|---:|---:|---:|---:|
| 5 | 0.302 | 1.153 | 1.579 | 1.800 |
| 10 | 0.214 | 1.133 | 1.556 | 1.795 |
| 20 | 0.151 | 1.122 | 1.539 | 1.792 |
| 40 | 0.107 | 1.117 | 1.528 | 1.791 |

The small change with more seed pairs under the shared-item scenario reflects its assumed item noise floor. These scenarios do not specify a new seed count, budget or eligibility test. The proposed two-source validation metric has a different question population from the archived three-benchmark macro.

## Data evidence and implementation checks

- The 12-31-2026 [harvest receipt](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/CKPT_wave4.md), [pool manifest](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/qa_pool_manifest.json) and [results](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) describe the prior pool: 109,153 retained biomedical training blocks (44,163 MedMCQA, 64,990 PubMedQA), 64 development blocks, 1,024 target test blocks, 1,864 broad evaluation blocks and 5,261 benchmark items indexed.
- Those records provide aggregates and digests. They lack the prospective question rows, canonical origin mapping and complete row-level exclusion index. Real source-by-compression balance, duplicate-question counts and protected isolation are **unverified** for Experiment 26.
- **18/18 deterministic tests passed** on synthetic fixtures. The clean test assigned 256 training and 64 validation groups with zero joint distribution distance across eight source-by-compression cells. The exclusion index exercised all eight suites and 8,213 invented units. Separate tests blocked duplicate and contaminated candidates, incomplete or malformed coverage, digest mismatch and sparse or degenerate compression strata. These counts describe implementation tests only.

The [run instructions](README.md#audit-the-approved-exports) give the exact audit command for the approved exports. Freeze the IDs only after an owner-verified input passes the preregistered audit. The validation-only audit provides no basis to reopen selector comparisons or change the submission verdict.
