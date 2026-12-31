# Experiment 25 Light QA, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/QA.md>

**1 model, 1 stage.** Stanford Claude Opus 5.5 reviewed [e95b8d7](https://github.com/brando90/zip-mix/commit/e95b8d7) read-only. The verdict was **fail on framing**. The reviewer reproduced the seed means, intervals, p-values and Holm decision, checked the downstream control and found no inference from incomplete cells. The reviewer did not rerun the full archive audit. Codex revised and retested the draft without a second model pass.

| Finding | Resolution |
|---|---|
| Knowledge of the original results could determine the apparent threshold outcome | The abstract leads with unadjusted interval limits and discloses prior access. Section 6 and Appendix E explain the descriptive status and earlier predictions. |
| The registered combined 0.05 family claim is unjustified | The results and Appendix E withdraw it. Only the prospective question study uses a confirmatory family level of 0.025 under the test assumptions. Registration at [daf1147](https://github.com/brando90/zip-mix/commit/daf1147) is unchanged. |
| Confusing ordinary intervals with multiplicity-corrected tests | The abstract, Figure 5, Appendix D and report identify the unadjusted intervals. Only p-values receive the Holm adjustment. |
| Primary Legal hardware was implicit | The [prior checkpoint](../21_stratified_collisionfree_125m_start_26Dec2026/CKPT_exp21_22.md) identifies the 48 GB run as a repeat. The 16 GB run is primary. |
| Legal bootstrap sensitivity | Both percentile intervals are below zero. This is descriptive and uncertainty may be understated with five seeds. Both paired intervals cross zero. |
| Wall-time ratio source | The two trained-target score manifests give 471.84/26.82 and 729.26/32.94 seconds. The paper’s 17.6–22.1× range uses these wall times. The verifier now checks them. |
| Result time versus batch status | The first result landed at 16:34 Pacific ([c301bec](https://github.com/brando90/zip-mix/commit/c301bec)). The 16:53 Pacific base snapshot is later. |

The [number verifier](../../paper_latex_and_notes/icml_2027_compression_not_special/verify_numbers.py) detected 29/29 mutations, including a reversal of prior access and changes to the headline timing range and loss limit. The main text ends on page eight of both PDFs. Impact and AI disclosure start on page nine. Rerun from the repository root with the commands below.

```bash
P=paper_latex_and_notes/icml_2027_compression_not_special
python3 -B "$P/verify_numbers.py" --self-test
HF_HUB_OFFLINE=1 python3 -m pytest -q -p no:langsmith experiments/{17,18,19,20,21,22,23,24,25}*/test_exp*.py "$P/test_anonymous_supplement.py"
git diff --check
```

## Reproduction package

The [anonymous archive](../../paper_latex_and_notes/icml_2027_compression_not_special/icml2027_anonymous_supplement.zip) was built from [ce4df00](https://github.com/brando90/zip-mix/commit/ce4df00). Use this version for review. Its 1,966 members passed the independent identity scan, ZIP integrity check and offline extraction tests. The package contains code and selected receipts. It excludes raw corpora, checkpoints and private cluster paths.

SHA-256 `c0449d8179e9def9c5f2c152be2e4ed2138f7cf235d1e902173e1296d9ff62b0`.

## Repository checks

The 68 tests named above passed. The older experiment suites contributed 252 passing tests in an isolated checkout of the committed files. Five more checks passed against local frozen inputs for Experiments 06 and 07. Total **325 passed, 1 skipped**. The remaining historical check [requires the private Stage B data](../07_training_calibration/expt_v1/test_calibration.py#L128), absent from `07_training_calibration/expt_v1/data/stage_b/selection.npz`. No new Experiment 25 check was skipped. [Offline verification](RUNBOOK.md#verify-the-archived-snapshot-offline-12-30-2026) reproduces the saved margin and base census files.

## Wave 4 Light QA, 12-31-2026

**1 model, 1 stage.** Stanford Claude Opus 5.5 reviewed [c1a8949](https://github.com/brando90/zip-mix/commit/c1a8949) read-only. The verdict was **PASS_WITH_FIXES**. The reviewer confirmed the descriptive Part A numbers, the 20/25 census with no Q0–Q2 decision, the 5/10 ICML hold, and page-8/page-9 layout. No partial-cell inference leaked.

| Finding | Resolution |
|---|---|
| Cutoff step counts had no committed receipt | [batch_progress.csv](results/batch_progress.csv) now records the 23:12 Pacific log recovery and the 23:17 Pacific harvest. |
| Paper withheld the accuracy contrast for the wrong reason | [body.tex](../../paper_latex_and_notes/icml_2027_compression_not_special/body.tex) now cites the registration’s partial-cell rule. |
| README omitted the 12-31 assessment | The [root README](../../README.md) now links that assessment. |
| Harvest instructions disagreed | Harvesting finished cells is allowed at any time. The registered analysis still waits for 25/25 plus base. |
| Assessment said no new data were generated | The note now says Wave 4 generated no new pool and ran no new final test. |
| Verifier missed Last, First names and the 20/25 census | `verify_numbers.py` now checks those claims. Self-test is 30/30. |

## Final Experiment 25B review · 12-31-2026

Grok 4.7 (Cursor Ultra) independently checked the registration, final census, two-way intervals, paper, verifier and report at staged tree `282490a14de5326be7173cee6b1c70a60a743045`. Codex prepared the changes. Automated Claude work was on hold. Light review, 1 model, 1 stage. Verdict PASS_WITH_FIXES with zero critical issues.

The reviewer confirmed 25/25 plus base, the 1.173-point gain and the missed 1.5-point threshold. The coordinator corrected the assessment and checkpoint that still described 20/25 as current and changed the documentation from 29 to 31 negative tests. The historical snapshot remains dated. The suite passed 68 tests and all 31 mutations were detected. See [results](results.md).

The [anonymous supplement](../../paper_latex_and_notes/icml_2027_compression_not_special/icml2027_anonymous_supplement.zip) was rebuilt from committed source `28e4b570b57058223bec8bdfab5c1992244566dd`. Its offline replay, privacy scan of 1,966 entries and ZIP integrity check passed. SHA-256 `5da2b52ce8eff7cbae04856216914e5c8dc9c0f3beea966d30177299241ed98e`.
