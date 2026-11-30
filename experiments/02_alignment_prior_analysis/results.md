# Experiment 02 alignment-prior pilot

**Status:** RUNNING (started 11-29-2026 18:55 PT)

**Last updated:** 11-29-2026 18:55 PT

**Question.** Does ZIP-FIT mean similarity concentrate in P7 buckets B4–B5 rather than B6–B7, after subtracting the document share and after a byte-length split?

The procedure is locked in [`PROTOCOL.md`](PROTOCOL.md). No corpus score has been computed yet. The unit tests in `tests/test_prior_core.py` have passed (14 tests). Those tests are definition checks, not the corpus result.

| Phase | State |
|---|---|
| Procedure and tests | DONE |
| Score 5,000 documents × 3 corpora × seeds 42, 123, 456 | IN PROGRESS |
| Priors, permutation tests, report | PENDING |
| Model training | Not in this pilot |

Missing draws, if a stream fails, stay in the denominator. See `results/ncd_pilot_*_FAILED.json` when one exists.

**TLDR-end:** [zip-mix: exp02 phase3-4 pilot] Procedure is locked and scoring has not finished, so Q2 has no result yet.
