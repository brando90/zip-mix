# Experiment 02 alignment-prior pilot

**Status:** RUNNING (started 11-29-2026 18:55 PT)

**Last updated:** 11-29-2026 19:05 PT

**Question.** Does ZIP-FIT mean similarity concentrate in P7 buckets B4–B5 rather than B6–B7, after subtracting the document share and after a byte-length split?

The procedure is locked in [`PROTOCOL.md`](PROTOCOL.md). No corpus score has been computed yet. The unit tests in `tests/test_prior_core.py` have passed (14 tests). Those tests are definition checks, not the corpus result.

| Phase | State |
|---|---|
| Procedure and tests | DONE |
| Score 5,000 documents × 3 corpora × seeds 42, 123, 456 | IN PROGRESS (FineWeb-EDU seed 42 written; seed 123 scoring) |
| Priors, permutation tests, report | PENDING |
| Model training | Not in this pilot |

Missing draws, if a stream fails, stay in the denominator. See `results/ncd_pilot_*_FAILED.json` when one exists.

## Interim, one draw only (not the Q2 call)

FineWeb-EDU, corpus seed 42, 5,000 documents, ZIP-FIT mean similarity (1 − gzip NCD) against the 200-string references. Document share of B4+B5 is 0.5826. Sum-score alpha of B4+B5 is lower than that share.

| Reference | alpha B4+B5 | excess (alpha − share) | mean B4 | mean B5 | mean B6 | mean B7 | mid mean minus high mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| MMLU validation | 0.5375 | −0.0451 | 0.0365 | 0.0525 | 0.0844 | 0.1133 | −0.0439 |
| GSM8K train questions | 0.5288 | −0.0538 | 0.0322 | 0.0475 | 0.0794 | 0.1107 | −0.0438 |
| ARC-Challenge validation | 0.5308 | −0.0518 | 0.0340 | 0.0495 | 0.0821 | 0.1138 | −0.0447 |

On this one draw, mean similarity rises from B4 through B7. B4+B5 does not beat B6+B7, and excess weight is negative. Spearman correlation of byte length with ZIP-FIT MMLU similarity is −0.993. Spearman correlation of LZ4 CR with gzip CR is 0.984. The three lowest MMLU scores are documents of 372,029, 215,920, and 99,377 bytes. The three highest are 512, 549, and 599 bytes. No permutation p-value yet. The other 8 draws are not in this table. The pre-registered call waits for them.

**TLDR-end:** [zip-mix: exp02 phase3-4 pilot] FineWeb-EDU seed 42 has negative mid-band excess (about −0.05) and mid-minus-high similarity about −0.044; the other eight draws are still running, so this is not the Q2 call.
