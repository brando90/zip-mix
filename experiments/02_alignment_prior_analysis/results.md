# Experiment 02 alignment-prior pilot

**Status:** PILOT COMPLETE (scoring finished 11-29-2026; the 50,000-document grid and any model training are not part of this pilot)

**Last updated:** 11-29-2026 20:55 PT. The Phase 3–4 pilot section below is unchanged. A separate length-controlled follow-up is running; it has no corpus scores yet.

**Bottom line.** Q2 is not supported on this pilot. ZIP-FIT mean similarity is higher in high-CR buckets B6–B7 than in mid-CR buckets B4–B5 on all 27 draws (3 corpora × 3 alignment references × 3 seeds). The gap, B4+B5 mean minus B6+B7 mean, is −0.0459 to −0.0306 similarity units (1 − gzip normalized compression distance), and every document-resample 95 percent interval is negative. Zip-Mix maximum similarity gives the same call. Full tables: [`results/phase3_4_pilot_report.md`](results/phase3_4_pilot_report.md). Google Doc: <https://docs.google.com/document/d/1ISOrfAoetuwN9L9fbaf43OG1mxJuztO0MS9qA_XxfX0/edit>. `pdflatex` is not installed here, so `paper_latex_and_notes/results/02_alignment_prior_phase3_4.tex` has no PDF yet.

| Phase | State |
|---|---|
| Procedure and tests | DONE. [`PROTOCOL.md`](PROTOCOL.md). 14 unit tests. |
| Score 5,000 × 3 corpora × seeds 42, 123, 456 | DONE. First DCLM and Pile attempt failed on a missing zstd codec, then the same command completed after `zstandard` was installed. FineWeb-EDU files from the first attempt were kept. |
| Priors, permutation tests, report | DONE. Call `not_supported` for both aggregations: 0 of 9 corpus-by-reference settings pass both A and B. |
| 50,000-document grid and model training | Not run |

## Majority across the three corpus seeds (ZIP-FIT mean)

A is excess weight (sum-score alpha minus the B4+B5 document share) positive with one-sided permutation p < 0.05. B is mid-band mean minus high-band mean positive, same test. C is that positive gap inside at least three eligible byte-length quartiles. Pass requires 2 of 3 seeds. The null share is the document share, not 1/7.

| corpus | reference | A | B | C | excess range | mid-minus-high range |
|---|---|---|---|---|---|---|
| fineweb_edu | MMLU validation | fail | fail | fail | -0.0465 to -0.0451 | -0.04398 to -0.04247 |
| fineweb_edu | GSM8K train questions | fail | fail | fail | -0.0555 to -0.0538 | -0.04394 to -0.04235 |
| fineweb_edu | ARC-Challenge validation | fail | fail | fail | -0.0534 to -0.0518 | -0.04479 to -0.04317 |
| dclm | MMLU validation | fail | fail | fail | -0.0968 to -0.0815 | -0.04500 to -0.04366 |
| dclm | GSM8K train questions | fail | fail | fail | -0.1072 to -0.0906 | -0.04485 to -0.04386 |
| dclm | ARC-Challenge validation | fail | fail | fail | -0.1061 to -0.0904 | -0.04587 to -0.04437 |
| pile | MMLU validation | pass | fail | fail | 0.0274 to 0.0319 | -0.03121 to -0.03056 |
| pile | GSM8K train questions | pass | fail | fail | 0.0191 to 0.0240 | -0.03192 to -0.03125 |
| pile | ARC-Challenge validation | pass | fail | fail | 0.0217 to 0.0258 | -0.03289 to -0.03202 |

The Pile passes A only. Low-CR buckets score lower still, so the sum can shift toward B4–B5 without the mean in B4–B5 beating B6–B7.

Byte length almost determines the score (Spearman of length with ZIP-FIT MMLU similarity −0.995 to −0.977). Inside length quartiles the gap shrinks to about 0, and the longest quartile has almost no B6–B7 documents. LZ4 CR and gzip CR have Spearman about 0.98. The three short-question references reorder documents with Spearman above 0.996.

Permutation p-values near 1 on the negative gaps are the one-sided test for a positive gap. They are not an inconclusive result. Intervals, seeds, and the subtraction order are in the report.

**TLDR-end:** [zip-mix: exp02 phase3-4 pilot] Q2 is not supported: B6–B7 beats B4–B5 on ZIP-FIT mean similarity on all 27 draws (gap −0.0459 to −0.0306).

## Length-controlled follow-up (condition L1 and condition L2)

**Status:** RUNNING (started 11-29-2026 20:55 PT). No corpus document has been scored. Predictions are in [`phase3_4_length_controlled/PROTOCOL.md`](phase3_4_length_controlled/PROTOCOL.md). The predicted ZIP-FIT call on the 2,048-byte window, for both conditions, is `still_refuted`.

| Piece | State |
|---|---|
| Procedure, predictions, and unit tests | DONE before scoring. 11 new tests plus the locked 14. |
| Score 5,000 × 3 corpora × seeds 42, 123, 456, conditions L1 and L2 | Not started |
| Permutation tests, bootstrap intervals, report | Not started |

The locked pilot's decision rule is not the rule for this follow-up. `expt_v2` remains the 1,024-byte short-question window and is not this run.

**TLDR-end:** [zip-mix: exp02 length-controlled] Condition L1 and L2 are locked and not yet scored. The predicted ZIP-FIT call is still_refuted on both.
