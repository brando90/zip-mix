# Experiment 02 condition L3: does the B4–B5 edge survive a compressed-length control?

As of 12-02-2026 (America/Los_Angeles). Scored the same night. The procedure and the predicted calls were committed before any corpus document was scored (`b23db9a`). The locked Phase 3–4 report and the length-controlled report were not edited.

**Bottom line.** Matching each reference block's gzip length to the document window's gzip length does not remove the B4–B5 advantage. On the window's LZ4 compression ratio (CR), ZIP-FIT mean similarity in B4–B5 exceeds B6–B7 on 53 of 54 draws. The mean gap, B4+B5 minus B6+B7, is +0.00073 to +0.01260 similarity units of `1 − NCD`. The pre-registered call is **`literal_pass_not_goldilocks`** for condition L3, for both source families, for ZIP-FIT and for Zip-Mix. The predicted call was `still_refuted`. The match itself succeeded: the median absolute gzip miss is 0 bytes, and 8,610,668 of 8,640,000 block-window pairs are within 16 bytes.

Sum-normalized similarity (condition L4), which divides the shared compressed length by `C(x) + C(y)`, keeps the same call. Min-normalized similarity (condition L4b), which divides by `min(C(x), C(y))`, also keeps a B4–B5 advantage on the L2 sources (code, GSM8K solutions, STEM and biology). That advantage is a decline in the shared compressed length as the window CR rises. It is not an artifact of putting a shorter block in the NCD denominator.

This run does not train a model and does not measure held-out loss or benchmark accuracy. The blocks are alignment references. They are not a model test split. The result does not edit a paper claim.

## What the three conditions hold fixed

The draw is the length-controlled draw: 5,000 documents per corpus per seed, seeds 42, 123, and 456, the first 2,048 bytes of each document. All 9 draws finished. Zero draws are missing. Window sha256 sequences, stream counts, window gzip lengths, and window LZ4 CR match the length-controlled score files. Recomputed `1 − NCD` on the original 2,048-byte blocks matches the published ZIP-FIT means and Zip-Mix maxima with maximum absolute difference 0 on every draw.

Gzip is level 9 with `mtime=0`. `C(xy)` is the gzip length of the window followed by the block. Shared compressed length is `C(x) + C(y) − C(xy)`.

- **Condition L3** uses standard similarity `1 − NCD`. Each of 32 non-overlapping source spans contributes the prefix whose gzip length is closest to that window's gzip length. A tie keeps the shorter prefix.
- **Condition L4** keeps the original 2,048-byte blocks. Similarity is sum-normalized: shared compressed length divided by `C(x) + C(y)`.
- **Condition L4b** keeps those same blocks. Similarity is min-normalized: shared compressed length divided by `min(C(x), C(y))`.

Zip-Mix is the maximum over the 32 blocks. ZIP-FIT (arXiv:2410.18194) is the mean. The headline is ZIP-FIT on the window LZ4 CR. The full-document LZ4 CR is reported beside it. Excess weight is mid-band sum-score alpha minus the mid-band document share. Alpha adds 0.001 to every bucket, including empty buckets. The permutation test keeps the buckets fixed, shuffles similarities, and uses 10,000 shuffles with seed 42. The p-value is `(count of null statistics at least as large as the observed statistic + 1) / 10001`. The bootstrap interval is the 2.5 and 97.5 percentiles of 1,000 document resamples inside the seed, seed 43.

P7 edges are unchanged. B4 is [0.67, 0.73), B5 is [0.73, 0.80), B6 is [0.80, 0.90), B7 is [0.90, infinity). The low band is B1–B3.

## Calls

A corpus and alignment reference pass part A, and pass part B, only if at least 2 of 3 seeds pass. Part A is excess weight > 0 with permutation p < 0.05. Part B is the mean gap > 0 with the same test.

| Condition | Source family | Aggregation | Window CR call | Full-document CR call | Predicted window call |
|---|---|---|---|---|---|
| L3 | L1 questions | ZIP-FIT mean | `literal_pass_not_goldilocks` | `still_refuted` | `still_refuted` |
| L3 | L1 questions | Zip-Mix maximum | `literal_pass_not_goldilocks` | `still_refuted` | `still_refuted` |
| L3 | L2 long sources | ZIP-FIT mean | `literal_pass_not_goldilocks` | `still_refuted` | `still_refuted` |
| L3 | L2 long sources | Zip-Mix maximum | `literal_pass_not_goldilocks` | `still_refuted` | `still_refuted` |
| L4 | L1 questions | ZIP-FIT mean | `literal_pass_not_goldilocks` | `still_refuted` | `literal_pass_not_goldilocks` |
| L4 | L1 questions | Zip-Mix maximum | `literal_pass_not_goldilocks` | `still_refuted` | `literal_pass_not_goldilocks` |
| L4 | L2 long sources | ZIP-FIT mean | `literal_pass_not_goldilocks` | `still_refuted` | `literal_pass_not_goldilocks` |
| L4 | L2 long sources | Zip-Mix maximum | `literal_pass_not_goldilocks` | `still_refuted` | `literal_pass_not_goldilocks` |
| L4b | L1 questions | ZIP-FIT mean | `partial` | `still_refuted` | `literal_pass_not_goldilocks` |
| L4b | L1 questions | Zip-Mix maximum | `partial` | `still_refuted` | `literal_pass_not_goldilocks` |
| L4b | L2 long sources | ZIP-FIT mean | `literal_pass_not_goldilocks` | `still_refuted` | `still_refuted` |
| L4b | L2 long sources | Zip-Mix maximum | `literal_pass_not_goldilocks` | `still_refuted` | `still_refuted` |

`literal_pass_not_goldilocks` means every corpus passes A and B on at least 2 of its 3 alignment references, and B4–B5 does not beat B1–B3 on at least 2 alignment references in every corpus. `partial` means the pattern is complete and is neither that literal pass, nor a monotone pass, nor `still_refuted` (at most 4 of 9 settings passing A and B). `still_refuted` is the full-document CR call in every row: the same similarities, bucketed by the full document's LZ4 CR, do not clear A and B often enough.

Length is `length_decoupled` for L3, L4, and L4b. Window length standard deviation is 0. Spearman correlation of full-document byte length with L3 ZIP-FIT similarity is −0.121 to +0.013. L1 retarget is `partial_retarget` (cross-reference Spearman 0.538 to 0.958 for L3). L2 retarget is `retargets` (0.446 to 0.787 for L3). The match label is `match_ok`.

## Window CR: ZIP-FIT mean similarity under L3

Each range is the minimum and maximum across the three corpus seeds. The mean gap is in similarity units of `1 − NCD`. Positive means B4–B5 is higher than B6–B7. Excess weight is in share units.

| Corpus | Alignment reference | A | B | Mean gap, B4+B5 minus B6+B7 | Excess weight | Spearman(similarity, window CR) | Mean mid minus mean low |
|---|---|---|---|---|---|---|---|
| FineWeb-EDU | L1 MMLU questions | pass | pass | +0.00562 to +0.00606 | +0.00734 to +0.00908 | −0.496 to −0.488 | −0.00540 to −0.00476 |
| FineWeb-EDU | L1 GSM8K questions | pass | pass | +0.00585 to +0.00617 | +0.00822 to +0.01007 | −0.465 to −0.459 | −0.00619 to −0.00540 |
| FineWeb-EDU | L1 ARC questions | pass | pass | +0.00794 to +0.00827 | +0.01165 to +0.01296 | −0.480 to −0.470 | −0.00509 to −0.00495 |
| DCLM | L1 MMLU questions | pass | pass | +0.00566 to +0.00631 | +0.01585 to +0.01779 | −0.501 to −0.481 | −0.00178 to +0.00022 |
| DCLM | L1 GSM8K questions | pass | pass | +0.00564 to +0.00625 | +0.01640 to +0.01892 | −0.473 to −0.454 | −0.00337 to −0.00069 |
| DCLM | L1 ARC questions | pass | pass | +0.00731 to +0.00835 | +0.02190 to +0.02472 | −0.513 to −0.489 | −0.00200 to +0.00004 |
| Pile | L1 MMLU questions | pass | pass | +0.00197 to +0.00377 | +0.03617 to +0.03978 | +0.132 to +0.161 | +0.01525 to +0.01643 |
| Pile | L1 GSM8K questions | pass | pass | +0.00073 to +0.00233 | +0.02661 to +0.03121 | +0.135 to +0.156 | +0.01080 to +0.01191 |
| Pile | L1 ARC questions | pass | pass | +0.00353 to +0.00524 | +0.04195 to +0.04571 | +0.129 to +0.160 | +0.01599 to +0.01716 |
| FineWeb-EDU | L2 STEM and biology | pass | pass | +0.00722 to +0.00752 | +0.00878 to +0.01093 | −0.610 to −0.602 | −0.00864 to −0.00816 |
| FineWeb-EDU | L2 GSM8K solutions | pass | pass | +0.00668 to +0.00693 | +0.01067 to +0.01360 | −0.579 to −0.572 | −0.00898 to −0.00809 |
| FineWeb-EDU | L2 code | pass | pass | +0.00864 to +0.00893 | +0.01788 to +0.02116 | −0.722 to −0.716 | −0.01157 to −0.01145 |
| DCLM | L2 STEM and biology | pass | pass | +0.00796 to +0.00851 | +0.02152 to +0.02460 | −0.625 to −0.610 | −0.00651 to −0.00501 |
| DCLM | L2 GSM8K solutions | pass | pass | +0.00714 to +0.00745 | +0.02432 to +0.02830 | −0.613 to −0.603 | −0.00768 to −0.00572 |
| DCLM | L2 code | pass | pass | +0.00909 to +0.00940 | +0.03792 to +0.04415 | −0.728 to −0.718 | −0.01243 to −0.01071 |
| Pile | L2 STEM and biology | pass | pass | +0.00650 to +0.00786 | +0.02791 to +0.03062 | −0.046 to −0.023 | +0.00917 to +0.01006 |
| Pile | L2 GSM8K solutions | pass | pass | +0.00566 to +0.00656 | +0.01064 to +0.01352 | −0.216 to −0.203 | +0.00065 to +0.00133 |
| Pile | L2 code | fail | pass | +0.01175 to +0.01260 | −0.00919 to −0.00532 | −0.642 to −0.624 | −0.00945 to −0.00923 |

Part B fails on one draw: Pile, L1 GSM8K questions, seed 42. Mean gap +0.000726, bootstrap interval [−0.000135, +0.001528], permutation p = 0.158. The other two Pile seeds for that alignment reference pass, so the corpus passes part B. Every other L3 ZIP-FIT mean-gap permutation p-value is below 0.05. Forty-seven of the 54 are `1.0×10⁻⁴` (0 of 10,000 shuffles reached the observed gap).

Zip-Mix maximum similarity has the same L3 calls. Its mean gap is +0.000977 to +0.012671. The same Pile GSM8K seed-42 draw fails part B: gap +0.000977, bootstrap interval [−0.000022, +0.001920], permutation p = 0.112.

Pile L2 code passes part B and fails part A on all three seeds. Excess weight is negative, so the mid band does not exceed its document share. STEM and biology, and GSM8K solutions, pass both parts on the Pile, which is why the L2 family still clears the "2 of 3 alignment references" bar.

Reading the curves, with buckets that sum to fewer than 30 documents across the three seeds left off the figure:

- On FineWeb-EDU and DCLM, L2 code and the other L2 sources decline from B3 through B6. B4–B5 beats B6 because both sit on that downward slope. B1–B3 is higher than B4–B5. Spearman correlation with window CR for L2 code is −0.728 to −0.716.
- On the Pile, L1 rises from B2 into B5 and then drops at B6. Mean similarity in B4–B5 exceeds B1–B3 by about +0.011 to +0.017. That is a mid-band rise on the Pile short-question references. It is not present for L2 code, where B3 is higher than B4–B5 and excess weight is negative.
- The length-controlled L2 code gap was +0.00845 to +0.01172. The L3 code gap is +0.00864 to +0.01260. Matching gzip length did not shrink it.

![ZIP-FIT mean similarity by P7 bucket under L3](results/figures/l3_zipfit_mean_by_bucket.png)

![L2 code ZIP-FIT mean similarity under L3, L4, and L4b](results/figures/l2_code_zipfit_by_condition.png)

The second figure uses three different similarities. L3 is `1 − NCD`. L4 is sum-normalized similarity, about half of `1 − NCD` when the two gzip lengths match, because the denominator is the sum rather than the max. L4b is min-normalized similarity. The slopes are what the comparison uses. The vertical levels are not one shared unit.

## Why the slope remains after the gzip lengths match

On the length-controlled blocks, code gzip-compressed to about 892 bytes and GSM8K solutions to about 919, against about 1,012 for the windows. NCD then divides by the window. Condition L3 removes that gap in the inputs. Of 8,640,000 block-window pairs, 4,354,568 have gzip lengths equal to the byte, and 8,610,668 are within 16 bytes. The median absolute miss is 0.

Under that match, `1 − NCD` equals the shared compressed length divided by the window's gzip length, up to a miss of 0 bytes at the median. The similarity still falls as window CR rises, by about the same amount as before the match. The shared compressed length per byte of `C(window)` is smaller for high-CR windows.

Condition L4b makes the same point with the original blocks. For code, the block's gzip length stays near 892 bytes, below the B4 mean window gzip length (957) and the B6 mean (1,107), so the denominator is the block. Min-normalized similarity is then the shared compressed length divided by a quantity that does not grow with the window. L2 code Spearman correlation is still −0.500 to −0.383, and the mean gap is +0.00524 to +0.00860. The shared compressed length itself is smaller when the window is less compressible.

Condition L4 was predicted to keep the literal pass, and it does. L2 code Spearman correlation is −0.642 to −0.427, every value at or below −0.40. The L2 mean gap is +0.00216 to +0.00524. Sum-normalized similarity still contains `C(window)` in the denominator, and the shared compressed length is also falling, so both pieces point the same way.

L4b on the L1 sources is the one `partial` call. FineWeb-EDU and DCLM pass A and B on all three short-question references. The Pile passes A on all three and passes B on none: the high band is no longer lower once the denominator is the shorter string. Six of nine settings pass A and B, which is more than the `still_refuted` cap of four and short of a pass in every corpus.

On FineWeb-EDU seed 42, the highest L3 code window is a Python page on printing an array in reverse (similarity 0.1065, window CR 0.631, gzip length 855). The other four highest windows are an Excel SUM page, a Python strings page, an expected-value page, and a page defining values and variables. The five lowest include a Greek grammar note, a bilingual dictionary line, and a Sanskrit passage. The top of the list is expository web text with code and math examples. The byte-shuffle control on the first 200 FineWeb-EDU seed-42 windows still separates real blocks from an equal-length shuffle: L3 code mean similarity 0.0478 versus −0.0099, difference +0.0577, paired sign-flip p = `5.0×10⁻⁴` on 2,000 flips, seed 42. The same test passes for L3 STEM and biology (+0.0846) and L3 GSM8K solutions (+0.0729), and for L4 on the original blocks.

## Predictions against the measured calls

| Quantity | Predicted before scoring | Observed |
|---|---|---|
| L3 ZIP-FIT and Zip-Mix, both families, window CR | `still_refuted` | `literal_pass_not_goldilocks` |
| L4 ZIP-FIT and Zip-Mix, both families, window CR | `literal_pass_not_goldilocks` | `literal_pass_not_goldilocks` |
| L4b L1, window CR | `literal_pass_not_goldilocks` | `partial` |
| L4b L2, window CR | `still_refuted` | `literal_pass_not_goldilocks` |
| Full-document CR, every condition | `still_refuted` | `still_refuted` |
| Length, all three conditions | `length_decoupled` | `length_decoupled` |
| L1 retarget / L2 retarget | `partial_retarget` / `retargets` | `partial_retarget` / `retargets` |
| L3 match | `match_ok` | `match_ok` (median miss 0; 8,610,668 / 8,640,000 pairs within 16 bytes) |
| L3 Spearman inside −0.25 to +0.15 | yes | no (−0.728 to +0.161) |
| L3 absolute mean gap under 0.005 on a majority of draws | yes | no (8 of 54 draws) |
| L4 code Spearman at most −0.40 | yes | yes (−0.642 to −0.427) |
| L4b code and GSM8K-solution Spearman inside −0.25 to +0.25 | yes | no (code −0.500 to −0.383; solutions −0.390 to +0.043) |
| Any headline call `rescued_goldilocks` | no | no |

The missed L3 prediction came from expecting the matched gzip length to erase a savings / `C(window)` slope. The match erased the difference between `C(block)` and `C(window)`. The slope stayed, because the shared compressed length falls with window CR.

## Controls, command, and time

Positive control, before any corpus document was scored: an L2 code block compressed against itself scores 0.968, above a byte shuffle and above equal-length random bytes. Sum-normalized and min-normalized copies of that block also beat the shuffle. The length-controlled fixed-block control passed. Ten unit tests in this folder passed, and the existing Experiment 02 tests still passed (35 tests together), before the corpus run.

```bash
python3 -m pytest -q experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/test_compressed_length.py
python3 experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/run_compressed_length.py --workers 4
```

Scoring each draw took 40.6 to 46.3 seconds on 4 CPU workers. The nine draws' own wall clocks sum to 537 seconds, of which 398 seconds were scoring. That sum does not include the shared reference-curve build or the permutation and bootstrap summary. Python 3.12.3, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, datasets 5.2.0, lz4 4.4.5, pyarrow 26.0.1, zstandard 0.25.0, matplotlib 3.11.2. Pandas in the length-controlled run was 3.1.1. The replicated similarities still matched to the recorded float.

Google Doc: <https://docs.google.com/document/d/1c5ZuYddW5snbPOR59bWi8uxdFDY-wtTRq0WIVKdIa9k/edit>. Anyone-with-the-link sharing is not available from this Drive connector; the Doc is shared with Brando as a reader.

Per-seed rows, including bootstrap intervals, are in [`results/tests.csv`](results/tests.csv). The machine-readable call is [`results/decision.json`](results/decision.json). `--analyze-only` rebuilds the tables from the score CSVs. `qa_recompute.py` recomputed all 648 score rows from the raw CSVs, including the permutation p-values, and matched `tests.csv` and `decision.json`. The receipt is [`results/qa_recompute.json`](results/qa_recompute.json).

## What this does not say

No model was trained. No held-out negative log-likelihood or benchmark accuracy was measured. B7 and, on the web corpora, B1 are too thin to interpret. A literal win of B4–B5 over B6–B7, of about +0.001 to +0.013 similarity units after the gzip lengths match, is the measured comparison. It is not a mid-band peak above the low band on FineWeb-EDU or DCLM. The Pile short-question references do rise into B5. That rise is not shared by the code blocks, and it is not a training mixture.

**TLDR-end:** [zip-mix: exp02 L3 compressed length] Matched gzip lengths (median miss 0 bytes) leave the B4–B5 advantage in place: ZIP-FIT call literal_pass_not_goldilocks, gap +0.00073 to +0.01260, predicted still_refuted. Min-normalized similarity still declines with window CR, so the slope is in the shared compressed length.
