# Experiment 02 length-controlled follow-up: does a fixed byte length rescue Q2?

As of 11-29-2026 (America/Los_Angeles). Scored the same evening. The procedure, including the predictions, was committed before any corpus document was scored (`b89ed86`). The locked Phase 3–4 report and its decision rule were not edited.

**Bottom line.** Fixing every scored string at 2,048 bytes removes the byte-length confound from the locked pilot. It does not produce a mid-band peak that beats both the low band and the high band. On the window's LZ4 compression ratio (CR), ZIP-FIT mean similarity in B4–B5 exceeds B6–B7 on 53 of 54 draws, and mid-band excess weight is positive on all 54, so the literal B4–B5 > B6–B7 comparison goes the other way from the locked pilot. The pre-registered call is **`literal_pass_not_goldilocks`** for condition L1 and for condition L2, for ZIP-FIT mean similarity and for Zip-Mix maximum similarity. B4–B5 does not clear the low band B1–B3 on enough alignment references in every corpus. Code blocks and GSM8K solution blocks still produce a decreasing similarity-versus-CR curve, because those blocks compress more tightly than the document windows. On the full-document LZ4 CR, the same pre-registered call is **`still_refuted`**.

This run does not train a model and does not measure held-out loss or benchmark accuracy. The blocks are alignment references, the strings inside gzip normalized compression distance (NCD). They are not a model test split.

## What the two conditions hold fixed

Similarity is `1 − NCD`. NCD uses gzip level 9 with `mtime=0`. Zip-Mix is the maximum similarity over the 32 reference blocks. ZIP-FIT (arXiv:2410.18194) is the mean similarity over the same 32 blocks. The two are not averaged. Excess weight is sum-score alpha minus the document share. Alpha adds 0.001 to every bucket sum, including empty buckets. The mean gap is the unweighted mean similarity in B4+B5 minus the unweighted mean similarity in B6+B7. Positive means B4–B5 is higher. The permutation test keeps the buckets fixed, shuffles similarities, and uses 10,000 shuffles with seed 42. The p-value is `(count of null statistics at least as large as the observed statistic + 1) / 10001`. The null share is the document share, not 1/7. The bootstrap interval is the 2.5 and 97.5 percentiles of 1,000 document resamples inside the seed, seed 43.

The window is the first 2,048 bytes of the document. Every reference block is 2,048 bytes cut from a concatenation, with no overlap and no repeated source text. The primary bucket axis is the LZ4 CR of that window. P7 edges are unchanged: B4 is [0.67, 0.73), B5 is [0.73, 0.80), B6 is [0.80, 0.90), B7 is [0.90, infinity). The low band is B1–B3.

- **Condition L1** concatenates the short-question sources: MMLU validation (question and choices, answer excluded), GSM8K train questions (solution excluded), and ARC-Challenge validation (answer key excluded).
- **Condition L2** uses three longer sources at the same block length: MMLU STEM and biology questions, GSM8K questions plus the worked solution, and HumanEval prompt plus canonical solution followed by MBPP train instruction plus code. Unit tests are excluded.

The draw is 5,000 documents per corpus per seed, seeds 42, 123, and 456, Hugging Face streaming shuffle with buffer 10,000, keeping documents of at least 2,048 bytes. This is not the locked pilot's 512-byte sample. Corpora: FineWeb-EDU `HuggingFaceFW/fineweb-edu` `sample-10BT`, DCLM `mlfoundations/dclm-baseline-1.0`, Pile `monology/pile-uncopyrighted`. All 9 draws finished. Zero draws are missing. 45,000 windows were scored.

Documents under 2,048 bytes that the stream saw and dropped: FineWeb-EDU 2,385 / 7,385, 2,508 / 7,508, and 2,442 / 7,442; DCLM 2,814 / 7,814, 2,749 / 7,749, and 2,875 / 7,875; Pile 6,654 / 11,654, 6,679 / 11,679, and 6,740 / 11,740. About one third of the web candidates and about 57 percent of the Pile candidates were shorter than the window.

## Calls

ZIP-FIT on the window CR is the headline. A corpus and alignment reference pass part A, and pass part B, only if at least 2 of 3 seeds pass. Part A is excess weight > 0 with permutation p < 0.05. Part B is the mean gap > 0 with the same test.

| Condition | Aggregation | Window CR call | Full-document CR call | Length | Cross-reference Spearman |
|---|---|---|---|---|---|
| L1 | ZIP-FIT mean | `literal_pass_not_goldilocks` | `still_refuted` | `length_decoupled` | `partial_retarget` (0.482 to 0.945) |
| L1 | Zip-Mix maximum | `literal_pass_not_goldilocks` | `still_refuted` | — | `retargets` (0.402 to 0.878) |
| L2 | ZIP-FIT mean | `literal_pass_not_goldilocks` | `still_refuted` | `length_decoupled` | `retargets` (0.462 to 0.808) |
| L2 | Zip-Mix maximum | `literal_pass_not_goldilocks` | `still_refuted` | — | `retargets` (0.528 to 0.743) |

`literal_pass_not_goldilocks` means every corpus passes A and B on at least 2 of its 3 alignment references, and the extra Goldilocks requirement fails: B4–B5 does not beat B1–B3 on at least 2 alignment references in every corpus. The monotone label also fails to cover every corpus. `still_refuted` means at most 4 of 9 corpus-by-reference settings pass both A and B. `length_decoupled` means the window length standard deviation is 0 and every corpus-by-reference group has at least 2 seeds with absolute Spearman correlation of full-document byte length and ZIP-FIT similarity below 0.20. `retargets` means the maximum cross-reference Spearman correlation is below 0.90. `partial_retarget` means that maximum is at least 0.90 and the minimum is at most 0.99.

The prediction recorded before scoring was `still_refuted` for both ZIP-FIT calls. The observed call is `literal_pass_not_goldilocks`. Length and the retarget labels match the predictions. The Spearman correlation of similarity with window CR was predicted to lie in about −0.35 to 0.15 for L1 and inside ±0.35 for L2. The observed ranges are −0.518 to +0.364 (L1) and −0.737 to +0.246 (L2). Those predictions were too narrow. The section on compressed length is the reason.

## Window CR: ZIP-FIT mean similarity

Each range is the minimum and maximum across the three corpus seeds. Excess weight and the mean gap are in similarity units of `1 − NCD` for the gap, and in share units for the excess. Every excess-weight permutation p-value on these 54 draws is `1.0×10⁻⁴` (0 of 10,000 shuffles reached the observed excess). The mean-gap permutation p-value is `1.0×10⁻⁴` on 53 draws. The exception is Pile, L1 GSM8K questions, seed 42: mean gap +0.00102, bootstrap interval [+0.00020, +0.00177], permutation p = 0.089, so part B fails on that seed and passes on the other two. Every one of the 54 bootstrap intervals for the mean gap lies above 0, including that seed. The decision uses the permutation test.

| Corpus | Alignment reference | A | B | Mean gap, B4+B5 minus B6+B7 | Excess weight | Spearman(similarity, window CR) | Mean mid minus mean low |
|---|---|---|---|---|---|---|---|
| FineWeb-EDU | L1 MMLU questions | pass | pass | +0.00549 to +0.00583 | +0.0099 to +0.0110 | −0.316 to −0.303 | +0.00219 to +0.00285 |
| FineWeb-EDU | L1 GSM8K questions | pass | pass | +0.00605 to +0.00634 | +0.0115 to +0.0128 | −0.397 to −0.394 | +0.00044 to +0.00124 |
| FineWeb-EDU | L1 ARC questions | pass | pass | +0.00817 to +0.00851 | +0.0149 to +0.0158 | −0.433 to −0.426 | +0.00075 to +0.00100 |
| DCLM | L1 MMLU questions | pass | pass | +0.00602 to +0.00683 | +0.0183 to +0.0206 | −0.465 to −0.428 | +0.00580 to +0.00788 |
| DCLM | L1 GSM8K questions | pass | pass | +0.00618 to +0.00672 | +0.0194 to +0.0218 | −0.488 to −0.468 | +0.00326 to +0.00604 |
| DCLM | L1 ARC questions | pass | pass | +0.00772 to +0.00864 | +0.0250 to +0.0277 | −0.518 to −0.497 | +0.00388 to +0.00598 |
| Pile | L1 MMLU questions | pass | pass | +0.00192 to +0.00362 | +0.0608 to +0.0659 | +0.342 to +0.352 | +0.02553 to +0.02682 |
| Pile | L1 GSM8K questions | pass | pass | +0.00102 to +0.00273 | +0.0536 to +0.0594 | +0.341 to +0.364 | +0.02082 to +0.02214 |
| Pile | L1 ARC questions | pass | pass | +0.00378 to +0.00541 | +0.0662 to +0.0712 | +0.256 to +0.280 | +0.02435 to +0.02560 |
| FineWeb-EDU | L2 STEM and biology | pass | pass | +0.00595 to +0.00623 | +0.0105 to +0.0119 | −0.382 to −0.374 | +0.00032 to +0.00090 |
| FineWeb-EDU | L2 GSM8K solutions | pass | pass | +0.00764 to +0.00781 | +0.0145 to +0.0170 | −0.624 to −0.616 | −0.00688 to −0.00625 |
| FineWeb-EDU | L2 code | pass | pass | +0.00845 to +0.00871 | +0.0168 to +0.0196 | −0.737 to −0.730 | −0.01066 to −0.01045 |
| DCLM | L2 STEM and biology | pass | pass | +0.00747 to +0.00789 | +0.0221 to +0.0249 | −0.560 to −0.521 | +0.00257 to +0.00407 |
| DCLM | L2 GSM8K solutions | pass | pass | +0.00801 to +0.00835 | +0.0292 to +0.0334 | −0.669 to −0.660 | −0.00543 to −0.00388 |
| DCLM | L2 code | pass | pass | +0.00861 to +0.00889 | +0.0336 to +0.0390 | −0.724 to −0.720 | −0.01027 to −0.00872 |
| Pile | L2 STEM and biology | pass | pass | +0.00517 to +0.00652 | +0.0549 to +0.0592 | +0.233 to +0.246 | +0.02061 to +0.02169 |
| Pile | L2 GSM8K solutions | pass | pass | +0.00683 to +0.00773 | +0.0332 to +0.0377 | −0.030 to −0.005 | +0.00744 to +0.00850 |
| Pile | L2 code | pass | pass | +0.01074 to +0.01172 | +0.0136 to +0.0173 | −0.459 to −0.440 | −0.00148 to −0.00091 |

ZIP-FIT similarity itself sits near 0.05 to 0.08. A copy of a reference block scores 0.972 against that block. The mid-versus-high gaps are about one tenth of that self-match, and about one tenth of the level of the similarity. The first 8 blocks and the first 16 blocks, in cut order, pass part B on the same 26 of 27 L1 draws and all 27 L2 draws.

Document share of B4+B5 on these windows: FineWeb-EDU 0.764 to 0.783 (3,821 to 3,915 of 5,000), DCLM 0.597 to 0.657 (2,985 to 3,285), Pile 0.564 to 0.565 (2,819 to 2,827). B6+B7 holds 881 to 984 FineWeb-EDU documents, 1,591 to 1,915 DCLM documents, and 750 to 812 Pile documents. B7 is empty on every FineWeb-EDU draw and holds 2 documents on DCLM and 3 on the Pile, so the high band is B6. B1–B3 holds 166 to 204 FineWeb-EDU documents, 94 to 124 DCLM documents, and 1,369 to 1,424 Pile documents. A low-band mean on FineWeb-EDU or DCLM is mostly B3.

Reading the curves, with buckets that average fewer than 30 documents left off the figure:

- Condition L1 on FineWeb-EDU and DCLM peaks at B4 and steps down through B5 and B6. The step from B4–B5 down to B6 is real and small. The step from B3 up to B4–B5 is smaller still, and on FineWeb-EDU it clears the permutation test for MMLU questions only.
- Condition L1 on the Pile rises from B1 through B5 and then drops at B6. Mean similarity in B4–B5 exceeds B1–B3 by about +0.021 to +0.027. That is the clearest mid-band rise in the run. The drop from B5 to B6 is smaller than the rise into B5.
- Condition L2 code, and L2 GSM8K solutions on FineWeb-EDU and DCLM, decline from B3 through B6. B4–B5 beats B6 because both sit on a downward slope. B1–B3 is higher than B4–B5. Spearman correlation with window CR is about −0.62 to −0.74.
- Condition L2 on the Pile splits. STEM and biology questions rise into B5. GSM8K solutions are nearly flat in CR (Spearman −0.030 to −0.005) and B4–B5 still beats both neighbors. Code declines from B3 onward.

![ZIP-FIT mean similarity by P7 bucket](../phase3_4_length_controlled/results/figures/zipfit_mean_by_bucket.png)

![B4+B5 mean similarity minus B6+B7 mean similarity](../phase3_4_length_controlled/results/figures/zipfit_mid_minus_high.png)

## Why the slope remains after the lengths match

Gzip length of a 2,048-byte block, mean over the 32 blocks: L2 code 892 bytes (811 to 1,007), L2 GSM8K solutions 919 (787 to 984), L1 ARC 980, L1 GSM8K questions 984, L1 MMLU 1,018, L2 STEM and biology 1,022. Gzip length of the document windows averages 1,020 to 1,053 on FineWeb-EDU and DCLM and 964 to 969 on the Pile (overall mean 1,012 across 45,000 windows).

When the block compresses more than the window, NCD puts the block's compressed length in the denominator and the similarity moves like the joint-compression savings divided by the window's compressed length. Code and worked solutions are in that regime on the web corpora, so similarity falls as CR rises, and B4–B5 beats B6–B7 for that reason. MMLU blocks sit near the web windows and above the Pile windows. On the Pile, the short-document advantage of B6–B7 is gone and the MMLU curves rise into B5.

Full-document byte length is no longer the driver. Spearman correlation with ZIP-FIT similarity is −0.108 to +0.035 for L1 and −0.109 to +0.028 for L2. The locked pilot's correlation of byte length with ZIP-FIT MMLU similarity was −0.995 to −0.977. Window length standard deviation is 0 on every draw.

## Full-document CR

Bucketing the same similarities by the full document's LZ4 CR leaves the mean gap positive on all 54 ZIP-FIT draws (+0.00533 to +0.01366). Excess weight does not. It is negative on FineWeb-EDU for every alignment reference and negative or under +0.002 on DCLM except one GSM8K-question seed. The Pile passes both A and B for the five non-code alignment references and fails A for L2 code (excess −0.0186 to −0.0161). Settings that pass both A and B: 3 of 9 in L1, 2 of 9 in L2. The call is `still_refuted` for both conditions and both aggregations. Low-CR documents elsewhere in the draw carry enough similarity that the mid band does not exceed its document share.

## Do the alignment references retarget the ranking?

Cross-reference Spearman correlation of ZIP-FIT similarity, 27 values per condition (3 corpora × 3 seeds × 3 pairs):

| Pair | Spearman, min to max |
|---|---|
| L1 MMLU vs L1 ARC | 0.723 to 0.945 |
| L1 MMLU vs L1 GSM8K | 0.535 to 0.841 |
| L1 GSM8K vs L1 ARC | 0.482 to 0.811 |
| L2 STEM/biology vs L2 GSM8K solutions | 0.627 to 0.785 |
| L2 GSM8K solutions vs L2 code | 0.605 to 0.808 |
| L2 STEM/biology vs L2 code | 0.462 to 0.726 |

The locked pilot's three short questions moved together at Spearman above 0.996. Equal-length blocks bring that down. L1 still reaches 0.945 for MMLU versus ARC, which is why the label is `partial_retarget` rather than `retargets`. L2 stays at or below 0.808.

Pile domain means, ZIP-FIT, mean of the three seed-level means. Counts are documents summed across the three seeds (15,000 Pile windows). Rank is among 17 Pile domains.

| Domain | n | L2 STEM/biology | L2 GSM8K solutions | L2 code |
|---|---|---|---|---|
| USPTO Backgrounds | 1,352 | 0.0821 (rank 1) | 0.0626 (rank 1) | 0.0620 (rank 2) |
| PubMed Abstracts | 416 | 0.0807 (rank 3) | 0.0624 (rank 2) | 0.0606 (rank 3) |
| StackExchange | 2,205 | 0.0619 (rank 12) | 0.0540 (rank 7) | 0.0625 (rank 1) |
| Github | 1,664 | 0.0410 (rank 15) | 0.0378 (rank 15) | 0.0502 (rank 7) |
| DM Mathematics | 370 | 0.0112 (rank 17) | 0.0279 (rank 16) | 0.0128 (rank 17) |

StackExchange moves from rank 12 under STEM and biology questions to rank 1 under code. Github moves from rank 15 to rank 7. USPTO Backgrounds stays rank 1 or 2 for every L2 alignment reference, and it is also rank 1 for every L1 alignment reference. The code blocks do not select Github. DM Mathematics stays at the bottom, including under GSM8K solutions (0.0279). Under L1 MMLU questions its mean similarity is −0.0013, and under L1 ARC questions it is −0.0054. NCD can exceed 1, so similarity can be negative. That is a recorded value, not a dropped row.

On FineWeb-EDU seed 42, the five highest L2 code windows are Python and Excel tutorials, including a page on printing an array in reverse (similarity 0.1089, window CR 0.631). The five highest L2 GSM8K-solution windows are math-education pages. The five highest L2 STEM and biology windows mix a rare-disease page, a climate and food page, an expected-value page, an electronics page, and a spreadsheet page. The expected-value page is among the five highest windows for all three L2 alignment references. The five lowest STEM and biology windows include a Greek grammar note, a bilingual dictionary, and a Sanskrit passage. The top of the list is expository web text with a mild subject tilt, not a clean swap of corpora.

The shuffled-block control uses the first 200 FineWeb-EDU seed-42 windows. Mean ZIP-FIT similarity to the real L2 blocks minus mean similarity to an equal-length byte shuffle of those blocks: STEM and biology +0.0823 (0.0792 versus −0.0031), GSM8K solutions +0.0710 (0.0577 versus −0.0133), code +0.0598 (0.0511 versus −0.0088). Paired sign-flip p-value `5.0×10⁻⁴` on 2,000 flips, seed 42, for each of the three. The blocks are not interchangeable with a byte shuffle. They also do not separate Pile domains the way a subject index would.

![Cross-reference Spearman correlation](../phase3_4_length_controlled/results/figures/cross_suite_spearman.png)

## Predictions against the measured calls

| Quantity | Predicted before scoring | Observed |
|---|---|---|
| L1 ZIP-FIT call | `still_refuted` | `literal_pass_not_goldilocks` |
| L2 ZIP-FIT call | `still_refuted` | `literal_pass_not_goldilocks` |
| L1 and L2 Zip-Mix calls | `still_refuted` | `literal_pass_not_goldilocks` |
| Length, both conditions | `length_decoupled` | `length_decoupled` |
| L1 retarget | `partial_retarget` | `partial_retarget` |
| L2 retarget | `retargets` | `retargets` |
| Absolute mean gap under 0.01 on a majority of draws | yes | yes (all 27 L1 draws; 24 of 27 L2 draws; the three Pile code draws are +0.0107 to +0.0117) |

The missed Q2 prediction came from expecting the matched block length to erase the B4–B5 versus B6–B7 gap. Matching the lengths erased the locked pilot's advantage for B6–B7. It left a smaller advantage for B4–B5, and for code and solutions that advantage is the compressibility slope.

## Controls, command, and time

Positive control, before any corpus document was scored: a repeated L1 block has Zip-Mix maximum similarity 0.972, above its mean (0.216), above an equal-length random byte string (−0.103), and above a byte shuffle of the same block (0.0045). An L2 code block compressed against itself scores 0.968. The scorer stops if this control fails. Eleven unit tests passed before the run, and the locked 14 tests in `tests/test_prior_core.py` still passed. One recomputed check: FineWeb-EDU seed 42, L2 code, B4+B5 mean minus B6+B7 mean is +0.00871 from the score CSV and from `tests.csv`.

```bash
python3 -m pytest -q experiments/02_alignment_prior_analysis/phase3_4_length_controlled/test_length_controlled.py
python3 experiments/02_alignment_prior_analysis/phase3_4_length_controlled/run_length_controlled.py --workers 4
```

Wall clock 782 seconds on 4 CPU workers, including reference construction, 9 draws, and the permutation and bootstrap summaries. Scoring each draw took 18.4 to 19.2 seconds. The rest of each draw's 23 to 46 seconds was the stream and the LZ4 CR of the full document. Python 3.12.3, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, datasets 5.2.0, lz4 4.4.5, pyarrow 26.0.1, zstandard 0.25.0, matplotlib 3.11.2. Dataset revisions: MMLU `c30699e8356da336a370243923dbaf21066bb9fe`, GSM8K `740312add88f781978c0658806c59bc2815b9866`, ARC `210d026faf9955653af8916fad021475a3f00453`, HumanEval `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`, MBPP `4bb6404fdc6cacfda99d4ac4205087b89d32030c`.

Source strings before the cut: L1 MMLU 1,531 items (707,653 bytes), L1 GSM8K 7,473 questions (1,760,857 bytes), L1 ARC 299 items (80,063 bytes), L2 STEM and biology 346 items (93,869 bytes), L2 GSM8K solutions 7,473 items (3,918,363 bytes), L2 code 538 items (199,586 bytes). Each alignment reference then contributes its first 32 blocks of 2,048 bytes. Block hashes and 80-character prefixes are in `reference_blocks_manifest.json`.

Per-seed rows, including bootstrap intervals, are in [`../phase3_4_length_controlled/results/tests.csv`](../phase3_4_length_controlled/results/tests.csv). The machine-readable call is [`../phase3_4_length_controlled/results/decision.json`](../phase3_4_length_controlled/results/decision.json). `--analyze-only` rebuilds the tables from the score CSVs.

## What this does not say

No model was trained. No held-out loss or benchmark accuracy was measured. The result does not edit a paper claim. `expt_v2` remains the 1,024-byte run against unmatched short questions. B7 and, on the web corpora, B1 are too thin to interpret. USPTO Backgrounds leads the Pile under science questions, math solutions, and code. A literal win of B4–B5 over B6–B7, of about +0.001 to +0.012 similarity units, is the measured comparison. It is not a mid-band peak above the low band, and it is not evidence that gzip NCD has selected a training mixture.

**TLDR-end:** [zip-mix: exp02 length-controlled] Matched 2,048-byte windows remove the length confound (Spearman −0.109 to +0.035). B4–B5 beats B6–B7 on 53/54 ZIP-FIT draws, the call is literal_pass_not_goldilocks rather than a mid-band peak, and the full-document CR call stays still_refuted.
