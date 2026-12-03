# PREREG: Experiment 02 condition L3, compressed-length control

**As of:** 12-02-2026 (America/Los_Angeles). Fixed before any corpus document is scored. Do not edit the decision rule or the predicted calls below after looking at the scores. The locked Phase 3–4 report and the length-controlled report stay as they are.

## Question

The length-controlled follow-up matched every scored string at 2,048 bytes. On the window LZ4 compression ratio, ZIP-FIT mean similarity in B4–B5 beat B6–B7 by about +0.001 to +0.012 similarity units. The call was `literal_pass_not_goldilocks`. The report attributes that edge, for code blocks and GSM8K solution blocks, to a compressibility slope: those blocks gzip to 892–919 bytes, the windows gzip to about 1,012 bytes, and similarity falls as the compression ratio rises (Spearman about −0.62 to −0.74).

Normalized compression distance puts the longer compressed string in the denominator. With a fixed savings

`shared compressed length = C(x) + C(y) − C(xy)`,

similarity `1 − NCD = shared compressed length / max(C(x), C(y))`. When the block compresses to fewer bytes than the window, this is the savings divided by the window's gzip length. A higher compression-ratio window has a larger gzip length, so the similarity falls even when the savings do not.

The published length-controlled score files, read before this scoring run, put the mean window gzip length at 588.6 bytes in B1, 957.1 in B4, 1,034.7 in B5, and 1,106.5 in B6 (45,000 windows). A single target near the overall mean of 1,012 bytes sits between B4 and B6. Matching every block to that one target would not give the high band the same compressed length as the mid band.

This follow-up asks whether the B4–B5 advantage, and any mid-band peak above the low band, survives two controls:

- **Condition L3.** Same 2,048-byte windows. Same six source families. Each of the 32 reference blocks is a non-overlapping prefix of that source, cut so its gzip length is as close as possible to **that window's** gzip length. Similarity remains `1 − NCD`.
- **Condition L4.** Same windows and the original 2,048-byte blocks (hashes checked against the length-controlled manifest). Similarity is **sum-normalized similarity**, `(C(x) + C(y) − C(xy)) / (C(x) + C(y))`. Both compressed lengths are in the denominator.
- **Condition L4b.** Same windows and the same original blocks. Similarity is **min-normalized similarity**, `(C(x) + C(y) − C(xy)) / min(C(x), C(y))`. This is the second condition because sum-normalized similarity still contains `C(x)` in the denominator, so a pure savings / `C(window)` slope can remain. Min-normalized similarity removes that denominator when the block is the shorter compressed string.

Zip-Mix is the maximum over the 32 blocks. ZIP-FIT (arXiv:2410.18194) is the mean. The headline aggregation is ZIP-FIT. The headline axis is the LZ4 compression ratio of the window. This run does not train a model and does not measure held-out loss or benchmark accuracy.

## Definitions

- Compression ratio (CR): compressed bytes divided by raw UTF-8 bytes. Higher CR is less compressible.
- Window: the first 2,048 bytes of a document. No padding.
- Gzip length `C(·)`: gzip level 9, `mtime=0`.
- `C(xy)`: gzip length of the window followed by the reference block.
- Shared compressed length: `C(x) + C(y) − C(xy)`.
- Similarity for L3: `1 − NCD`, with `NCD = (C(xy) − min(C(x), C(y))) / max(C(x), C(y))`.
- Sum-normalized similarity (L4): shared compressed length divided by `C(x) + C(y)`. When `C(x) = C(y)`, this equals half of `1 − NCD`.
- Min-normalized similarity (L4b): shared compressed length divided by `min(C(x), C(y))`. When `C(x) = C(y)`, this equals `1 − NCD`.
- P7 buckets, mid band B4+B5, high band B6+B7, low band B1+B2+B3: unchanged from the length-controlled procedure.
- Mean gap: unweighted mean similarity in B4+B5 minus unweighted mean similarity in B6+B7. Positive means B4–B5 is higher.
- Excess weight: mid-band sum-score alpha minus the mid-band document share. Alpha adds 0.001 to every bucket sum, including empty buckets. The null share is the document share, not 1/7.
- Permutation: 10,000 shuffles, seed 42, one-sided, buckets fixed. `p = (count of null statistics at least as large as the observed statistic + 1) / 10001`.
- Bootstrap: 1,000 document resamples inside the seed, seed 43, percentiles 2.5 and 97.5. The resampling unit is the document inside one corpus draw.

## How L3 chooses a block

Each source is joined with one newline, the same concatenation as the length-controlled blocks. That concatenation is cut into 32 non-overlapping spans. Span length is `min(8192, len(blob) // 32)`. A trailing remainder is unused.

For each span, gzip length is stored for raw prefixes from 32 bytes to the full span, in steps of 4 bytes, plus the full span. For a window with gzip length `C(x)`, each span contributes the prefix whose gzip length is closest to `C(x)`. A tie keeps the shorter prefix. The 32 prefixes do not overlap because the spans do not overlap.

A block-window pair is within 8 bytes when the absolute gzip miss is at most 8, and within 16 bytes when the miss is at most 16. Documents with a larger miss stay in the denominator. The match label is not the Q2 call:

- `match_ok`: across every block-window pair in the run, the median absolute miss is at most 8 bytes and at least 90 percent of pairs are within 16 bytes. The median uses the same two central ranks as `numpy.median`.
- `match_failed`: otherwise.

## Draw

Same corpora, same seeds `{42, 123, 456}`, same 5,000 documents per draw, same streaming shuffle buffer 10,000, same minimum of 2,048 bytes. The window sha256 sequence, the stream counts, the window gzip length, and the window LZ4 compression ratio must match the length-controlled score files. The 32 fixed blocks must match that run's manifest hashes and gzip lengths. A mismatch aborts the draw. The 1 − NCD scores of those fixed blocks must match the published ZIP-FIT means and Zip-Mix maxima within `1e-6` similarity units. A larger difference aborts the draw. Zero draws may be dropped.

Full denominator on the headline axis: 3 similarity conditions × 2 source families × 2 aggregations × 9 corpus-seed draws, with 3 alignment references in each family. A missing seed makes the call `incomplete`.

## Decision rule

The length-controlled rule is applied separately to each similarity condition and each source family (L1 sources, L2 sources). A seed passes A when excess weight is positive and the permutation p-value is below 0.05. A seed passes B when the mean gap is positive and the permutation p-value is below 0.05. A corpus and alignment reference pass a part when at least 2 of 3 seeds pass. There are 9 corpus-by-reference settings in one family.

- `rescued_goldilocks`: every corpus passes A and B on at least 2 of its 3 alignment references, and at least 2 of those per corpus also beat the low band (mean mid minus mean low positive, permutation p < 0.05, both bands at least 30 documents).
- `literal_pass_but_monotone`: every corpus passes A and B on at least 2 alignment references, and at least 2 of those per corpus have Spearman correlation of similarity with window LZ4 CR below −0.30 and mean mid below mean low.
- `literal_pass_not_goldilocks`: every corpus passes A and B on at least 2 alignment references, and neither label above applies.
- `still_refuted`: at most 4 of the 9 settings pass A and B.
- `partial`: any other complete pattern.
- `incomplete`: a setting is missing a seed.

`length_decoupled` uses the length-controlled bar: window length standard deviation is 0, and every corpus-by-reference group has at least 2 seeds with absolute Spearman correlation of full-document byte length and ZIP-FIT similarity below 0.20. `retargets` means the maximum cross-reference Spearman correlation of ZIP-FIT similarity inside that source family is below 0.90. `partial_retarget` means that maximum is at least 0.90 and the minimum is at most 0.99.

The headline is the ZIP-FIT call on the window LZ4 CR. The full-document LZ4 CR is reported and is not the headline. Part C, the full-document byte-length quartile check, is recorded and is not the call.

## Predicted calls, recorded before corpus scoring

| Condition | Source family | Aggregation | Axis | Predicted call |
|---|---|---|---|---|
| L3 | L1 | ZIP-FIT | window CR | `still_refuted` |
| L3 | L1 | Zip-Mix | window CR | `still_refuted` |
| L3 | L2 | ZIP-FIT | window CR | `still_refuted` |
| L3 | L2 | Zip-Mix | window CR | `still_refuted` |
| L4 | L1 | ZIP-FIT | window CR | `literal_pass_not_goldilocks` |
| L4 | L1 | Zip-Mix | window CR | `literal_pass_not_goldilocks` |
| L4 | L2 | ZIP-FIT | window CR | `literal_pass_not_goldilocks` |
| L4 | L2 | Zip-Mix | window CR | `literal_pass_not_goldilocks` |
| L4b | L1 | ZIP-FIT | window CR | `literal_pass_not_goldilocks` |
| L4b | L1 | Zip-Mix | window CR | `literal_pass_not_goldilocks` |
| L4b | L2 | ZIP-FIT | window CR | `still_refuted` |
| L4b | L2 | Zip-Mix | window CR | `still_refuted` |

Full-document CR, ZIP-FIT, every condition and both source families: `still_refuted`.

| Label | Predicted |
|---|---|
| Length, L3, L4, and L4b | `length_decoupled` |
| L3, L4, and L4b retarget, L1 sources | `partial_retarget` |
| L3, L4, and L4b retarget, L2 sources | `retargets` |
| L3 match | `match_ok` |
| L3 ZIP-FIT Spearman(similarity, window CR), all 54 draws | inside −0.25 to +0.15 |
| L3 absolute mean gap under 0.005 similarity units | a majority of the 54 ZIP-FIT draws |
| L4 ZIP-FIT Spearman, L2 code, all 9 draws | at most −0.40 |
| L4b ZIP-FIT Spearman, L2 code and L2 GSM8K solutions | inside −0.25 to +0.25 |
| Any headline call equal to `rescued_goldilocks` | no |

Why these predictions. Matching `C(block)` to `C(window)` makes `max(C(x), C(y))` equal the window's gzip length on both bands, up to the miss tolerance. If the savings scale with the block, the savings / `C(window)` slope flattens and A and B fail: `still_refuted`, not a mid-band peak. Sum-normalized similarity still divides by a denominator that grows with `C(window)`, so the literal B4–B5 edge should remain and the code slope should stay steep. Min-normalized similarity divides by the block when the block is shorter. Code and GSM8K solution blocks sit below the B4 and B6 window gzip lengths, so their L4b slope should flatten and L2 should be `still_refuted`. L1 blocks sit near 1,000 bytes, between B4 (about 957) and B6 (about 1,107), so the min switches inside the comparison and a positive L1 gap can remain.

A flat similarity vector fails A and B. An empty document is rejected. A window shorter than 2,048 bytes is rejected.

## Measurement checks

| Check | Oracle | Degenerate | Prediction |
|---|---|---|---|
| Window hash | matches the length-controlled sha256 sequence | a different stream aborts | match |
| Fixed-block hash | matches the length-controlled manifest | a different cut aborts | match |
| 1 − NCD replication | published ZIP-FIT and Zip-Mix within 1e-6 | a scorer bug aborts | match |
| Self-match | 1 − NCD above 0.5, above a byte shuffle, above random bytes; sum-normalized and min-normalized copies beat the shuffle | empty input rejected | control passes before corpus scoring |
| L3 curve | gzip length of the chosen prefix equals the stored curve | a curve bug aborts the control | control passes |
| Planted flat scores | A and B fail | a constant similarity | tests pass before corpus scoring |
| Planted mid-band peak | A, B, and the low-band pass | — | tests pass before corpus scoring |

## Commands

From the repository root:

```bash
python3 -m pytest -q experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/test_compressed_length.py
python3 experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/run_compressed_length.py --workers 4
```

`--references-only` stops after the block check and the positive control. `--analyze-only` rebuilds the tables from the score CSVs.

## Out of scope

No edit to the locked reports. No proxy training. No edit to paper claims. No 50,000-document run.
