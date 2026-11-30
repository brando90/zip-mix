# Experiment 02 length-controlled follow-up (condition L1 and condition L2)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/02_alignment_prior_analysis/phase3_4_length_controlled/PROTOCOL.md>

**As of:** 11-29-2026 (America/Los_Angeles). Fixed before any corpus document is scored. Do not edit the decision rule below after looking at the scores. The locked Phase 3–4 procedure in [`../PROTOCOL.md`](../PROTOCOL.md) and the report [`../results/phase3_4_pilot_report.md`](../results/phase3_4_pilot_report.md) stay as they are. `expt_v2` is a different follow-up: a 1,024-byte document window scored against the original short questions, on a cached disjoint partition.

## Question

The locked Phase 3–4 pilot refuted Q2. On all 27 draws, ZIP-FIT mean similarity in high compression-ratio buckets B6–B7 exceeded mid buckets B4–B5 (gap, B4+B5 minus B6+B7, −0.0459 to −0.0306). Document byte length correlated −0.995 to −0.977 with that similarity, and the three short-question alignment references reordered documents with Spearman correlation above 0.996.

This follow-up asks whether that refutation was the byte-length confound. Two conditions, on the same document windows:

- **Condition L1.** Fixed 2,048-byte document windows, scored against equal-length blocks cut from concatenations of the same three short-question sources (MMLU validation questions, GSM8K train questions, ARC-Challenge validation questions). Answers stay excluded.
- **Condition L2.** The same windows, scored against equal-length blocks from three long, domain-distinct sources: MMLU STEM and biology questions concatenated, GSM8K questions plus worked solutions, and HumanEval plus MBPP code.

The three checks, fixed before scoring:

1. Full-document byte length decouples from similarity: absolute Spearman correlation under 0.20. Window length has variance 0, so that correlation is not defined.
2. Condition L2 alignment references retarget the ranking: cross-reference Spearman correlation of ZIP-FIT similarity has maximum below 0.90. Condition L1 is predicted to stay partly tied, because the three sources are still exam questions.
3. Q2, literal form: does B4–B5 beat B6–B7 on ZIP-FIT mean similarity and on excess weight? A yes that is only the lower tail of a decreasing similarity-versus-CR curve is not a mid-band rescue.

This run does not train a model. It does not measure held-out loss or benchmark accuracy. The blocks are alignment references (the strings inside the distance), not a model test split.

## Names

- Compression ratio (CR): compressed bytes divided by raw UTF-8 bytes. Higher CR is less compressible.
- Window: the first 2,048 bytes of a document. No padding. A shorter document is not scored.
- LZ4 CR of the window: `len(lz4.frame.compress(window)) / 2048`. This is the primary bucket axis.
- LZ4 CR of the full document: recorded, secondary axis only. It is not the call.
- Normalized compression distance (NCD): gzip level 9, `mtime=0`, `NCD(x, y) = (C(xy) − min(C(x), C(y))) / max(C(x), C(y))`, with `xy` the document window followed by the reference block.
- Similarity: `1 − NCD`. Higher means the window and the block compress more together.
- Zip-Mix: maximum similarity over the 32 reference blocks. Not ZIP-FIT.
- ZIP-FIT: mean similarity over the same 32 blocks. arXiv:2410.18194. The headline aggregation. Not averaged with Zip-Mix.
- Sum-score alpha: `(sum of similarity in the bucket + 0.001) / (sum of similarity over documents + 7 × 0.001)`.
- Document share: documents in the bucket divided by documents in the draw.
- Excess weight: alpha minus document share.
- Mid band: B4+B5. High band: B6+B7. Low band: B1+B2+B3.
- Mean gap: unweighted mean similarity in B4+B5 minus unweighted mean similarity in B6+B7. Positive means the mid band is higher.

## P7 buckets

Left-closed, right-open, on the CR axis being summarized. The last bucket has no upper bound.

| Bucket | Interval |
|---|---|
| B1 | [0, 0.50) |
| B2 | [0.50, 0.60) |
| B3 | [0.60, 0.67) |
| B4 | [0.67, 0.73) |
| B5 | [0.73, 0.80) |
| B6 | [0.80, 0.90) |
| B7 | [0.90, infinity) |

## Locked draw

| Piece | Setting |
|---|---|
| Corpora | FineWeb-EDU `HuggingFaceFW/fineweb-edu` config `sample-10BT`; DCLM `mlfoundations/dclm-baseline-1.0`; Pile `monology/pile-uncopyrighted` |
| Documents | 5,000 kept per corpus per seed, after dropping raw UTF-8 length under 2,048 bytes |
| Corpus seeds | 42, 123, 456. Hugging Face streaming `shuffle(seed, buffer_size=10000)`, then the first 5,000 documents that pass the length filter |
| Why this is not the locked pilot sample | The locked pilot kept documents of at least 512 bytes and scored the full document. This draw keeps documents of at least 2,048 bytes and scores the prefix. Same corpora, same seeds, same shuffle buffer. Different eligibility. |
| If a stream fails | Write `scores_<corpus>_seed<seed>_FAILED.json` and leave that draw missing. Do not drop it from the denominator |
| Reference blocks | 32 non-overlapping blocks of exactly 2,048 bytes per alignment reference. One shared construction, reference seed 42, used for every corpus seed. A source that cannot fill 32 blocks aborts before corpus scoring |
| Block cut | UTF-8 strings joined by a single newline, then the prefix is cut into adjacent 2,048-byte blocks. A trailing remainder is dropped. Blocks are not repeated |
| L1 MMLU | `cais/mmlu` config `all`, split `validation`, all items, stratified by subject. Question and choices. Answer index excluded |
| L1 GSM8K | `openai/gsm8k` config `main`, split `train`, all items, random order. Question only |
| L1 ARC-Challenge | `allenai/ai2_arc` config `ARC-Challenge`, split `validation`, all items, random order. Question and choices. Answer key excluded |
| L2 MMLU STEM and biology | The validation subjects named `MMLU_STEM_BIO_SUBJECTS` in `length_controlled.py` (biology plus STEM; not clinical or professional medicine). Question and choices. Answer index excluded |
| L2 GSM8K solutions | Same GSM8K train order. Question plus the worked solution, including the final answer line |
| L2 code | `openai/openai_humaneval` split `test`, prompt plus `canonical_solution`, unit tests excluded; then `google-research-datasets/mbpp` split `train`, instruction plus `code`, unit tests excluded. The combined list is shuffled with reference seed 42 |
| Prefix check | The first 8 and first 16 blocks, in that cut order, are a secondary check. The decision uses 32 |
| Gzip | level 9, `mtime=0` |
| Workers | 4 |
| Permutation | 10,000 shuffles, seed 42, one-sided, buckets fixed. The null share is the document share, not 1/7 |
| Bootstrap | 1,000 document resamples inside the seed, seed 43, percentile 2.5 and 97.5 |
| Low-band comparison | Same permutation test for mean(B4+B5) minus mean(B1+B2+B3). Eligible only when both bands have at least 30 documents |

Full denominator: 3 corpora × 3 seeds × 6 alignment references × 2 aggregations = 108 score settings on the primary axis, plus the same 108 on the full-document CR axis. A missing seed stays missing.

## Decision rule

For one corpus, one alignment reference, and one aggregation, on one CR axis, a seed passes:

- **A** if mid-band excess weight is positive and the one-sided permutation p-value is below 0.05.
- **B** if the mean gap (B4+B5 minus B6+B7) is positive and the one-sided permutation p-value is below 0.05.
- **C** if that gap stays positive in at least 3 full-document byte-length quartiles that each contain at least 30 documents in B4+B5 and 30 in B6+B7. C uses the full document length, which still varies. It is a residual-length check. It is not part of the call below. Window length has no quartiles.

A corpus and alignment reference pass A or B only if at least 2 of the 3 seeds pass that part. A missing seed means the setting does not pass.

ZIP-FIT on `cr_lz4_win` is the call. Zip-Mix is reported beside it. The full-document CR axis is reported and is not the call.

Let a setting pass AB when its seed majorities pass A and pass B. There are 9 corpus-by-reference settings in one condition.

- **rescued_goldilocks**: every corpus passes AB on at least 2 of its 3 alignment references, and at least 2 of those AB settings per corpus also have a seed-majority low-band pass (mean mid minus mean low positive, permutation p < 0.05, both bands at least 30 documents).
- **literal_pass_but_monotone**: every corpus passes AB on at least 2 alignment references, and at least 2 of those per corpus are monotone: Spearman(similarity, window LZ4 CR) < −0.30 and mean mid is below mean low.
- **literal_pass_not_goldilocks**: every corpus passes AB on at least 2 alignment references, and neither of the two labels above applies.
- **still_refuted**: at most 4 of the 9 settings pass AB.
- **partial**: any other complete pattern.
- **incomplete**: a corpus-by-reference setting is missing a seed.

Separate labels, not folded into the Q2 call:

- **length_decoupled**: window length standard deviation is 0, and every corpus-by-reference group has at least 2 seeds with absolute Spearman(full-document byte length, ZIP-FIT similarity) < 0.20.
- **length_still_confounded**: some corpus has at least 2 alignment references with at least 2 seeds above 0.50 in absolute value.
- **length_partial**: otherwise, with the window still fixed.
- **retargets**: the maximum cross-reference Spearman correlation of ZIP-FIT similarity, over corpora, seeds, and the three pairs, is below 0.90.
- **still_tied**: the minimum of those correlations is above 0.99.
- **partial_retarget**: otherwise.

## Predictions, recorded before corpus scoring

| Check | Condition L1 | Condition L2 |
|---|---|---|
| ZIP-FIT Q2 call on the window CR axis | `still_refuted` | `still_refuted` |
| Zip-Mix Q2 call on the window CR axis | `still_refuted` | `still_refuted` |
| Length label | `length_decoupled` | `length_decoupled` |
| Retarget label on ZIP-FIT | `partial_retarget` | `retargets` |
| Spearman(similarity, window LZ4 CR) | about −0.35 to 0.15 | absolute value under 0.35 |
| Absolute mid-minus-high gap | under 0.01 similarity units on a majority of draws | under 0.01 similarity units on a majority of draws |
| Positive control | copy similarity above 0.5, above the mean, above equal-length noise, and above a byte shuffle | same, including the code block |
| Shuffled-reference control on 200 FineWeb-EDU windows | not the gate | each L2 alignment reference has higher mean ZIP-FIT similarity than an equal-length byte shuffle of its blocks (paired sign-flip p < 0.05) |

Why these predictions. The locked pilot's B6–B7 advantage tracked short documents against short questions. The `expt_v2` B4–B5 advantage, with the document length fixed and the questions still short, tracked `similarity ≈ savings / C(window)`, which favors compressible windows and declines through the CR buckets. Matching the reference block length to the window removes that denominator. What remains is shared compressibility structure. Exam-question blocks (L1) should still rank documents similarly to each other. Science questions, math solutions, and code (L2) should not. Neither should rebuild a peak inside B4–B5 that also beats the low band.

A flat similarity vector is the degenerate case: excess weight near 0 and A and B fail. An empty document is rejected. A window shorter than 2,048 bytes is rejected rather than padded.

## Measurement contract

| Check | Code | Oracle / intended | Degenerate | Prediction |
|---|---|---|---|---|
| Exact window | `fixed_window` | 2,048 bytes, equal to the prefix | shorter input raises | variance 0 on every draw |
| Exact blocks | `build_blocks` | 32 non-overlapping 2,048-byte blocks, a prefix of the concatenation | short source raises before scoring | all six sources fill 32 blocks |
| NCD trace | `score_one` versus `similarity_from_lengths` | one pair matches byte for byte | — | tests pass before the corpus run |
| Self-match | `run_controls` | similarity of a block with itself above 0.5, above noise, above a byte shuffle | empty input rejected | run aborts if this fails |
| Planted mid-band means | `summarize_draw` | A, B, and the low-band pass | a constant similarity fails A and B | — |
| Q2 on real windows | `q2_call` | the hypothesis in the original proposal would say `rescued_goldilocks` | flat scores say `still_refuted` | `still_refuted` for L1 and for L2 |

## Commands

From the repository root:

```bash
python3 -m pytest -q experiments/02_alignment_prior_analysis/phase3_4_length_controlled/test_length_controlled.py
python3 experiments/02_alignment_prior_analysis/phase3_4_length_controlled/run_length_controlled.py --workers 4
```

`--references-only` builds blocks and runs the positive control, and does not score corpus documents. `--analyze-only` recomputes the tables from the score CSVs.

Raw document text stays in `../data_cache/` (gitignored). The committed record is the score CSV, the block manifest (hashes and 80-character prefixes, not a second copy of the corpora), the control JSON, the tables, the figures, and `../results/phase3_4_length_controlled_report.md`.

## Out of scope

No edit to the locked Phase 3–4 decision rule or its report. No proxy training. No edit to paper claims. No 50,000-document run. The 1,024-byte short-question run remains `expt_v2`.
