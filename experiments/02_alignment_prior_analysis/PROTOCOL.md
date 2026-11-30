# Experiment 02 Phase 3 and Phase 4 pilot procedure

As of 11-29-2026 (America/Los_Angeles). Locked before the corpus scoring run. Do not edit the decision rule after looking at the scores. A changed rule is a new, named condition.

## Question

Q2 hypothesis, not a result: after accounting for bucket document counts and for document byte length, ZIP-FIT similarity concentrates in the mid compression-ratio band B4–B5 rather than in the high band B6–B7.

This pilot does not train a model. It does not measure held-out loss or benchmark accuracy. The text sets below are alignment references (the strings in the normalized compression distance), not a model test split.

## Names

- Compression ratio (CR): compressed bytes divided by raw UTF-8 bytes. Higher CR is less compressible.
- LZ4 CR: `len(lz4.frame.compress(raw)) / len(raw)` at the library default. This is the bucket axis, same as Phase 1.
- Normalized compression distance (NCD): gzip level 9, `NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))`.
- Similarity: `1 - NCD`. Higher means the document and the reference compress more together.
- Zip-Mix: maximum similarity over the reference strings. Historical draft. Not ZIP-FIT.
- ZIP-FIT: mean similarity over the reference strings. Published algorithm, arXiv:2410.18194. Not the maximum.
- Sum-score alpha: `(sum of similarity in the bucket + 0.001) / (sum of similarity over documents + 7 * 0.001)`.
- Document share: documents in the bucket divided by documents in the draw.
- Excess weight: alpha minus document share. This is the concentration measure. A large alpha in B4–B5 is not, by itself, concentration, because those buckets already hold about half the documents.
- Mean similarity in a band: unweighted mean of document similarities. Positive mid-minus-high means B4+B5 is higher than B6+B7.

The experiment README's Phase 3 snippet labels the maximum as ZIP-FIT. That label is wrong. This file and `scripts/prior_core.py` are the names used for the pilot.

## P7 buckets

Left-closed, right-open. The last bucket has no upper bound.

| Bucket | Interval |
|---|---|
| B1 | [0, 0.50) |
| B2 | [0.50, 0.60) |
| B3 | [0.60, 0.67) |
| B4 | [0.67, 0.73) |
| B5 | [0.73, 0.80) |
| B6 | [0.80, 0.90) |
| B7 | [0.90, infinity) |

Mid band: B4+B5. High band: B6+B7.

## Locked draw

| Piece | Setting |
|---|---|
| Corpora | FineWeb-EDU `HuggingFaceFW/fineweb-edu` config `sample-10BT`; DCLM `mlfoundations/dclm-baseline-1.0`; Pile `monology/pile-uncopyrighted` |
| Documents | 5,000 kept per corpus per seed, after dropping raw length under 512 bytes |
| Corpus seeds | 42, 123, 456. Hugging Face streaming `shuffle(seed, buffer_size=10000)`, then the first 5,000 documents that pass the length filter |
| If a stream fails | Write `ncd_pilot_<corpus>_seed<seed>_FAILED.json` and leave the row missing. Do not drop it from the denominator |
| References | 200 strings, one shared draw, reference seed 42, used for every corpus seed |
| MMLU | `cais/mmlu` config `all`, split `validation`, stratified by subject. Question and choices. Answer index excluded |
| GSM8K | `openai/gsm8k` config `main`, split `train`, random order. Question only. Worked solution excluded |
| ARC-Challenge | `allenai/ai2_arc` config `ARC-Challenge`, split `validation`, random order. Question and choices. Answer key excluded |
| Prefixes | The first 50 and first 100 strings of that same order are a secondary check. The decision uses 200 |
| Gzip | level 9, `mtime=0` |
| Workers | 4 |
| Permutation | 10,000 shuffles, seed 42, one-sided, buckets fixed |
| Bootstrap | 1,000 document resamples inside the seed, seed 43, percentile 2.5 and 97.5 |

Full denominator: 3 corpora × 3 seeds × 3 references × 2 aggregations = 54 score settings. All 54 are reported when the files exist. A missing seed stays missing.

## Decision rule

For one corpus, one reference, and one aggregation, a seed passes:

- **A** if mid-band excess weight is positive and the one-sided permutation p-value is below 0.05. The null share is the document share, not 1/7.
- **B** if mid-band mean similarity minus high-band mean similarity is positive and the one-sided permutation p-value is below 0.05.
- **C** if that mid-minus-high gap stays positive in at least 3 byte-length quartiles that each contain at least 30 documents in B4+B5 and 30 documents in B6+B7. If fewer than 3 quartiles meet the count, C is `not_estimable` and does not pass.

The corpus and reference pass A, B, or C only if at least 2 of the 3 seeds pass that part. A missing seed means the setting does not pass.

ZIP-FIT (mean) is the call for Q2. Zip-Mix (maximum) is reported beside it and is not averaged with it.

- **supported**: on ZIP-FIT, every corpus passes A, B, and C on at least 2 of the 3 references.
- **not_supported**: on ZIP-FIT, at most 4 of the 9 corpus-by-reference settings pass A and B.
- **length_confounded**: on ZIP-FIT, every corpus passes A and B on at least 2 references, and the supported bar still fails because of C.
- **mixed**: any other complete pattern.
- **incomplete**: fewer than 9 corpus-by-reference settings have all 3 seeds.

The partial correlation of similarity with LZ4 CR controlling for byte length is reported for every setting. It is not the pass/fail test. A peak in the middle of the CR range need not be a straight line in CR.

## Measurement contract

Predictions recorded before the corpus run. `scripts/tests` cover the rows that do not need the corpus. The scorer refuses to write corpus scores if the positive control fails.

| Check | Code | Oracle / intended | Degenerate | Baseline expectation |
|---|---|---|---|---|
| Self-match | `prior_core.control_gap` | A document that repeats one reference string has Zip-Mix max similarity above 0.5, max above ZIP-FIT mean, and max above an equal-length random byte string | An empty document is rejected | If this fails, the run stops |
| Flat similarity | `alignment_prior` | Excess weight near 0 (absolute value under 0.001) even when B4+B5 holds 57 percent of documents | Sum-score alpha still tracks the document share. That alpha is not evidence | This is the skeptical baseline for real text if NCD does not track CR |
| Planted mid-band scores | `summarize_scores` | A and B pass | A flat vector does not pass the permutation test | — |
| Length-only association | `partial_pearson` | Partial correlation near 0 when similarity and CR are both linear in length | Raw Spearman stays strongly negative | If the real partial correlation is near 0 while the quartile gap also dies, length is enough to explain a CR trend |
| Q2 on real text | `04_analysis.py` headline | The hypothesis predicts `supported` | Flat scores predict `not_supported` | Skeptical baseline before seeing the scores: `not_supported` or `mixed`, because short reference strings and document length can dominate gzip NCD. This line is a prediction, not a result |

## Commands

From the repository root, after the unit tests pass:

```bash
python3 -m pytest -q experiments/02_alignment_prior_analysis/tests/test_prior_core.py
python3 experiments/02_alignment_prior_analysis/scripts/02_compute_ncd.py \
  --corpora fineweb_edu,dclm,pile --seeds 42,123,456 --n 5000 --val-n 200 --reference-seed 42 --workers 4
python3 experiments/02_alignment_prior_analysis/scripts/03_compute_priors.py
python3 experiments/02_alignment_prior_analysis/scripts/04_analysis.py
```

Raw document text stays in `data_cache/` (gitignored). Score tables, the reference-string manifest, figures, and `results/phase3_4_pilot_report.md` are the committed record.

## Out of scope

No proxy training. No edit to paper claims. No 50,000-document or 500,000-document run. MiniF2F, MATH, HumanEval, and MBPP are not in this draw.
