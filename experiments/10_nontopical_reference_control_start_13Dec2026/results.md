# Experiment 10 results — non-topical reference control (Experiment 02 suggestion p9)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/10_nontopical_reference_control_start_13Dec2026/results.md>

**Status:** COMPLETE (12-13-2026, America/Los_Angeles). PREREG and frozen references were committed first (9d0569b). The 9 draws (45,000 windows) were re-streamed, and every window sha256 sequence matched the published draw. Scoring took 14 to 23 s per draw on 7 CPU workers on the bot's own box. No model was trained.

## Bottom line

- **Pre-registered primary call (nt_web): mixed.** The prediction was generic_compressibility, so the prediction missed. Same-corpus web windows with no target topic reproduce about half of the B4–B5 > B6–B7 slope: the median ratio of non-topical gap to topical gap is 0.52 over 54 draws. The topical-minus-non-topical excess still favors B4–B5 on DCLM (6/6 references) and the Pile (5/6), and only on 3/6 references on FineWeb-EDU.
- **By corpus:** on FineWeb-EDU the generic reference explains almost all of the slope (median ratio 0.96; excess gap −0.00101 to +0.00222). On DCLM and the Pile about 40% is generic (ratios 0.42 and 0.41), and a topical residual of about +0.003 to +0.005 similarity units remains.
- **Fiction reverses the slope.** Gutenberg fiction is slightly *more* similar to B6–B7 windows (gap −0.0008 to −0.0015 on the web corpora, −0.006 to −0.008 on the Pile). So the slope is not a universal property of compressibility against any English reference. It is shared by references that resemble web and expository text. Against fiction, the excess passes in every corpus (call topical_residual).
- **Implication for Q2:** none that rescues Goldilocks. Experiment 02 already showed a monotone decline with CR, not a mid-band peak. This control says that between roughly half (DCLM, Pile) and nearly all (FineWeb-EDU) of the remaining B4–B5 edge is generic similarity to web-like text. The topical part is at most about 0.005 units of 1 − NCD.

## Per-corpus summary (ZIP-FIT mean, window LZ4 CR, mean B4+B5 minus mean B6+B7, units of 1 − NCD, range over 3 seeds x 6 topical references)

| Corpus | Topical gap | nt_web gap | nt_fiction gap | Excess (topical − nt_web) gap | Median ratio nt_web / topical | Excess-web passes (refs, of 6) |
|---|---|---|---|---|---:|---:|
| FineWeb-EDU | +0.00549 to +0.00871 | +0.00649 to +0.00678 | −0.00151 to −0.00108 | −0.00101 to +0.00222 | 0.96 | 3 |
| DCLM | +0.00602 to +0.00889 | +0.00291 to +0.00345 | −0.00166 to −0.00110 | +0.00311 to +0.00569 | 0.42 | 6 |
| Pile | +0.00102 to +0.01172 | +0.00140 to +0.00288 | −0.00820 to −0.00616 | −0.00038 to +0.00934 | 0.41 | 5 |

The nt_web gap is positive with permutation p < 0.05 on all 9 draws. For Zip-Mix max aggregation, the pooled median nt_web / topical ratio is 1.07. Pooled over all corpora, generic web text matches the max-similarity slope. The DCLM ratios are lower (about 0.45 to 0.66, per the Gemini results review), so a DCLM residual remains under max aggregation too. Per-draw rows with permutation p-values and Spearman correlations are in results/tests.csv. The frozen call is in results/decision.json.

## Predictions versus outcome

| Quantity | Predicted | Measured |
|---|---|---|
| nt_web gap on FineWeb-EDU and DCLM | +0.005 to +0.020, p < 0.05 on every draw | p < 0.05 on every draw. FineWeb-EDU +0.0065–0.0068 (hit). DCLM +0.0029–0.0035 (miss, smaller) |
| Median nt_web / topical ratio | ≥ 0.8 | 0.52 (miss) |
| Excess passes at most 1 corpus | yes | 2 corpora pass (miss) |
| Primary call | generic_compressibility | mixed (miss) |
| nt_fiction call | generic_compressibility or mixed | topical_residual (miss; fiction gap is negative) |

## QA and limitations

- Validation: the recomputed topical gaps match the published length-controlled report (for example FineWeb-EDU L1 MMLU +0.00549 to +0.00583). An independent pandas recompute with hard-coded P7 edges (qa_recompute.py) reproduces 18 draw-by-reference gap checks (topical, nt_web, excess) with maximum absolute difference 0.
- Reviewer consensus (Cursor; Gemini via agy): nt_web is not topic-free. Its 32 same-corpus windows include medical, physics, legal and code text, so subtracting it can remove some topical signal. That biases the excess toward zero, which makes the DCLM and Pile residuals conservative. Both reviewers also suggested gzip-length-matched (Condition L3) references as a stronger control. That was not run.
- No model was trained; these are similarity scores, not held-out loss.
