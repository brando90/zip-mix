# Experiment 10 PREREG — non-topical reference control for the Experiment 02 B4–B5 advantage

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/10_nontopical_reference_control_start_13Dec2026/PREREG.md>

**Written and committed:** 12-13-2026 (America/Los_Angeles), after building the two non-topical reference sets (results/reference_blocks.json) and before scoring any document window against them.

## Question

Experiment 02 found that on 2,048-byte windows, ZIP-FIT similarity to the alignment references is higher in B4–B5 than in B6–B7 (window LZ4 CR), even after matching gzip lengths (L3: gap +0.00073 to +0.01260 on 53/54 draws). It is a monotone decline with CR, not a mid-band peak, so Q2 (Goldilocks) is already not supported. The remaining question (suggestion p9 in the L3 report) is whether that slope is about the target at all. If a reference with no target topic gives the same slope, the B4–B5 edge is generic compressibility: less compressible windows share fewer gzip back-references with any 2,048-byte English block.

## Design (frozen)

- Windows: the identical 45,000 length-controlled windows (FineWeb-EDU sample-10BT, DCLM baseline 1.0, Pile uncopyrighted; seeds 42/123/456; 5,000 per draw; first 2,048 bytes). Re-streamed with the same code; the run aborts unless the window sha256 sequence equals the published one.
- Topical similarities: the published length-controlled scores (6 references: L1 MMLU, GSM8K, ARC questions; L2 STEM and biology, GSM8K solutions, code), unchanged.
- Non-topical references, 32 blocks x 2,048 bytes each, same gzip-9 mtime=0 1−NCD code (prior_core.score_one):
  - nt_web (primary): 32 first-2,048-byte windows from the same corpus, stream shuffle seed 777, excluding every window in the 45,000-window draw.
  - nt_fiction: bytes 40,000–42,047 of each of 32 English Project Gutenberg books (ASCII >= 98%, letters >= 60%).
- Excess similarity per window = topical similarity − non-topical similarity.
- Test per draw: mean(B4+B5) − mean(B6+B7) with the Experiment 02 one-sided permutation test (10,000 shuffles, seed 42), for topical, non-topical, and excess scores; Spearman with window CR.

## Decision rule (frozen, implemented in run_nontopical.py decide())

On ZIP-FIT mean, window LZ4 CR, separately for each non-topical reference (nt_web primary):
- An (corpus, topical reference) pair passes if the excess gap is > 0 with p < 0.05 on at least 2 of 3 seeds. A corpus passes if at least 4 of the 6 topical references pass.
- topical_residual: all 3 corpora pass (the target-specific part of the similarity still favors B4–B5).
- generic_compressibility: at most 1 corpus passes and the median ratio (non-topical gap / topical gap) over the 54 draws is >= 0.5.
- mixed: anything else.

## Predictions

| Quantity | Prediction |
|---|---|
| nt_web gap (B4+B5 − B6+B7), FineWeb-EDU and DCLM | positive, +0.005 to +0.020, p < 0.05 on every draw |
| Median ratio nt_web gap / topical gap | >= 0.8 |
| Excess (topical − nt_web) gap | near 0 or negative on FineWeb-EDU and DCLM; at most 1 corpus passes |
| Primary call (nt_web) | generic_compressibility (about 70%), mixed (about 25%), topical_residual (about 5%) |
| nt_fiction call | generic_compressibility or mixed |

## Compute and commands

CPU only, on the bot's own box (no SNAP, no cloud credits): stream 9 draws plus the reference windows from Hugging Face, score with 6 workers.

    python3 experiments/10_nontopical_reference_control_start_13Dec2026/run_nontopical.py --workers 6
    python3 experiments/10_nontopical_reference_control_start_13Dec2026/run_nontopical.py --analyze-only

No model is trained; this measures similarity scores only.
