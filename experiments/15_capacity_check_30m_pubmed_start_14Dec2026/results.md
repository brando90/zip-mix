# Experiment 15 results: ~30M-parameter capacity check (PubMed, fixed 8.39M tokens)

**Status:** 72/72 runs complete clean on skampere1 (GPU 2 shard0, GPU 3 shard1; seeds 86..97). Launched 12-13-2026 11:50 PM PST, done about 12:23 AM PST. PREREG committed before any run in 16dd36e; the frozen analysis script was committed in f9a9611 before the runs finished and before any results were read.

**Frozen call: claims_survive_capacity** (C1 holds, C2 holds by its seed-CI criterion, C3 = N1_holds_30m). Important qualifiers below: C2 is weak at 30M.

Model: d512, 8 layers, 8 heads, d_ff 2048 (29,479,936 parameters with tied 8,192-token embeddings; 5.57x the 5,289,472-parameter model), 2,048 steps x 32 x 128 = 8.39M tokens (0.285 tokens/parameter). NLL nats/token on fresh eval_window2 (PubMed 122 target / 508 broad blocks). 20,000-draw paired seed bootstrap (rng 0); exact sign test; Holm over C1–C3. Two-way = seed x block bootstrap (experiments/14_.../results_exp15).

| Id | Contrast | Split | Mean | Seed 95% CI | Two-way 95% CI | neg/pos | Holm sign p |
|---|---|---|---|---|---|---|---|
| C1 | within_domain_conditional − token_proportional | target | **−0.03665** | [−0.04188, −0.03067] | [−0.04916, −0.02217] | 12/0 | 0.00146 |
| C2 | doge_tilt4x − doge | target | **−0.00876** | [−0.01502, −0.00318] | [−0.02028, +0.00403] | 9/3 | 0.146 |
| C3 | doge_tilt4x − doge_tfidf_tilt4x | target | **+0.01687** | [+0.01286, +0.02154] | [+0.00685, +0.02708] | 0/12 | 0.00146 |
| sec | within_domain_conditional − token_proportional | broad | −0.00197 | [−0.00723, +0.00404] | | 7/5 | |
| sec | doge_tilt4x − doge | broad | +0.01181 | [+0.00759, +0.01584] | [+0.00503, +0.01863] | 1/11 | |
| sec | doge_tilt4x − doge_tfidf_tilt4x | broad | +0.01230 | [+0.00717, +0.01674] | | 2/10 | |
| sec | within_domain_conditional − within_tfidf_tilt4x | target | +0.01763 | [+0.01108, +0.02454] | [+0.00637, +0.02899] | 0/12 | |
| sec | within_domain_conditional − within_tfidf_tilt4x | broad | +0.01029 | [+0.00416, +0.01568] | | 2/10 | |
| sec | doge_tfidf_tilt4x − doge | target | −0.02563 | [−0.03291, −0.01853] | | 12/0 | |
| sec | doge_tfidf_tilt4x − doge | broad | −0.00049 | [−0.00597, +0.00564] | | 8/4 | |
| sec | doge − token_proportional | target | −0.37429 | [−0.38306, −0.36592] | | 12/0 | |

Mean fresh-target NLL by arm (30M vs 5.29M): token_proportional 4.863 vs 5.210 (Exp09); within_domain_conditional 4.826 vs 5.175; doge 4.489 vs 4.832 (Exp09) / 4.833 (Exp13); doge_tilt4x 4.480 vs 4.814/4.820; doge_tfidf_tilt4x 4.463 vs 4.807 (Exp13).

## Interpretation
- **Within-domain alignment (P) survives capacity on population masses:** C1 −0.0367 (12/12) is the same size as at 5.29M (−0.034 to −0.037); its broad change is not distinguishable from 0 (−0.0020 [−0.0072, +0.0040], 7/5).
- **On top of DoGE the Zip-Mix tilt is smaller at 30M (point estimates; no capacity-interaction test was run):** −0.0088 (9/3; Holm sign p 0.146; two-way CI includes 0) vs −0.013 to −0.018 at 5.29M, and its broad cost grows to +0.0118 [+0.0076, +0.0158] (above Exp09's +0.010 guard, which Exp15 did not pre-register as a gate). The frozen rule marks C2 as holding only because its seed-bootstrap CI upper bound is below 0; by the sign test (9/3, Holm p 0.146) and the seed x block CI it is not clearly different from 0. Paper wording: "On DoGE the Zip-Mix tilt averages −0.0088; the Holm sign test is 9/3 (p = 0.146) and the seed-by-block interval includes 0."
- **Compression is not special (N1) holds at 30M, with a larger point estimate than at 5.29M (no interaction test):** TF-IDF beats Zip-Mix on every seed, both stacked on DoGE (+0.0169) and with population masses (+0.0176). TF-IDF-on-DoGE keeps a −0.026 target gain with no detectable broad cost (−0.0005 [−0.0060, +0.0056]), so at 30M a lexical within-domain tilt dominates the compression tilt on both splits.
- Caveat: fixed tokens (0.29 tokens/parameter) and a repeating 13.2M-token pool; the DoGE proxy is 30M too. This is a capacity check, not a scale-up.

## Predictions vs outcome
C1 predicted −0.02..−0.04: hit (−0.037). C2 predicted −0.01..−0.02: weaker (−0.009). C3 predicted N1_holds (tie or TF-IDF better): hit, TF-IDF clearly better. Overall predicted claims_survive_capacity (70%): hit by the frozen rule, with the C2 caveat.

## Receipts
results/measured/shard{0,1}/<arm>_seed<s>/{metrics,mixture,final_stats,heldout_nll.npz,...}, results/manifest_shard{0,1}.json, results/frozen_config_shard{0,1}.json, results/logs. .pt checkpoints stay on skampere1 at /lfs/skampere1/0/brando9/zip-mix-final-12-13-2026/experiments/15_capacity_check_30m_pubmed_start_14Dec2026/runs.

## QA
analyze.py and the independent per-block script (Exp14) give identical means for the 5 shared contrasts. Outside results QA (12-14, read-only; qa_results/): Cursor recomputed all 72 metrics.json and confirms the frozen call and spot-checked numbers, and AGREES the Exp12 verdict stands; its errata are applied here. Gemini (agy) hit its quota (resets about 3 AM PST), so Codex (read-only) was the second reviewer: it independently reproduced all 12 seed comparisons, the Holm p-values and the two-way intervals, AGREES the Exp12 verdict stands, and asked that cross-capacity changes be called point-estimate differences (applied). Its extra two-way interval for TF-IDF-on-DoGE − DoGE broad is [−0.00931, +0.00910].

## Compute
About 33 minutes wall clock on 2 shared skampere1 A100s (reserved peak 2.14 GB final stage, 4.89 GB DoGE proxy, idle compute; nobody's job touched). About 1.1 GPU-hours. No cloud credits.
