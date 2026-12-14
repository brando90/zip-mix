# Experiment 16 results: ~29.5M-parameter capacity check on legal_patent and code_qa

**Status:** 96/96 runs complete clean on skampere1 (GPU 2 legal_patent, GPU 3 code_qa; seeds 98..105; one process per target). Launched 12-14-2026 12:40 AM PST, done about 1:25 AM PST. PREREG ee5241e was committed before any run; analyze.py is Exp15's, unchanged.

**Frozen calls: legal_patent = claims_survive_capacity; code_qa = claims_survive_capacity** (C1 and C2 hold, C3 = N1_holds_30m on both). Same model as Exp15: d512, 8 layers, 29,479,936 parameters, 8.39M tokens. NLL nats/token on fresh eval_window2 (legal 125 target / 505 broad blocks; code 127 / 503). 8 seeds per target (low power; exact sign p cannot go below 0.0078). Two-way = seed x block bootstrap (experiments/14_.../results_exp16).

| Target | Id | Contrast (target split) | Mean | Seed 95% CI | Two-way 95% CI | neg/pos | Holm sign p |
|---|---|---|---|---|---|---|---|
| legal | C1 | within_domain_conditional − token_proportional | **−0.04591** | [−0.05525, −0.03782] | [−0.06031, −0.03275] | 8/0 | 0.0234 |
| legal | C2 | doge_tilt4x − doge | **−0.02328** | [−0.03518, −0.01249] | [−0.03901, −0.00821] | 8/0 | 0.0234 |
| legal | C3 | doge_tilt4x − doge_tfidf_tilt4x | **+0.03430** | [+0.02488, +0.04450] | [+0.01411, +0.05476] | 0/8 | 0.0234 |
| code | C1 | within_domain_conditional − token_proportional | **−0.03455** | [−0.04223, −0.02578] | [−0.05169, −0.01610] | 8/0 | 0.0234 |
| code | C2 | doge_tilt4x − doge | **−0.03964** | [−0.04820, −0.03062] | [−0.05721, −0.02249] | 8/0 | 0.0234 |
| code | C3 | doge_tilt4x − doge_tfidf_tilt4x | **+0.00573** | [−0.00343, +0.01535] | [−0.01282, +0.02348] | 3/5 | 0.727 |

Secondary (seed CIs; unadjusted):
- Broad, doge_tilt4x − doge: legal +0.00619 [+0.00138, +0.01095] (two-way [−0.00176, +0.01426]); code −0.00525 [−0.00978, −0.00037] (two-way [−0.01193, +0.00164]).
- Broad, doge_tilt4x − doge_tfidf_tilt4x: legal +0.01203, code +0.01227 (Zip-Mix tilt costs more broad than the TF-IDF tilt on both).
- doge_tfidf_tilt4x − doge: legal target −0.05758, broad −0.00584; code target −0.04537, broad −0.01751 (TF-IDF tilt on DoGE has no broad cost and even improves broad).
- within_domain_conditional − within_tfidf_tilt4x (population masses): legal +0.02916 (0/8; two-way excludes 0), code +0.01235 (0/8 by sign; two-way [−0.0095, +0.0319] includes 0).
- doge − token_proportional target: legal −0.381, code −0.106.

## Interpretation
- **P survives capacity on all three targets.** The within-domain tilt vs token-proportional is −0.046 (legal) and −0.035 (code) at 29.5M, similar to or larger than at 5.29M (−0.032, −0.030) and −0.037 on PubMed (Exp15).
- **Unlike PubMed, the Zip-Mix tilt on DoGE stays clearly useful on legal (−0.023) and code (−0.040):** both seed and seed x block CIs exclude 0, with 8/8 seeds. The PubMed weakening in Exp15 is target-specific, not a general capacity effect. (Point-estimate comparisons; no capacity-interaction test.)
- **N1 holds at 29.5M on both targets:** TF-IDF beats Zip-Mix on DoGE by 0.034 on legal (0/8) and is a tie on code (+0.0057, two-way includes 0; the frozen rule calls N1_holds). In every comparison with a nonzero point estimate the sign favors TF-IDF; on legal and PubMed it is a clear win.
- The TF-IDF tilt on DoGE dominates on broad NLL at 30M on all three targets.
- Caveats as in Exp15 (fixed tokens at 0.285 tokens/parameter, repeating pool, same-size DoGE proxy). Same granularity caveat for Zip-Mix (document prefix) vs TF-IDF (chunk).

## Predictions vs outcome
C1 predicted −0.02..−0.04: legal −0.046 (slightly stronger), code −0.035 (hit). C2 predicted shrinking from −0.030/−0.034: observed −0.023 legal (shrunk) and −0.040 code (no shrink). C3 predicted TF-IDF better on legal and a tie on code: hit. Overall prediction (claims_survive on both, about 60%): hit.

## Receipts
results/measured/<target>/<arm>_seed<s>/{metrics,mixture,final_stats,heldout_nll.npz,...}, results/manifest_<target>.json, results/frozen_config_<target>.json, results/logs. Checkpoints stay on skampere1 at /lfs/skampere1/0/brando9/zip-mix-final-12-13-2026/experiments/16_capacity_check_30m_legal_code_start_14Dec2026/runs.

## QA
analyze.py and the independent per-block script (Exp14) agree on the five shared contrasts per target. Outside QA: see qa_results/.

## Compute
About 45 minutes wall clock on 2 shared skampere1 A100s (idle compute; nobody's job touched), about 1.5 GPU-hours. No cloud credits.
