# Experiment 16 results: ~29.5M-parameter capacity check on legal_patent and code_qa

**Status:** 96/96 runs complete clean on skampere1 (GPU 2 legal_patent, GPU 3 code_qa; seeds 98..105; one process per target). Launched 12-14-2026 12:40 AM PST, done about 1:25 AM PST. PREREG ee5241e was committed at 12:40:40 AM, three seconds before the first launch (the PREREG text says about 12:55 AM; that time was a mistake, the commit timestamp is authoritative); analyze.py is Exp15's, unchanged.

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
- doge_tfidf_tilt4x − doge: legal target −0.05758, broad −0.00584; code target −0.04537, broad −0.01751 (TF-IDF tilt on DoGE: no broad cost; broad improves by seed CI only).
- within_domain_conditional − within_tfidf_tilt4x (population masses): legal +0.02916 (0/8; two-way excludes 0), code +0.01235 (0/8 by sign; two-way [−0.0095, +0.0319] includes 0).
- doge − token_proportional target: legal −0.381, code −0.106.

## Interpretation
- **The within-domain tilt vs token-proportional survives capacity on all three targets (C1 only; the DoGE-stacked half is target-dependent, below).** It is −0.046 (legal) and −0.035 (code) at 29.5M, similar to or larger than at 5.29M (−0.032, −0.030) and −0.037 on PubMed (Exp15).
- **On DoGE at 29.5M the Zip-Mix tilt stays negative on legal (−0.023, 8/8) and code (−0.040, 8/8); both seed and seed x block CIs exclude 0. PubMed is −0.009 and its seed x block CI includes 0.** Legal also shrank relative to 5.29M (−0.030 to −0.023), like PubMed (−0.013/−0.018 to −0.009), while code strengthened (−0.034 to −0.040). Codex's exploratory bootstrap of the capacity-induced change, PubMed (Exp13→15) minus legal (Exp11→16), is −0.0026 [−0.0169, +0.0124]: whether capacity effects differ across targets is unresolved.
- **N1 is not withdrawn at 29.5M on either target:** TF-IDF beats Zip-Mix on DoGE by 0.034 on legal (0/8; two-way excludes 0). On code the contrast is +0.0057 (3/5 seeds, sign p 0.73; seed CI [−0.0034, +0.0154], two-way [−0.0128, +0.0235]): the frozen rule (seed CI lower > −0.010) labels it N1_holds_30m, but the two-way lower bound is below −0.010, so by that CI it is unresolved. Honest reading: inconclusive on code (neither equivalence nor a TF-IDF advantage is established; the seed interval clears -0.010 but the two-way interval crosses both 0 and -0.010), TF-IDF better in aggregate on legal and PubMed.
- The TF-IDF tilt on DoGE has lower broad NLL than the Zip-Mix tilt on DoGE on legal (−0.006 vs +0.006) and code (−0.018 vs −0.005, seed CIs; two-way CIs not computed for these), and in PubMed (Exp15) it had no detectable broad cost (−0.0005, CI includes 0).
- Caveats as in Exp15 (fixed tokens at 0.285 tokens/parameter, repeating pool, same-size DoGE proxy). Same granularity caveat for Zip-Mix (document prefix) vs TF-IDF (chunk).

## Predictions vs outcome
C1 predicted −0.02..−0.04: legal −0.046 (slightly stronger), code −0.035 (hit). C2 predicted shrinking from −0.030/−0.034: observed −0.023 legal (shrunk) and −0.040 code (no shrink). C3 predicted TF-IDF better on legal and a tie on code: hit. Overall prediction (claims_survive on both, about 60%): hit.

## Codex review addendum (12-14)
Codex (read-only) independently recomputed all 96 metrics.json and per-block files at 4835267; all six primary means, seed intervals, Holm p-values and two-way intervals reproduce, and it AGREES the Exp12 verdict stands. Additional points applied here and in the paper: (1) the legal TF-IDF advantage is again sub-domain dependent at 29.5M: per-domain Zip-on-DoGE − TF-IDF-on-DoGE is FreeLaw +0.09887 (TF-IDF better) and USPTO −0.02924 (Zip-Mix better), each unanimous over 8 seeds, so scope the claim to aggregate legal; (2) broad comparators must be named: TF-IDF-on-DoGE vs plain DoGE on legal broad has two-way interval [−0.01425, +0.00271]; the Zip tilt on DoGE legal broad seed CI upper (+0.01095) exceeds the historical +0.010 guard, which Exp16 did not pre-register; (3) PREREG timestamp: GitHub confirms ee5241e at 12:40:40 AM, seven seconds before launch.

## Receipts
results/measured/<target>/<arm>_seed<s>/{metrics,mixture,final_stats,heldout_nll.npz,...}, results/manifest_<target>.json, results/frozen_config_<target>.json, results/logs. Checkpoints stay on skampere1 at /lfs/skampere1/0/brando9/zip-mix-final-12-13-2026/experiments/16_capacity_check_30m_legal_code_start_14Dec2026/runs.

## QA
analyze.py and the independent per-block script (Exp14) agree on the five shared contrasts per target. Outside results QA (12-14, Cursor + Codex; Gemini quota exhausted; qa_results/): Cursor confirms the frozen calls and all six primary means and AGREES the Exp12 verdict stands; its errata (C1-only wording, interaction-test caveat, code N1 two-way reading, broad-NLL wording, commit timing, not extending the +0.010 guard pass to legal: legal seed CI upper is +0.01095) are applied above.

## Compute
About 45 minutes wall clock on 2 shared skampere1 A100s (idle compute; nobody's job touched), about 1.5 GPU-hours. No cloud credits.
