# Experiment 16 PREREG: ~29.5M-parameter capacity check on the legal and code targets

Committed 12-14-2026 at 12:40 AM PST (commit ee5241e, 12:40:40; the first run launched at 12:40:43) **before any Exp16 run**. Seeds 98..105 are fresh.

## Why
Exp15 (PubMed, 29.5M params) kept the within-domain gain and widened TF-IDF's lead, but the Zip-Mix tilt on DoGE weakened to −0.009. This repeats Exp15 on the Exp11 targets (legal_patent = FreeLaw + USPTO; code_qa = Github + StackExchange) so the capacity conclusion does not rest on one target. Same overnight idle GPUs; decision rule copied from Exp15 so nothing is tuned after seeing Exp15.

## Setup
Exp15 config (d512, 8 layers, 8 heads, d_ff 2048; 8.39M tokens) and the Exp13/15 trainer, on experiments/11_second_targets_replication_start_13Dec2026/data/{legal_patent,code_qa}. Arms: token_proportional, within_domain_conditional, within_tfidf_tilt4x, doge, doge_tilt4x, doge_tfidf_tilt4x. Seeds 98..105 (8) per target; one shard per target (legal on GPU 2, code on GPU 3).

## Decision rule (per target; identical to Exp15, analyze.py unchanged)
C1 within_domain_conditional − token_proportional (holds if seed CI upper < 0); C2 doge_tilt4x − doge (holds if seed CI upper < 0); C3 doge_tilt4x − doge_tfidf_tilt4x (N1_holds if CI lower > −0.010, N1_withdrawn if CI upper < −0.010). Overall per target: claims_survive_capacity / claims_flip / mixed as in Exp15. Holm within each target over C1–C3. We will also report the sign test and seed x block CIs and describe C2 by them (Exp15 QA lesson).

## Predictions
Both targets: C1 holds (−0.02..−0.04). C2 holds on code (Exp11 at 5.29M: −0.034) and probably legal (−0.030), shrinking somewhat at 30M. C3: legal TF-IDF better (as at 5.29M, +0.024), code tie (CI may include 0 → N1_holds). Overall claims_survive_capacity on both about 60%; mixed 35%; flip 5%. With 8 seeds, power is lower than Exp15.
