# Experiment 15 PREREG: model-capacity check (~30M parameters) of the within-domain tilt and the Zip-Mix vs TF-IDF comparison (PubMed)

Committed 12-14-2026 about 12:00 AM PST **before any Exp15 run**. Seeds 86..97 are fresh.

## Why
Every result so far uses a 5.29M-parameter model. Gemini (design QA for Exp13, experiments/13_.../qa/) proposed a ~30M-parameter run on the same token budget as the second-priority experiment; Cursor objected that it cannot clear the scale caveat (8.39M tokens at ~30M params is ~0.28 tokens/parameter, and the 13.2M-token pool still repeats). Both points are recorded. This experiment is therefore labeled a **capacity check at fixed tokens**, not a scale-up; it asks only whether the paper's two claims flip sign when the model is ~5.6x larger. GPUs on skampere1 are otherwise idle overnight, so it costs nothing.

## Setup
- Data: experiments/04_validation_guided_zipmix/expt_v2/data (same sha256 as Exp09/Exp13). Trainer: Exp13 train.py copied unchanged.
- Model: d_model 512, 8 layers, 8 heads, d_ff 2048 (~29.5M parameters including 8,192-token embeddings). Everything else identical to Exp09/13 (2,048 steps x 32 x 128 = 8.39M tokens, lr 5e-4, DoGE proxy 512 steps at the same size as the final model).
- Arms: token_proportional, within_domain_conditional, within_tfidf_tilt4x, doge, doge_tilt4x, doge_tfidf_tilt4x.
- Seeds 86..97 (12), 2 shards x 6 seeds, one shard per GPU (skampere1 GPUs 2 and 3).

## Primary contrasts (fresh_target, PubMed 122 blocks; 20,000-draw paired seed bootstrap, rng 0; exact sign test; Holm over the 3)
- C1 within_domain_conditional − token_proportional: **P_holds_30m** if the CI upper < 0.
- C2 doge_tilt4x − doge: **P_doge_holds_30m** if the CI upper < 0.
- C3 doge_tilt4x − doge_tfidf_tilt4x: **N1_holds_30m** if CI lower > −0.010; **N1_withdrawn_30m** if CI upper < −0.010; otherwise unresolved.
Overall: **claims_survive_capacity** if C1, C2 hold and C3 is N1_holds_30m; **claims_flip** if C1 or C2 has CI lower > 0, or C3 is N1_withdrawn_30m; otherwise **mixed**.
Robustness: seed x block two-way CIs (Exp14 script) reported alongside.

## Secondary (reported, no gates)
Broad split for C1–C3; within_domain_conditional − within_tfidf_tilt4x (target, broad); 30M vs 5.29M absolute NLL (Exp09/13 arms) for context.

## Predictions
C1 holds (gain about −0.02 to −0.04), C2 holds (about −0.01 to −0.02), C3 N1_holds (TF-IDF tie or better). Overall claims_survive_capacity about 70%; mixed 25%; flip 5%. Risk: with 0.28 tokens/parameter and repeated top chunks, tilted arms may overfit, which would show as smaller or reversed gains (that outcome is informative, not a failure).
