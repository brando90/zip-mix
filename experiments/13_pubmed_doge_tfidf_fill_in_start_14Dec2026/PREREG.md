# Experiment 13 PREREG: PubMed TF-IDF-on-DoGE fill-in (is compression special on the stacked PubMed arm?)

Committed 12-14-2026 (about 11:00 PM PST on 12-13) **before any Exp13 run**. Seeds 54..85 have never been used in this repo.

## Why this experiment (mega-QA consensus)
Design QA (Cursor cursor-agent and Gemini agy gemini-4-carbon-high, prompts and verdicts in qa/) was asked to pick the single most claim-de-risking overnight experiment for the negative/clarifying preprint (Exp12 verdict: REFUTED as compression-specific; PARTIAL generic within-domain alignment; Q2 REFUTED).
- Both reviewers independently named the **missing PubMed TF-IDF-on-DoGE arm** (doge_tfidf_tilt4x exists only for legal/code in Exp11) as the gap that can still force a rewrite of claim N1 ("compression is not special").
- Gemini additionally wanted a 2x DoGE tilt (dose) and a ~30M-parameter model-capacity run; Cursor argued that rerunning the PubMed broad guard "chases a cutoff" and must not be pooled to overturn Exp09's frozen guard failure, and that a 30M model on the same 8.39M tokens does not clear the scale caveat.
- Consensus resolution: the primary is the PubMed fill-in (Cursor's frozen rule). doge_tilt2x is included only as an **exploratory, ungated** dose arm (cheap). Exp09's PubMed guard verdict is frozen and is **not** re-decided here; no pooling is used as a gate. The 30M capacity check, if run, is a separate experiment with its own PREREG.

## Setup (identical to Exp09 except seeds and arms)
- Data: experiments/04_validation_guided_zipmix/expt_v2/data (sha256 train.npz df2e5044..., eval_window2.npz 4707158c..., identical to Exp09).
- Model/training: 5.29M-parameter CausalLM (d256, 4 layers), 2048 steps x 32 x 128 = 8.39M tokens, DoGE proxy 512 steps; config.json is Exp09's with only arms/seeds/metadata changed.
- Arms (order matters; the stacked arms reuse the same seed's DoGE proxy weights): doge, doge_tilt4x, doge_tfidf_tilt4x, doge_tilt2x.
  - doge_tfidf_tilt4x: DoGE domain weights spread over (domain, CR-bin) cells by chunk count, then a 4x within-cell rank tilt on TF-IDF cosine to the 64 dev blocks' centroid (Exp11 code, unchanged).
  - doge_tilt2x (new): same as doge_tilt4x but tilt ratio 2.0.
- Seeds: 54..85 (32 fresh seeds), 4 shards x 8 seeds, on skampere1 GPUs that have idle compute.
- Eval: fresh_target (eval_window2, 122 PubMed blocks) and fresh_broad (508 blocks), NLL nats/token, lower is better.

## Primary contrast and frozen decision rule
D = NLL(doge_tilt4x) − NLL(doge_tfidf_tilt4x) on fresh_target (negative = Zip-Mix better). 20,000-draw paired seed bootstrap, numpy default_rng(0); exact two-sided sign test.
- **N1_holds_pubmed_stacked** if the 95% CI lower bound > −0.010: Zip-Mix is not meaningfully better than TF-IDF on DoGE for PubMed; keep N1's stacked-PubMed sentence.
- **N1_withdrawn_pubmed_stacked** if the 95% CI upper bound < −0.010: Zip-Mix beats TF-IDF by more than 0.010 on PubMed; N1 must be weakened to "compression is not special on 2 of 3 targets".
- **unresolved** otherwise; do not substitute the static Exp09 tie (+0.002).
- Robustness: the seed x block two-way bootstrap CI (experiments/14_seed_block_clustered_cis_start_14Dec2026/clustered_ci.py) is reported next to it. The call is labeled "robust" only if the two-way CI gives the same call.

## Secondary (reported, unadjusted, no gates)
- doge_tilt4x − doge, fresh_target and fresh_broad (replication of Exp09 P1 and its broad cost on new seeds; Exp09's frozen PARTIAL verdict stands regardless; any pooled 48-seed number is descriptive only).
- doge_tfidf_tilt4x − doge, fresh_target and fresh_broad.
- doge_tilt2x − doge, fresh_target and fresh_broad (exploratory dose; Exp08 measured 2x off population masses at about 54% of the 4x gain).

## Predictions (made before running)
- Primary: a tie, D within about ±0.006, so N1_holds_pubmed_stacked (about 75%). TF-IDF clearly better as on legal: about 15%. N1_withdrawn: about 10%.
- doge_tilt4x − doge target about −0.015 to −0.022, broad about +0.006 to +0.011.
- doge_tilt2x keeps about half the target gain with roughly half the broad cost.

## Exclusions / failure handling
Cells must have status complete and the frozen fingerprint; one automatic recovery as in Exp09 (max_recoveries 1). A seed is dropped from a contrast only if one of its two cells failed twice; all drops are reported.

