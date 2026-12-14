# Experiment 13 results: PubMed TF-IDF-on-DoGE fill-in

**Status:** 128/128 runs complete clean on skampere1 (GPUs 2 and 3, 4 shards x 8 seeds, seeds 54..85). Launched 12-13-2026 10:58 PM PST, done 11:18 PM PST. PREREG committed before any run in 13db32b (12-13-2026 10:47 PM PST; the PREREG text says "about 11:00 PM").

**Frozen call: N1_holds_pubmed_stacked (robust).** The primary 95% CI lower bound (+0.00964) is far above −0.010; the seed x block two-way CI [+0.00568, +0.01966] gives the same call. In fact the sign is the opposite of what compression-specificity needs: **TF-IDF-on-DoGE beats Zip-Mix-on-DoGE on PubMed by 0.0126 nats/token, 29/32 seeds.**

Setup: 5.29M-param CausalLM, 8.39M tokens/run, PubMed target (expt_v2 data, identical sha256 to Exp09). NLL nats/token on fresh eval_window2 (122 target / 508 broad blocks), lower is better. 20,000-draw paired seed bootstrap (rng 0); exact two-sided sign test. Two-way = seed x block pigeonhole bootstrap (experiments/14_seed_block_clustered_cis_start_14Dec2026/results_exp13).

| Contrast | Split | n | Mean | Seed 95% CI | Two-way 95% CI | neg/pos | sign p |
|---|---|---|---|---|---|---|---|
| **Primary:** doge_tilt4x − doge_tfidf_tilt4x | target | 32 | **+0.01264** | [+0.00964, +0.01551] | [+0.00568, +0.01966] | 3/29 | 2.6e-6 |
| doge_tilt4x − doge | target | 32 | −0.01326 | [−0.01527, −0.01122] | [−0.02220, −0.00279] | 31/1 | 1.5e-8 |
| doge_tilt4x − doge | broad | 32 | +0.00978 | [+0.00727, +0.01231] | [+0.00327, +0.01644] | 2/30 | 2.5e-7 |
| doge_tfidf_tilt4x − doge | target | 32 | −0.02590 | [−0.02893, −0.02284] | [−0.03525, −0.01473] | 32/0 | 4.7e-10 |
| doge_tfidf_tilt4x − doge | broad | 32 | +0.00798 | [+0.00541, +0.01074] | [−0.00052, +0.01724] | 4/28 | 1.9e-5 |
| doge_tilt2x − doge (exploratory) | target | 32 | −0.00820 | [−0.01152, −0.00491] | [−0.01445, −0.00129] | 25/7 | 0.0021 |
| doge_tilt2x − doge (exploratory) | broad | 32 | +0.00164 | [−0.00109, +0.00434] | [−0.00250, +0.00572] | 13/19 | 0.38 |
| doge_tilt2x − doge_tilt4x (exploratory) | target | 32 | +0.00506 | [+0.00192, +0.00808] | | 10/22 | 0.0501 |
| doge_tilt2x − doge_tilt4x (exploratory) | broad | 32 | −0.00814 | [−0.01123, −0.00519] | | 28/4 | 1.9e-5 |

## Interpretation
- **N1 holds (frozen call).** Descriptively, with the DoGE-stacked tilt Zip-Mix does not beat TF-IDF in aggregate target NLL on any of the three targets: PubMed TF-IDF better by 0.0126 (this experiment), legal TF-IDF better by 0.0235 (Exp11), code tie (−0.0027). The earlier PubMed tie (Exp09 P3, +0.002) was for the population-mass tilts.
- The DoGE + 4x Zip-Mix tilt replicates on 32 fresh PubMed seeds (−0.0133, 31/32), a bit smaller than Exp09 (−0.0185). Its broad cost again fails the guard criterion (+0.0098, seed CI upper +0.0123 > +0.010; two-way upper +0.0164), consistent with Exp09's frozen PARTIAL verdict (which is not re-decided here).
- Exploratory dose (ungated, descriptive): the 2x tilt keeps about 62% of the 4x target gain (−0.0082) with broad change +0.0016 [−0.0011, +0.0043] (two-way [−0.0025, +0.0057]), numerically below +0.010. This is a dose/frontier trade-off, matching Exp08; it is exploratory and was not a gate.
- TF-IDF-on-DoGE also costs broad (+0.0080, seed CI upper +0.0107; the two-way CI [−0.0005, +0.0172] includes 0), so the target/broad trade-off is a property of within-domain alignment tilting in general, not of compression.

## Predictions vs outcome
- Primary predicted as a tie (75%); outcome is the "TF-IDF clearly better" branch (pre-assigned about 15%). The call N1_holds_pubmed_stacked was predicted and holds.
- doge_tilt4x − doge target predicted −0.015..−0.022: observed −0.0133 (slightly weaker). Broad predicted +0.006..+0.011: observed +0.0098 (hit).
- 2x keeps about half the gain with about half the cost: observed 62% of the gain with 17% of the broad cost.

## Caveats
- Granularity: Zip-Mix is a document-level score (max 1 − NCD on the first 1,024 bytes, copied onto all chunks of a document; e.g., 8,347 PubMed Central chunks share 432 scores), while TF-IDF scores each 128-token chunk against one dev centroid. The contrast compares the two scorers as implemented, not compression vs lexical overlap at equal granularity.
- Results are aggregate target NLL over PubMed Abstracts + Central blocks.

## QA
- analyze.py (results/measured/analysis.json) and the independent seed x block script in Exp14 (different code path: per-block heldout_nll.npz instead of metrics.json) give identical means for all five shared contrasts.
- Outside results QA (12-14, Cursor + Gemini, read-only; qa_results/): both confirm the frozen call N1_holds_pubmed_stacked, spot-checked numbers match, and both AGREE the Exp12 verdict stands. Their wording errata ("strengthened", "never beats", guard language for the ungated 2x arm, TF-IDF broad two-way CI, granularity, per-shard manifests, timestamp) are applied above.

## Receipts
results/measured/shard{0..3}/<arm>_seed<s>/{metrics,mixture,final_stats,heldout_nll.npz,...}; results/manifest_shard{0..3}.json, results/frozen_config_shard{0..3}.json; .pt checkpoints stay on skampere1 at /lfs/skampere1/0/brando9/zip-mix-final-12-13-2026/experiments/13_pubmed_doge_tfidf_fill_in_start_14Dec2026/runs. Logs in results/logs.

## Compute
About 20 minutes wall clock on 2 shared skampere1 A100s (idle compute next to another user's idle vLLM; nobody's job touched). No cloud credits.

