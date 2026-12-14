# Experiment 11 results: second-target replication (legal_patent, code_qa)

**Status:** 216/216 runs complete clean on skampere1 (GPU 2 legal_patent, GPU 3 code_qa, 2 shards each). Launched 12-13-2026 6:55 PM PST and done by 7:28 PM PST. PREREG was committed in 51447eb before the data build and runs.

**Frozen call:** **alignment_gain_generalizes_not_compression_specific**. This is the pre-registered modal prediction (about 50%). The gate is G1_all = true, G2_all = true, G3_all = false, broad_all = true.

Setup: NLL in nats/token on fresh_target / fresh_broad (eval_window2), lower is better. 12 paired seeds (42..53) per target. 95% CI from a 20,000-draw seed bootstrap. Exact sign test; Holm correction over the 6 primary tests.

| Target | Contrast | Mean diff [95% CI] | neg/pos | Holm sign p |
|---|---|---|---|---|
| legal_patent | G1 doge_tilt4x − doge (target) | −0.03042 [−0.03713, −0.02358] | 12/0 | 0.0029 |
| legal_patent | G2 doge_tilt4x − shuffled (target) | −0.03624 [−0.04170, −0.03070] | 12/0 | 0.0029 |
| legal_patent | G3 Zip-Mix-on-DoGE − TF-IDF-on-DoGE (target) | **+0.02351** [+0.01625, +0.03017] | 1/11 | 0.0127 (TF-IDF better) |
| legal_patent | broad co-primary doge_tilt4x − doge | +0.00268 [−0.00056, +0.00590] | 5/7 | passes (upper ≤ 0.010) |
| code_qa | G1 | −0.03437 [−0.04080, −0.02807] | 12/0 | 0.0029 |
| code_qa | G2 | −0.03358 [−0.03760, −0.03000] | 12/0 | 0.0029 |
| code_qa | G3 | −0.00269 [−0.00632, +0.00097] | 8/4 | 0.39 (tie) |
| code_qa | broad co-primary | −0.00568 [−0.00749, −0.00380] | 11/1 | passes |

Secondary contrasts (unadjusted):
- within_domain_conditional − token_proportional: −0.03245 (legal) and −0.03005 (code), 12/12 on both. This is the 4th and 5th replication of the within-domain gain.
- Static Zip-Mix tilt − TF-IDF tilt: +0.02532 [+0.01731, +0.03289] on legal (TF-IDF better) and +0.00731 [+0.00043, +0.01400] on code.
- doge_tfidf_tilt4x − doge:
  - legal: target −0.05393, broad +0.00719 [+0.00388, +0.01085], so the broad CI upper crosses 0.010.
  - code: target −0.03169, broad −0.00398.
- zipmix_domain_bin − doge: target −0.08668 / −0.12544, but broad +0.27457 / +0.37980 (12/12 worse).
- zipmix_domain_bin − domain_matched_zipmix: +0.00194 (legal, 6/6) and +0.01002 (code, 2/10; CR bins slightly hurt).

## Interpretation
- The within-domain validation-alignment tilt on top of DoGE generalizes. It gives −0.030 and −0.034 on the two new targets, and −0.018 on PubMed (Exp09). Ranking matters (G2), and broad cost stays inside the guard on both new targets.
- Compression is not the ingredient. TF-IDF on the same 64 dev documents ties Zip-Mix on code_qa and PubMed, and beats it significantly on legal_patent (+0.0235).
- CR-bin reweighting adds nothing over plain domain matching on any of the 3 targets. It carries a +0.27 to +0.38 broad penalty vs DoGE.

Predictions vs outcome:
- G1 was predicted at −0.005..−0.030. Observed −0.030 and −0.034, slightly stronger than predicted.
- G2: hit.
- G3 was predicted as a tie. It was a tie on code, but on legal TF-IDF was better.
- Broad was predicted at +0.000..+0.012. Observed +0.0027 and −0.0057.
- Overall call: hit.

## QA
- analyze.py output: results/measured/analysis.json.
- Independent recompute: qa_recompute.py has no shared code with analyze.py. It checks 108 complete cells per target. Max abs difference vs analysis.json is 0.0 for means, sign p and Holm p. Bootstrap CIs agree to RNG noise of about 1e-4.
- The data build reproduced the frozen PubMed alignment scores exactly on 300 documents (max_abs_diff 0; results/measured/<T>/data_manifest.json).
- External reviewers did not re-review Exp11. Its design was covered by the Exp09/10/11 design QA.

## Receipts
- results/measured/<T>/shard{0,1}/<arm>_seed<s>/{metrics,mixture,final_stats,proxy_stats,...}.json and training.jsonl. Checkpoints (.pt) and npz files were left on skampere1.
- Logs: results/logs.

## Compute
- About 30 minutes wall clock on 2 shared skampere1 A100s (4 shards, about 1.4 GB VRAM each). About 2 shard-hours summed.
- Other users' jobs were not touched. No cloud credits used.
