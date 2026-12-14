# Experiment 09 results — DoGE-stacked compression tilt and alignment-signal controls

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/09_doge_stacked_alignment_controls_start_13Dec2026/results.md>

**Status:** COMPLETE. 144/144 runs, 0 failed, 0 recovered (skampere1, A100-SXM4-80GB GPUs 2 and 3, bf16, 4 shards x 4 seeds, 12-13-2026 17:45–18:05 PST). PREREG committed first (80f54bc). Analysis = analyze.py on CPU, no LLM.

## Bottom line

- **Pre-registered verdict: PARTIAL_target_gain_with_broad_cost.** The within-domain Zip-Mix rank tilt stacked on compact DoGE lowers held-out target NLL versus DoGE in 16/16 seeds, and the gain comes from the ranking (versus a shuffled-rank tilt with identical cell masses). It costs a small broad regression whose 95% CI upper bound (+0.01190) crosses the frozen +0.010 guard.
- **Compression is not special.** A TF-IDF cosine tilt built from the same 64 development blocks is as good as the Zip-Mix tilt (Zip-Mix minus TF-IDF +0.00211, CI [−0.00194, +0.00588], 5/11 seeds). Zip-Mix max tends to beat ZIP-FIT mean: −0.00731 (CI [−0.01181, −0.00298]; paired t p = 0.007 but sign p = 0.077, unadjusted secondary contrast).
- **Bin-level reweighting still adds nothing over domain matching.** zipmix_domain_bin minus domain_matched_zipmix on fresh target is +0.00017 (CI [−0.00286, +0.00357]). zipmix_domain_bin is slightly better than DoGE on target (−0.00728) but +0.27978 worse on broad (16/16 seeds).

Units: held-out NLL in nats/token, lower is better. fresh_target = eval_window2.npz target, n = 122 PubMed blocks; fresh_broad = eval_window2.npz broad, n = 508 blocks. Differences are first arm minus second arm, paired over training seeds 26..41; CI = 20,000-draw paired seed bootstrap; sign test exact two-sided; Holm over the 3 primary contrasts.

## Primary family and guard

| Contrast | Split | Mean [95% CI] | neg/pos | sign p (Holm) | paired t p (Holm) |
|---|---|---|---:|---:|---:|
| P1 doge_tilt4x − doge | fresh_target | **−0.01847** [−0.02286, −0.01382] | 16/0 | 3.05e-05 (9.16e-05) | 1.32e-06 (2.63e-06) |
| P2 doge_tilt4x − doge_tilt4x_shuffled | fresh_target | **−0.01652** [−0.01989, −0.01279] | 15/1 | 5.19e-04 (1.04e-03) | 2.51e-07 (7.53e-07) |
| P3 within_domain_conditional − within_tfidf_tilt4x | fresh_target | +0.00211 [−0.00194, +0.00588] | 5/11 | 0.21 (0.21) | 0.32 (0.32) |
| Guard doge_tilt4x − doge | fresh_broad | +0.00893 [+0.00589, +0.01190] | 2/14 | 0.0042 | 5.4e-05 |

## Per-arm means (16 seeds)

| Arm | fresh_target | fresh_broad |
|---|---:|---:|
| doge | 4.83208 | 4.88036 |
| doge_tilt4x | **4.81360** | 4.88929 |
| doge_tilt4x_shuffled | 4.83012 | 4.87945 |
| zipmix_domain_bin | 4.82479 | 5.16013 |
| domain_matched_zipmix | 4.82462 | 5.15516 |
| token_proportional | 5.20961 | 4.92357 |
| within_domain_conditional (Zip-Mix max tilt) | 5.17543 | 4.92578 |
| within_meanzip_tilt4x (ZIP-FIT mean tilt) | 5.18274 | 4.92709 |
| within_tfidf_tilt4x | 5.17333 | 4.92694 |

Third replication of the within-stratum gain: within_domain_conditional − token_proportional = −0.03418 [−0.03859, −0.02989], 16/16 (expt_v3: −0.03718; Exp 08: −0.03680 vs token_proportional, −0.03879 vs the shuffled tilt). TF-IDF tilt − token_proportional = −0.03629, 16/16.

## Predictions versus outcome (PREREG.md)

| Quantity | Predicted | Measured | |
|---|---|---|---|
| P1 fresh_target | −0.015 to −0.035, ≥14/16 | −0.01847, 16/16 | hit |
| doge_tilt4x − doge fresh_broad | −0.003 to +0.008 | +0.00893 | miss (worse) |
| P2 | −0.015 to −0.040 | −0.01652 | hit |
| P3 | −0.010 to +0.010, CI includes 0 | +0.00211, CI includes 0 | hit |
| max − mean tilt | −0.008 to +0.008 | −0.00731 | hit |
| within_domain_conditional − token_proportional | −0.030 to −0.045 | −0.03418 | hit |
| zipmix_domain_bin − doge target / broad | −0.008..+0.008 / +0.24..+0.30 | −0.00728 / +0.27978 | hit / hit |
| zipmix_domain_bin − domain_matched | −0.005..+0.005 | +0.00017 | hit |
| Verdict | PARTIAL_..._not_distinguishable_from_tfidf (50%) | PARTIAL_target_gain_with_broad_cost | miss (guard) |

## QA

- Independent recompute (qa_recompute.py, pure-Python, no shared code with analyze.py) reproduces every headline mean, sign count and sign p from the 144 raw metrics.json files. analyze.py rerun on the committed receipts on a different machine reproduces analysis.json byte for byte.
- Design review before results (Cursor cursor-agent; Gemini via agy, gemini-4-carbon, high effort), consensus points: (1) the CONFIRMED rule was too lenient, since a TF-IDF tie would count as confirmation; moot here because the verdict is PARTIAL and the tie is reported as "compression not special"; (2) no denominator check in analyze.py; moot because 144/144 cells completed; (3) a single PubMed target with n = 122 blocks, 5.3M-parameter models and 8.4M tokens per run cannot support a general claim; a second target is needed. Seed-bootstrap intervals treat the 122 evaluation blocks as fixed.
- Receipts: results/measured/shard{0..3}/<arm>_seed<k>/{metrics.json, mixture.json, heldout_nll.npz}, manifest.json, frozen_config.json; analysis.json and analysis.md. Checkpoints (.pt) stay on skampere1 at /lfs/skampere1/0/brando9/zip-mix-final-12-13-2026/experiments/09_.../runs/.

## Cost

Mean wall time per static run 27 s; DoGE-based arms 66 s, including the shared 512-step proxy. About 1.25 GPU-hours of summed stage time: 96 static runs x 27 s, plus 48 DoGE-based runs x 66 s minus the 32 duplicate counts of the shared ~41 s proxy. Run on 2 shared A100s; wall clock about 20 minutes. (Erratum fixed after results QA: an earlier draft said 1.8 GPU-hours, from 128 static runs and a proxy counted three times.) DoGE proxy FLOPs are charged to all three DoGE-based arms.
