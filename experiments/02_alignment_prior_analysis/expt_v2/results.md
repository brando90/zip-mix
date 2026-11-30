# Experiment 02 expt_v2 — Fixed `1,024`-Byte Window Control for Q2 and Q5

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/02_alignment_prior_analysis/expt_v2/results.md>

**As of:** 11-29-2026 20:26 PT (America/Los_Angeles)

**Status:** COMPLETE (`45,000` disjoint documents scored cleanly across 3 corpora × 3 disjoint `5,000`-document draws; zero missing draws, zero negative-control failures, `322.56s` total wall clock on CPU with 8 workers).

## Bottom line

Slicing every document to an exact `1,024`-byte UTF-8 prefix (`window_bytes = 1024`, zero length variance) removes the `-0.995` to `-0.977` document-length confound observed in the variable-length Phase 3–4 pilot and **flips the length-matched `cr_lz4_win` Q2 call from `not_supported` (`0/9` pass A and B) to `supported` (`9/9` corpus-by-reference settings pass A, B, and C, permutation `p-val=1.0e-4` on all 27 draws)** for both ZIP-FIT mean similarity and Zip-Mix maximum similarity. Across the 27 draws, `B4+B5` exceeds `B6+B7` by **+0.00572 to +0.00958** ZIP-FIT mean similarity units (`1 - gzip NCD`), and `B4+B5` sum-score excess weight is **+0.0104 to +0.0179** (`1.04` to `1.79` percentage points above the band's document share). **Two critical scientific boundaries remain:** (1) `mean_score` decreases monotonically from `B1–B3` through `B7` (`Spearman(score, cr_lz4_win) = -0.780` to `-0.438`), so the `B4+B5 > B6+B7` win reflects lower gzip compressibility penalty on lower-CR prefixes rather than an isolated Goldilocks peak above `B1–B3`; and (2) even with length fixed, excess bucket mass is only `1–2` percentage points, and on full-document CR (`cr_lz4_full`) `ZIP-FIT` remains `not_supported` (`4/9` pass AB, `1/9` passes ABC). For **Q5 (retargetability)**, removing length variance lowers cross-reference Spearman from `> 0.996` (Phase 3–4) to **`0.836–0.975`** (ZIP-FIT) and **`0.605–0.746`** (Zip-Mix max) and shifts math domains (`DM Mathematics`: `0.0589` MMLU vs `0.0744` GSM8K), while `USPTO Backgrounds` and `PubMed Abstracts` stay top-2 across all three suites.

## Primary results table (`cr_lz4_win`, `ZIP-FIT mean similarity`, 3 disjoint 5,000-doc draws each)

`A`: mid-band (`B4+B5`) sum-score excess `(alpha_mid - pop_mid) > 0` (`perm p < 0.05`). `B`: `(mean_mid - mean_high) > 0` (`perm p < 0.05`). `C`: positive mid-minus-high gap in `>= 3` eligible `full_byte_length` quartiles. Majority requires `>= 2/3` draws.

| Corpus | Alignment reference | A | B | C | Excess weight range (`B4+B5`) | Mid minus high range (`B4+B5 - B6+B7`) | Residual Spearman (`full_byte_length` vs score) |
|---|---|---|---|---|---|---|---|
| `fineweb_edu` | MMLU validation | pass | pass | pass | +0.0159 to +0.0164 | +0.00852 to +0.00878 | -0.043 to -0.009 |
| `fineweb_edu` | GSM8K train questions | pass | pass | pass | +0.0161 to +0.0165 | +0.00810 to +0.00832 | -0.044 to -0.036 |
| `fineweb_edu` | ARC-Challenge validation | pass | pass | pass | +0.0174 to +0.0179 | +0.00907 to +0.00933 | -0.048 to -0.021 |
| `dclm` | MMLU validation | pass | pass | pass | +0.0127 to +0.0131 | +0.00871 to +0.00894 | -0.080 to -0.048 |
| `dclm` | GSM8K train questions | pass | pass | pass | +0.0125 to +0.0131 | +0.00815 to +0.00841 | -0.102 to -0.066 |
| `dclm` | ARC-Challenge validation | pass | pass | pass | +0.0138 to +0.0143 | +0.00916 to +0.00958 | -0.098 to -0.066 |
| `pile` | MMLU validation | pass | pass | pass | +0.0114 to +0.0133 | +0.00572 to +0.00650 | -0.229 to -0.204 |
| `pile` | GSM8K train questions | pass | pass | pass | +0.0104 to +0.0116 | +0.00671 to +0.00724 | -0.217 to -0.191 |
| `pile` | ARC-Challenge validation | pass | pass | pass | +0.0118 to +0.0137 | +0.00683 to +0.00751 | -0.230 to -0.204 |

- **`Zip-Mix max` on `cr_lz4_win`:** Also **`supported` (`9/9` pass A, B, and C)**; excess weight `+0.0076` to `+0.0193`, mid-minus-high `+0.00587` to `+0.01337`.
- **Continuity axis (`cr_lz4_full`, full-document LZ4 CR):** Every single draw (`27/27`) still has positive `B4+B5 - B6+B7` mean similarity (`+0.00302` to `+0.00582`, B passes `9/9`), because length confounding inside similarity is gone. However, because low-CR (`B1–B3`) long documents also score higher than high-CR documents and fill excess mass elsewhere, A passes `4/9` (`dclm` `3/3`, `pile` MMLU `1/3`, `fineweb_edu` `0/3`), yielding **`not_supported` (`1/9` ABC)** for ZIP-FIT and **`mixed` (`5/9` AB, `2/9` ABC)** for Zip-Mix max.

## Bucket monotonicity & Q5 retargetability (`cr_lz4_win`, mean across draws)

Mean ZIP-FIT similarity to MMLU validation across P7 buckets (`B1`..`B7`):
- **`fineweb_edu`:** `B1` `0.1429` (`n=0.3`), `B2` `0.1138` (`5.3`), `B3` `0.1118` (`31.3`), **`B4` `0.1063` (`157`)**, **`B5` `0.0996` (`1016`)**, `B6` `0.0923` (`3580`), `B7` `0.0843` (`210`).
- **`dclm`:** `B1` `0.1069` (`1.0`), `B2` `0.1125` (`3.3`), `B3` `0.1021` (`24.0`), **`B4` `0.1022` (`94`)**, **`B5` `0.0975` (`709`)**, `B6` `0.0903` (`3583`), `B7` `0.0830` (`586`).
- **`pile`:** `B1` `0.1064` (`80.7`), `B2` `0.0980` (`156.0`), `B3` `0.0940` (`271.7`), **`B4` `0.0958` (`600.3`)**, **`B5` `0.0948` (`1482.3`)**, `B6` `0.0895` (`2220.0`), `B7` `0.0819` (`189.0`).

Cross-reference Spearman rank correlations across documents (`|V|=200`, min..max over 3 draws):
- **ZIP-FIT mean:** `MMLU vs ARC`: `0.963–0.975`; `MMLU vs GSM8K`: `0.866–0.903`; `GSM8K vs ARC`: `0.836–0.921`.
- **Zip-Mix max:** `MMLU vs ARC`: `0.668–0.711`; `MMLU vs GSM8K`: `0.605–0.634`; `GSM8K vs ARC`: `0.683–0.746`.

Across the `15,000` fixed `1,024`-B Pile documents, **USPTO Backgrounds** (`0.1037` MMLU, `0.0972` GSM8K, `0.1020` ARC) and **PubMed Abstracts** (`0.0988`, `0.0933`, `0.0957`) remain top-2 regardless of target suite, whereas **DM Mathematics** (`n=246`) jumps from `0.0589` (under MMLU) to `0.0744` (under GSM8K).

## Figures and files

- [Bucket means (`cr_lz4_win`)](results/figures/fixed1024_zipfit_mean_by_bucket.png)
- [Mid-band excess weight (`cr_lz4_win`)](results/figures/fixed1024_zipfit_excess_mmlu.png)
- [Cross-reference correlation & Pile domain means](results/figures/fixed1024_cross_suite_and_pile_domains.png)
- Tables & decisions: [`results/decision.json`](results/decision.json), [`results/tests.csv`](results/tests.csv), [`results/bucket_table.csv`](results/bucket_table.csv), [`results/cross_suite.csv`](results/cross_suite.csv), [`results/pile_domain_means.csv`](results/pile_domain_means.csv)
- Protocol & tests: [`PROTOCOL.md`](PROTOCOL.md), [`test_fixed_window.py`](test_fixed_window.py) (`4 passed`), [`run_fixed_window.py`](run_fixed_window.py)

**TLDR-end:** [zip-mix: exp02 expt_v2 fixed1024] Fixing every document prefix to 1,024 bytes eliminates the -0.995 length confound and flips Q2 to supported (9/9 ABC, +0.0057 to +0.0096 mid-vs-high, p=1e-4), but similarity declines monotonically with CR rather than peaking inside B4-B5, sum-score excess is only 1.04-1.79 pp, and USPTO/PubMed still dominate all three target suites.
