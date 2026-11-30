# Experiment 04 expt_v2 — Complete Pretraining Mixture Results

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v2/results.md>

**Status:** COMPLETE (`48/48` complete, `0` failed, `0` recovered, `full_clean_matrix=true`; started 11-29-2026 20:28 PT, finished 11-29-2026 23:56 PT)

**Last updated:** 11-29-2026 23:56 PT

## Bottom line

Joint `(domain, compression_bin)` Boltzmann validation alignment (`zipmix_domain_bin`, `38.77%` PubMed mass, zero reference/proxy model training) **closes the `~0.40`-nat held-out biomedical target gap to compact DoGE** (`4.81711` vs `4.81753` nats/token on fresh non-overlapping `eval_window2.npz`, paired `zipmix_domain_bin minus doge = -0.00042 [-0.01807, +0.01722]`, raw exact two-sided sign-test `p-val=1.0`, `Holm p-val=1.0`) and **beats `token_proportional`, `zipmix_static`, `shuffled_domain_bin`, `within_domain_conditional`, and compact `doremi` in all `6/6` paired seeds (`raw p-val=0.03125`, `Holm p-val=0.21875`, `-0.355` to `-0.460` nats/token on `fresh_target`)**. **However, the ablation arms reveal two crucial limits:** (1) `zipmix_domain_bin` does not beat exact domain-marginal matching (`domain_matched_zipmix`, `38.77%` PubMed, uniform within domain: `fresh_target diff = -0.00130 [-0.00825, +0.00566]`, `raw p-val=0.6875`, continuity `target diff = +0.00490 [-0.00705, +0.01685]`, `p-val=0.21875`), showing the large target NLL gain comes from unlocking `38.77%` domain exposure rather than within-domain compression binning; and (2) `zipmix_domain_bin` suffers severe broad-domain regression (`5.16108` vs `doge` `4.88520`, `+0.27588 [0.26263, 0.28913]`, `p-val=0.03125`) because it leaves `26.04%` mass on `Pile-CC` while starving `DM Mathematics` (`0.29%` vs `5.50%` DoGE) and `ArXiv`/`Github`/`FreeLaw`. Crucially, in the **fixed-exposure within-stratum test** (`within_domain_conditional` minus `token_proportional`, locking identical `14.83%` PubMed and `(domain, bin)` cell marginals), compression-similarity ranking **wins in all `6/6` seeds on both target windows without broad regression** (`fresh_target = -0.03075 [-0.04192, -0.01958]`, `p-val=0.03125`; `target = -0.03858 [-0.04647, -0.03069]`, `p-val=0.03125`; `fresh_broad = +0.00131 [-0.00497, +0.00759]`, `p-val=0.6875`).

## Per-arm held-out NLL and cost (`8` arms × `6` seeds = `48/48` complete)

Negative log-likelihood (NLL) in nats per next-token prediction; lower is better. Perplexity is `exp(mean NLL)`. Final predicted-token budget: `8,388,608` per cell (`402,653,184` total across all 48 final models). Descriptive 95% Student-$t$ intervals (`df = 5`) are conditional on the frozen data splits.

| Arm | PubMed mass | Fresh Target W2 NLL [95% CI] | Fresh W2 PPL | Fresh Broad W2 NLL [95% CI] | Continuity Target W1 NLL [95% CI] | Continuity Broad W1 NLL [95% CI] | Total wall (6 seeds) | Total FLOPs proxy / cell |
|---|---:|---|---:|---|---|---|---:|---:|
| `zipmix_domain_bin` | 38.77% | 4.81711 [4.80919, 4.82502] | 123.61 | 5.16108 [5.14993, 5.17222] | 4.76833 [4.75591, 4.78075] | 5.07290 [5.06035, 5.08546] | 1293.3s (21.6m) | 2.662e+14 |
| `doge` (compact) | 39.13% | 4.81753 [4.80195, 4.83311] | 123.66 | 4.88520 [4.87853, 4.89187] | 4.76224 [4.74789, 4.77658] | 4.77819 [4.77183, 4.78456] | 2351.6s (39.2m) | 3.411e+14 |
| `domain_matched_zipmix` | 38.77% | 4.81840 [4.80743, 4.82938] | 123.77 | 5.15434 [5.14251, 5.16617] | 4.76343 [4.75351, 4.77335] | 5.06475 [5.05375, 5.07575] | 1303.6s (21.7m) | 2.662e+14 |
| `within_domain_conditional` | 14.83% | 5.17236 [5.16163, 5.18308] | 176.33 | 4.92053 [4.91096, 4.93010] | 5.13994 [5.12945, 5.15043] | 4.82303 [4.81358, 4.83248] | 1349.5s (22.5m) | 2.662e+14 |
| `zipmix_static` | 15.20% | 5.19263 [5.18809, 5.19718] | 179.94 | 4.92141 [4.91146, 4.93135] | 5.16301 [5.15536, 5.17065] | 4.82322 [4.81136, 4.83507] | 1412.5s (23.5m) | 2.662e+14 |
| `token_proportional` | 14.83% | 5.20310 [5.19044, 5.21577] | 181.84 | 4.91922 [4.91366, 4.92478] | 5.17852 [5.16779, 5.18925] | 4.82001 [4.81532, 4.82471] | 1341.8s (22.4m) | 2.662e+14 |
| `shuffled_domain_bin` | 13.63% | 5.25928 [5.10327, 5.41529] | 192.34 | 4.93781 [4.89538, 4.98024] | 5.22546 [5.06222, 5.38870] | 4.84558 [4.79327, 4.89788] | 1349.3s (22.5m) | 2.662e+14 |
| `doremi` (compact) | 15.56% | 5.27716 [5.23471, 5.31960] | 195.81 | 4.90173 [4.89084, 4.91261] | 5.26131 [5.21754, 5.30507] | 4.82123 [4.80718, 4.83529] | 2009.1s (33.5m) | 3.882e+14 |

## Paired-seed contrasts (`zipmix_domain_bin` minus comparator; negative favors `zipmix_domain_bin`)

Six paired seeds (`0..5`); two-sided exact binomial sign test (`min p = 0.03125`); Holm step-down across all 7 reported target contrasts (note: `within_domain_conditional` is included in `analysis.py`'s 7-comparator table, so 6/6 wins after Holm `m=7` yield `Holm p = 0.21875` even when raw `p = 0.03125`).

| Comparator | Fresh Target W2 diff [95% CI] | W2 raw p | W2 Holm p | Continuity Target W1 diff [95% CI] | W1 raw p | Fresh Broad W2 diff [95% CI] |
|---|---|---:|---:|---|---:|---|
| `token_proportional` | -0.38600 [-0.39533, -0.37667] | 0.03125 | 0.21875 | -0.41019 [-0.42396, -0.39642] | 0.03125 | +0.24186 [+0.23117, +0.25254] |
| `zipmix_static` | -0.37552 [-0.38085, -0.37020] | 0.03125 | 0.21875 | -0.39468 [-0.40578, -0.38357] | 0.03125 | +0.23967 [+0.22956, +0.24978] |
| `shuffled_domain_bin` | -0.44217 [-0.59536, -0.28898] | 0.03125 | 0.21875 | -0.45713 [-0.61597, -0.29829] | 0.03125 | +0.22327 [+0.18356, +0.26298] |
| `within_domain_conditional` | -0.35525 [-0.36330, -0.34720] | 0.03125 | 0.21875 | -0.37161 [-0.38161, -0.36161] | 0.03125 | +0.24055 [+0.23322, +0.24788] |
| `doremi` | -0.46005 [-0.49660, -0.42350] | 0.03125 | 0.21875 | -0.49298 [-0.52511, -0.46084] | 0.03125 | +0.25935 [+0.24359, +0.27512] |
| `domain_matched_zipmix` | -0.00130 [-0.00825, +0.00566] | 0.6875 | 1 | +0.00490 [-0.00705, +0.01685] | 0.21875 | +0.00674 [+0.00271, +0.01076] |
| `doge` | -0.00042 [-0.01807, +0.01722] | 1 | 1 | +0.00609 [-0.01256, +0.02475] | 0.21875 | +0.27588 [+0.26263, +0.28913] |

## Fixed-exposure within-stratum test (`within_domain_conditional` minus `token_proportional`)

Identical `(domain, bin)` cell marginals (`14.83%` PubMed, `0.0000` max cell mass discrepancy); varies only the `4x` rank tilt within each cell:
- `fresh_target` (`6/6`): **`-0.03075 [-0.04192, -0.01958]`** nats/token, `raw p-val=0.03125` (6/6 seeds favor `within_domain_conditional`).
- `target` (`6/6`): **`-0.03858 [-0.04647, -0.03069]`** nats/token, `raw p-val=0.03125` (6/6 seeds favor `within_domain_conditional`).
- `fresh_broad` (`6/6`): `+0.00131 [-0.00497, +0.00759]` nats/token, `raw p-val=0.6875`.
- `broad` (`6/6`): `+0.00302 [-0.00486, +0.01090]` nats/token, `raw p-val=0.6875`.

## Verification, cost, and artifacts

- Executed on Apple Silicon MPS (`fp32`) via [`config_mps_fp32.json`](config_mps_fp32.json); `17 passed` in [`test_train.py`](test_train.py); original [`config.json`](config.json) preserved untouched.
- Total wall time across all 48 invocations: `12,410.76s` (`206.85 min`), stage wall `12,341.28s` (`205.69 min`).
- Audited compact receipts (regenerated cleanly from committed files alone via `analyze.py --output-dir results/measured`): [`results/measured/analysis.md`](results/measured/analysis.md), [`results/measured/analysis.json`](results/measured/analysis.json), [`results/measured/manifest.json`](results/measured/manifest.json), ![Paired effects v2](results/measured/paired_effects_v2.png) ([PDF](results/measured/paired_effects_v2.pdf)).

**TLDR-end:** [zip-mix: exp04 expt_v2] All 48/48 cells completed cleanly: `zipmix_domain_bin` (4.81711 fresh target NLL) matches compact DoGE (4.81753, p=1.0) and beats static/shuffled/DoReMi across all 6 seeds (-0.376 to -0.460 nats, raw p=0.03125), but adds nothing over domain-matched sampling (-0.00130, p=0.6875) while regressing +0.276 nats on broad retention; separately, fixed-exposure `within_domain_conditional` wins all 6/6 seeds over `token_proportional` (-0.03075 fresh / -0.03858 continuity, p=0.03125) with no broad regression.
