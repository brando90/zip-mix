# Experiment 22 Results: Powered Native-Tokenized Qwen2.5-0.5B Continual Pretraining (`12-28-2026`)

**Status: 100% COMPLETE (`15/15` CPT runs + `base_unmodified`, `0` failed, `0.0%` within-run chunk repetition, `59,998,208` exact native Qwen2.5 tokens/run).**
- **Hardware & Environment:** Completed on `mercury2` 16 GB RTX A4000 GPUs (`--micro-batch 4 --grad-accum 8`, exact effective batch size `32` parity with Sherlock; Sherlock job `57224970` failed on `datasets 2.14.4` glob bug and was superseded). Final 3 `seed 311` arms ran offline under `transformers==4.51.3` after verifying bit-for-bit `0.000000` NLL parity against `base_unmodified/heldout_nll.npz`.
- **Receipts:** [`results/analysis.json`](results/analysis.json), [`results/qwen_pool_manifest.json`](results/qwen_pool_manifest.json), [`PREREG.md`](PREREG.md), [`test_exp22.py`](test_exp22.py) (`2/2` pytest pass).

## 1. Headline Verdict (`Qwen/Qwen2.5-0.5B`, `60.00M` Exact Native Qwen2.5 Tokens/Run, `3` Fresh Seeds `310–312`, `5,261` Downstream Items)

1. **Massive NLL positive control (`P0`: `100%` PubMed vs `20%` PubMed):**
   - `token_proportional` (20% PubMed / 80% broad) reduces PubMed NLL from `2.3906 → 2.2876` (`-0.1030`) and broad NLL from `2.3716 → 2.2090` (`-0.1626`), lifting biomedical macro accuracy from `40.00% → 40.74%` (`+0.74` pp: MMLU-Biomedical `+1.41` pp, MedMCQA `+0.73` pp, PubMedQA `+0.07` pp).
   - `target_only_flat` (100% PubMed) lowers PubMed NLL by a further **`-0.02992` nats/token** vs `token_proportional` (two-way 95% CI `[-0.03104, -0.02882]`) at a heavy broad-NLL forgetting cost (`+0.18620` nats/token, `2.3952` vs `2.2090`), yet **does not further improve zero-shot biomedical MCQ accuracy** (`40.27%` vs `40.74%`, pooled `-0.46` pp `[-1.26, +0.33]`), showing that raw-text continual pretraining saturates zero-shot MCQ gains at `20%` target mix while `100%` PubMed induces format/general-distribution shift.
2. **Zero practical advantage for compression within the `100%` PubMed regime (`P1`, `P2`, `P3a–c`):**
   - On PubMed NLL, all three $4\times$ within-domain tilts sit within **`< 0.0007` nats/token** of `target_only_flat` (`40×` smaller than `P0 = -0.02992`): `P2` (`gzip − dsir`) = `-0.00049` (`[-0.00096, -0.00002]`), `P1` (`gzip − tfidf_max`) = `-0.00071` (`[-0.00118, -0.00024]`), `P3b` (`gzip − flat`) = `-0.00065`.
   - On **biomedical MCQ accuracy (`3,089` items)**, **`target_only_gzip_max_tilt4x` (`39.47%`) ranks LAST of all 5 arms** (`-0.79` pp vs `target_only_flat` `[-1.83, +0.06]`; `-0.35` pp vs `dsir` `[-1.01, +0.32]`; `-0.33` pp vs `tfidf_max` `[-1.04, +0.31]`), while **collision-free DSIR (`39.82%`) and TF-IDF max (`39.81%`) both numerically edge out gzip at `830×` and `210×` lower CPU core-second scoring cost** (`6.08s` / `23.99s` vs `5,043.6` core-s on `294,420` native Qwen PubMed chunks).
   - On **general retention (`2,172` items: ARC-Challenge + HellaSwag)**, all scorer contrasts straddle zero within `±0.3` pp.

## 2. Arm Means (`3` Fresh Seeds `310–312`, `1,024` Target / `1,913` Broad Native Qwen Blocks; Accuracy in %, ↑ Better; NLL in nats/token, ↓ Better)

| Arm (`59,998,208` exact native Qwen2.5 tokens, `0.0%` rep.) | Tgt NLL | Brd NLL | PubMedQA | MedMCQA | MMLU-Bio | **Bio Macro** | ARC-C | HellaSwag | **Gen Macro** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_unmodified` (0 steps) | 2.3906 | 2.3716 | 58.10 | 29.40 | 32.51 | 40.00 | 31.83 | 43.90 | 37.86 |
| `token_proportional` (20% PM / 80% brd) | 2.2876 | **2.2090** | **58.17** | **30.13** | **33.91** | **40.74** | 31.11 | 44.50 | 37.81 |
| `target_only_flat` (100% PM, flat) | 2.2577 | 2.3952 | 58.00 | 29.10 | 33.70 | 40.27 | **31.29** | 44.77 | **38.03** |
| `target_only_gzip_max_tilt4x` (100% PM) | **2.2570** | 2.3958 | 56.23 | 29.13 | 33.06 | 39.47 | 31.06 | **44.83** | 37.95 |
| `target_only_tfidf_max_tilt4x` (100% PM) | 2.2577 | 2.3960 | 56.87 | 29.23 | 33.33 | 39.81 | 30.69 | 44.67 | 37.68 |
| `target_only_dsir_tilt4x` (100% PM) | 2.2575 | 2.3958 | 56.97 | 29.03 | 33.46 | 39.82 | 30.97 | 44.50 | 37.74 |

## 3. Pre-Registered Contrasts (`P0–P3c`, `A − B`; NLL Negative Favors A; Pooled Accuracy pp Positive Favors A; Two-Way 95% CIs)

| ID | Contrast (`A − B`) | Tgt NLL Δ (95% CI) | Brd NLL Δ | Bio Pooled Δ pp (95% CI) | Gen Pooled Δ pp (95% CI) |
|---|---|---:|---:|---:|---:|
| `P0` | `target_only_flat − tokprop` | **−0.02992** `[−0.03104, −0.02882]` | +0.18620 | −0.46 `[−1.26, +0.33]` | +0.21 `[−0.81, +1.26]` |
| `P1` | `gzip_max − tfidf_max` | −0.00071 `[−0.00118, −0.00024]` | −0.00017 | −0.33 `[−1.04, +0.31]` | +0.28 `[−0.32, +0.84]` |
| `P2` | `gzip_max − dsir` | −0.00049 `[−0.00096, −0.00002]` | +0.00003 | −0.35 `[−1.01, +0.32]` | +0.20 `[−0.41, +0.86]` |
| `P3a` | `tfidf_max − flat` | +0.00005 `[−0.00040, +0.00051]` | +0.00082 | −0.45 `[−1.08, +0.13]` | −0.37 `[−1.01, +0.28]` |
| `P3b` | `gzip_max − flat` | −0.00065 `[−0.00113, −0.00017]` | +0.00064 | −0.79 `[−1.83, +0.06]` | −0.09 `[−0.58, +0.40]` |
| `P3c` | `dsir − flat` | −0.00016 `[−0.00065, +0.00033]` | +0.00062 | −0.44 `[−1.13, +0.23]` | −0.29 `[−1.00, +0.35]` |

## 4. Clean Within-Seed Single-Environment Seed-311 Resolution (`12-28-2026` / `12-29-2026` Harvest; [`results/analysis_clean_seed311.json`](results/analysis_clean_seed311.json))

In the initial receipt ([`results/analysis.json`](results/analysis.json), preserved unchanged), Seed 311's `token_proportional` and `target_only_flat` arms ran under `transformers==5.27.1` while its three tilted arms ran offline under `transformers==4.51.3`. To eliminate that mid-seed `transformers` switch completely, all **5 arms + `base_unmodified` for Seed 311** were rerun inside one uniform pinned offline environment (`torch==2.6.0+cu124`, `transformers==4.51.3`, `datasets==3.6.0`, `--micro-batch 4 --grad-accum 8`) on `mercury2` GPU 4, so every within-seed paired contrast $D_s = Y_{A,s} - Y_{B,s}$ across `s in {310, 311, 312}` (`15/15` runs) is strictly single-environment paired:

| Arm (Clean-Paired `15/15` Runs) | Tgt NLL | Brd NLL | PubMedQA | MedMCQA | MMLU-Bio | **Bio Macro (%)** | ARC-C | HellaSwag | **Gen Macro (%)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_unmodified` (`tf 4.51.3`) | 2.3906 | 2.3716 | 58.70 | 29.40 | 32.42 | 40.17 | 31.83 | 43.80 | 37.81 |
| `token_proportional` (`20%` PM) | 2.2876 | **2.2090** | **58.17** | **30.23** | **33.76** | **40.72** | **31.23** | 44.37 | 37.80 |
| `target_only_flat` (`100%` PM) | 2.2577 | 2.3952 | 57.83 | 29.23 | 33.49 | 40.18 | 31.17 | 44.67 | **37.92** |
| `target_only_gzip_max_tilt4x` | **2.2570** | 2.3958 | 56.37 | 29.20 | 33.15 | 39.57 | 31.00 | **44.83** | **37.92** |
| `target_only_tfidf_max_tilt4x` | 2.2577 | 2.3960 | 56.63 | 29.23 | 33.36 | 39.74 | 30.75 | 44.67 | 37.71 |
| `target_only_dsir_tilt4x` | 2.2575 | 2.3957 | 56.93 | 28.97 | 33.39 | 39.76 | 30.92 | 44.57 | 37.74 |

| ID | Clean-Paired Contrast (`A − B`) | Tgt NLL Δ (Paired $t_2$ 95% CI) | Brd NLL Δ | Bio Macro Δ pp (Paired $t_2$ / Two-Way 95% CI) | Gen Macro Δ pp (Paired $t_2$ 95% CI) |
|---|---|---:|---:|---:|---:|
| `P0` | `target_only_flat − tokprop` | **−0.02994** `[−0.03099, −0.02888]` | +0.18613 | −0.54 `[−0.65, −0.42]` / `[−1.34, +0.26]` | +0.12 `[−1.04, +1.28]` |
| `P1` | `gzip_max − tfidf_max` | −0.00073 `[−0.00125, −0.00020]` | −0.00020 | −0.17 `[−0.80, +0.46]` / `[−0.71, +0.34]` | +0.21 `[−0.91, +1.33]` |
| `P2` | `gzip_max − dsir` | −0.00048 `[−0.00113, +0.00016]` | +0.00009 | −0.19 `[−1.06, +0.68]` / `[−0.76, +0.38]` | +0.18 `[−1.07, +1.42]` |
| `P3a` | `tfidf_max − flat` | +0.00003 `[−0.00029, +0.00035]` | +0.00087 | −0.44 `[−1.30, +0.41]` / `[−1.03, +0.13]` | −0.21 `[−1.83, +1.40]` |
| `P3b` | `gzip_max − flat` | −0.00070 `[−0.00091, −0.00048]` | +0.00067 | −0.61 `[−2.01, +0.79]` / `[−1.41, +0.07]` | −0.00 `[−0.55, +0.55]` |
| `P3c` | `dsir − flat` | −0.00021 `[−0.00078, +0.00035]` | +0.00058 | −0.42 `[−1.58, +0.74]` / `[−1.10, +0.25]` | −0.18 `[−1.55, +1.19]` |

Removing the mid-seed `transformers` switch tightens `P3b` (`-0.79 → -0.61` pp) and `P1`/`P2` (`-0.34 → -0.17/-0.19` pp) while confirming every finding: `P0` lowers target NLL by `-0.02994` nats/token yet decreases biomedical macro MCQ by `-0.54` pp (`t_2 [-0.65, -0.42]`, two-way `[-1.34, +0.26]`), within-domain tilts shift NLL by `<= 0.00073` nats/token, and all scorer MCQ differences straddle zero (`gzip_max` still ranking 5th of 5 arms on Bio Macro at `39.57%`).

**TLDR-end:** [zip-mix: Exp 22 native Qwen2.5-0.5B CPT positive control] Completed clean single-environment within-seed-paired `15/15` runs + `base_unmodified` (`60.00M` exact native Qwen tokens): `100%` vs `20%` PubMed cuts target NLL by `-0.02994` nats/token while lowering Biomedical Macro MCQ by `-0.54` pp (`t_2 [-0.65, -0.42]`, two-way `[-1.34, +0.26]`), and within-domain tilts yield null MCQ differences (`P1 -0.17`, `P2 -0.19`, `P3b -0.61` pp) at `830×` higher core-second cost for gzip.
