# Confirmatory Replication Analysis (confirmatory_within_stratum_replication_v3)

- **Harness & architecture:** custom PyTorch train.py on NVIDIA A100-SXM4-80GB (cuda, bf16); CausalLM d_model=256, n_layers=4, n_heads=4, d_ff=1024
- **Denominator status:** `48/48` runs complete (`failed=0`, `interrupted=0`, `running=0`, `pending=0`, `recovered=0`).
- **Primary gate verdict (`within_domain_conditional` minus `token_proportional` on `fresh_target`, `m=1`):** **`SUPPORTED`** — 12/12 paired seeds complete (full matrix complete); fresh_target mean=-0.03718 <= -0.015, 20k-seed-boot CI95=[-0.04340, -0.03060] < 0, sign-test p=0.00048828 < 0.05, fresh_broad mean=+0.00189 <= +0.010
- **Inference:** 20,000-draw paired-seed percentile bootstrap 95% CI (resampling unit = training seed) and two-sided exact binomial sign test; lower NLL is better.

## Primary Confirmatory Contrast (`within_domain_conditional` minus `token_proportional`)

| Split (file, blocks) | Paired seeds | Mean diff [20k seed-boot 95% CI] | Student-t 95% CI | Neg/Pos/Tie | Sign-test p | 20k sign-flip p |
|---|---:|---|---|---:|---:|---:|
| `target (eval.npz, n=128 blocks)` | 12/12 | -0.04409 [-0.05062, -0.03740] | [-0.05184, -0.03634] | 12/0/0 | 0.00048828 | 0.00064997 |
| `broad (eval.npz, n=512 blocks)` | 12/12 | 0.00163 [-0.00498, 0.00855] | [-0.00641, 0.00968] | 5/7/0 | 0.77441 | 0.65942 |
| `fresh_target (eval_window2.npz, n=122 blocks)` | 12/12 | -0.03718 [-0.04340, -0.03060] | [-0.04474, -0.02962] | 12/0/0 | 0.00048828 | 0.00044998 |
| `fresh_broad (eval_window2.npz, n=508 blocks)` | 12/12 | 0.00189 [-0.00297, 0.00701] | [-0.00396, 0.00774] | 5/7/0 | 0.77441 | 0.49303 |

## Per-Method Held-Out NLL (20,000-draw seed-bootstrap 95% CI) and Pool Repeat Counts

| Method | Complete seeds | Fresh Target W2 NLL | Fresh Broad W2 NLL | Continuity Target W1 NLL | Unique pool seen | Mean repeats (seen) |
|---|---:|---|---|---|---:|---:|
| `token_proportional` | 12/12 | 5.21461 [5.21001, 5.21924] | 4.92417 [4.91978, 4.92879] | 5.18549 [5.17903, 5.19233] | 47.03% | 1.351x |
| `within_domain_conditional` | 12/12 | 5.17742 [5.17251, 5.18185] | 4.92606 [4.92088, 4.93171] | 5.14140 [5.13657, 5.14624] | 45.44% | 1.398x |
| `domain_matched_zipmix` | 12/12 | 4.82451 [4.81965, 4.82937] | 5.16231 [5.15833, 5.16600] | 4.77418 [4.77024, 4.77812] | 42.29% | 1.503x |
| `zipmix_domain_bin` | 12/12 | 4.82415 [4.81786, 4.83110] | 5.15995 [5.15408, 5.16555] | 4.77209 [4.76604, 4.77874] | 42.24% | 1.505x |

## Reference Contrasts (descriptive, outside primary `m=1` gate)

| Contrast (candidate minus baseline) | Split | Paired seeds | Mean diff [20k seed-boot 95% CI] | Sign-test p |
|---|---|---:|---|---:|
| `zipmix_domain_bin_minus_domain_matched_zipmix` | `fresh_target` | 12/12 | -0.00036 [-0.00434, 0.00403] | 0.77441 |
| `zipmix_domain_bin_minus_domain_matched_zipmix` | `fresh_broad` | 12/12 | -0.00237 [-0.00688, 0.00221] | 0.77441 |
| `zipmix_domain_bin_minus_domain_matched_zipmix` | `target` | 12/12 | -0.00209 [-0.00759, 0.00349] | 0.77441 |
| `zipmix_domain_bin_minus_token_proportional` | `fresh_target` | 12/12 | -0.39045 [-0.39812, -0.38304] | 0.00048828 |
| `zipmix_domain_bin_minus_token_proportional` | `fresh_broad` | 12/12 | 0.23578 [0.22915, 0.24190] | 0.00048828 |
| `zipmix_domain_bin_minus_token_proportional` | `target` | 12/12 | -0.41340 [-0.42160, -0.40557] | 0.00048828 |
| `domain_matched_zipmix_minus_token_proportional` | `fresh_target` | 12/12 | -0.39009 [-0.39692, -0.38308] | 0.00048828 |
| `domain_matched_zipmix_minus_token_proportional` | `fresh_broad` | 12/12 | 0.23815 [0.23263, 0.24369] | 0.00048828 |
| `domain_matched_zipmix_minus_token_proportional` | `target` | 12/12 | -0.41131 [-0.41761, -0.40489] | 0.00048828 |

**TLDR-end:** [zip-mix: confirmatory_within_stratum_replication_v3] Primary contrast `within_domain_conditional` minus `token_proportional` verdict is `SUPPORTED` (48/48 runs complete).
