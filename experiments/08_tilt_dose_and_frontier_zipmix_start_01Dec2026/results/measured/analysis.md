# Experiment 08 — Dose-Response and Target-vs-Broad Frontier Analysis

- **Harness & architecture:** custom PyTorch train.py on NVIDIA A100-SXM4-80GB (cuda, bf16); CausalLM d_model=256, n_layers=4
- **Denominator status:** `96/96` runs complete (`failed=0`, `interrupted=0`, `running=0`, `pending=0`, `recovered=0`).
- **Primary headline gate (`within_domain_conditional` minus `tilt_4x_shuffled` on `fresh_target`, `m=1`):** **`SUPPORTED`** — 8/8 paired seeds complete (full matrix complete); fresh_target mean=-0.03879 <= -0.015, 20k-seed-boot CI95=[-0.04205, -0.03524] < 0, sign-test p=0.0078125 < 0.05, fresh_broad mean=+0.00439 <= +0.010
- **Sub-Gate Q8a (within-stratum dose-response, `m=5` Holm):** **`SUPPORTED`** — 48/48 Q8a runs complete; within_domain_conditional - tilt_4x_shuffled = -0.03879 (Holm p=0.039062) and >=1 tilt dose beats token_proportional at Holm p<0.05 without broad regression
- **Sub-Gate Q8b (target-vs-broad frontier):** **`SUPPORTED`** — 56/56 Q8b runs complete; mix_db_050_tilt4x retains 65.2% target gain with 28.1% of broad regression (+0.06548 nats), and midpoint strictly beats linear chord

## Per-Variant Held-Out NLL (`fresh_target` & `fresh_broad`, 20,000-draw seed-bootstrap 95% CI)

| Variant | Complete seeds | `fresh_target` NLL [20k boot 95% CI] | `fresh_broad` NLL [20k boot 95% CI] | Diff vs `token_proportional` (`fresh_target`) | Diff vs `doge` (`fresh_broad`) |
|---|---:|---|---|---|---|
| `token_proportional` | 8/8 | 5.21221 [5.20520, 5.21754] | 4.92347 [4.91737, 4.92862] | anchor (`0`) | 0.03701 [0.02829, 0.04581] |
| `tilt_2x` | 8/8 | 5.19234 [5.18548, 5.19888] | 4.92132 [4.91698, 4.92473] | -0.01987 [-0.02804, -0.01327] | 0.03485 [0.02714, 0.04245] |
| `within_domain_conditional` | 8/8 | 5.17541 [5.17242, 5.17853] | 4.92849 [4.92239, 4.93351] | -0.03680 [-0.04180, -0.03121] | 0.04203 [0.03282, 0.05087] |
| `tilt_8x` | 8/8 | 5.16523 [5.15925, 5.17049] | 4.93087 [4.92278, 4.93715] | -0.04698 [-0.05056, -0.04313] | 0.04440 [0.03453, 0.05334] |
| `tilt_16x` | 8/8 | 5.15199 [5.14636, 5.15702] | 4.93839 [4.93542, 4.94175] | -0.06022 [-0.07023, -0.05019] | 0.05192 [0.04507, 0.05848] |
| `tilt_4x_shuffled` | 8/8 | 5.21420 [5.20974, 5.21790] | 4.92411 [4.91708, 4.92991] | 0.00199 [-0.00223, 0.00597] | 0.03764 [0.02776, 0.04700] |
| `mix_db_025` | 8/8 | 5.08124 [5.07662, 5.08518] | 4.94549 [4.94118, 4.94913] | -0.13097 [-0.13509, -0.12726] | 0.05902 [0.05176, 0.06603] |
| `mix_db_050` | 8/8 | 4.98400 [4.97861, 4.98944] | 4.98804 [4.98038, 4.99487] | -0.22821 [-0.23544, -0.22086] | 0.10158 [0.09360, 0.10748] |
| `mix_db_075` | 8/8 | 4.90240 [4.89650, 4.90908] | 5.04626 [5.04034, 5.05231] | -0.30981 [-0.31664, -0.30285] | 0.15980 [0.15208, 0.16831] |
| `zipmix_domain_bin` | 8/8 | 4.82466 [4.81969, 4.83054] | 5.15629 [5.14782, 5.16168] | -0.38755 [-0.39427, -0.38082] | 0.26982 [0.25930, 0.27783] |
| `mix_db_050_tilt4x` | 8/8 | 4.95964 [4.95412, 4.96518] | 4.98895 [4.98226, 4.99481] | -0.25257 [-0.25798, -0.24715] | 0.10249 [0.09329, 0.11093] |
| `doge` | 8/8 | 4.82738 [4.81856, 4.83505] | 4.88646 [4.88106, 4.89154] | -0.38483 [-0.39185, -0.37817] | anchor (`0`) |

## Q8a Primary Contrast Family (`fresh_target`, `m=5` Holm-adjusted)

| Contrast (candidate minus baseline) | Paired seeds | Target diff [20k boot 95% CI] | Sign-test p | Holm p | Broad diff [20k boot 95% CI] |
|---|---:|---|---:|---:|---|
| `tilt_2x_minus_token_proportional` | 8/8 | -0.01987 [-0.02798, -0.01330] | 0.0078125 | 0.039062 | -0.00216 [-0.00540, 0.00098] |
| `within_domain_conditional_minus_token_proportional` | 8/8 | -0.03680 [-0.04176, -0.03143] | 0.0078125 | 0.039062 | 0.00502 [0.00035, 0.00941] |
| `tilt_8x_minus_token_proportional` | 8/8 | -0.04698 [-0.05056, -0.04333] | 0.0078125 | 0.039062 | 0.00739 [0.00253, 0.01122] |
| `tilt_16x_minus_token_proportional` | 8/8 | -0.06022 [-0.07010, -0.05029] | 0.0078125 | 0.039062 | 0.01491 [0.00853, 0.02120] |
| `within_domain_conditional_minus_tilt_4x_shuffled` | 8/8 | -0.03879 [-0.04205, -0.03524] | 0.0078125 | 0.039062 | 0.00439 [0.00114, 0.00782] |

## Q8b Frontier vs Compact `doge` (`m=6` Holm-adjusted, `fresh_target` & `fresh_broad`)

| Frontier variant (minus `doge`) | Paired seeds | Target diff [20k boot 95% CI] | Target Holm p | Broad diff [20k boot 95% CI] | Broad Holm p |
|---|---:|---|---:|---|---:|
| `token_proportional minus doge` | 8/8 | 0.38483 [0.37822, 0.39193] | 0.046875 | 0.03701 [0.02829, 0.04581] | 0.046875 |
| `mix_db_025 minus doge` | 8/8 | 0.25386 [0.24614, 0.26042] | 0.046875 | 0.05902 [0.05176, 0.06603] | 0.046875 |
| `mix_db_050 minus doge` | 8/8 | 0.15662 [0.14700, 0.16623] | 0.046875 | 0.10158 [0.09360, 0.10748] | 0.046875 |
| `mix_db_075 minus doge` | 8/8 | 0.07502 [0.06496, 0.08400] | 0.046875 | 0.15980 [0.15208, 0.16831] | 0.046875 |
| `zipmix_domain_bin minus doge` | 8/8 | -0.00272 [-0.01184, 0.00584] | 1 | 0.26982 [0.25930, 0.27783] | 0.046875 |
| `mix_db_050_tilt4x minus doge` | 8/8 | 0.13226 [0.12340, 0.14057] | 0.046875 | 0.10249 [0.09329, 0.11093] | 0.046875 |

**TLDR-end:** [zip-mix: exp08 dose-response & frontier] Primary=`SUPPORTED`, Q8a=`SUPPORTED`, Q8b=`SUPPORTED` (96/96 runs complete).
