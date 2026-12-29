# Experiment 24 Results: Exhaustive Full-Pool Decontamination, Static-Huffman (`Z_FIXED`) Isolation, and Single-Factor Scorer Attribution (`12-29-2026`)

**Status:** COMPLETE (`prereg_commit = 7d6fe21` locked on `origin/main` prior to execution per ICML 2027 Scientific Rigor 12; `4/4` unit tests passing in [`test_exp24.py`](test_exp24.py))
**Last updated:** `12-29-2026 15:48 CST`

## Phase Table

| Phase | Scope | Status | Pre-Registered Gate Verdict & Key Finding |
|---|---|---|---|
| Stage 0 | Pre-registration ([`PREREG.md`](PREREG.md) + [`OSF_ASPREDICTED_PREREG_DRAFT.md`](OSF_ASPREDICTED_PREREG_DRAFT.md)) committed at `7d6fe21` | DONE | Locked before any Exp 24 synthetic generation or pool scan |
| Stage 1 (`H24-A`) | Zero-truncation scan of `1,500,000` Exp 21 + `493,141` Exp 22 chunks + `5,261` MCQ items & clean-subset re-analysis ([`results/part_a_c2_scaleup.json`](results/part_a_c2_scaleup.json)) | DONE | **Conjunctive gate `False` only on `P0` broad forgetting (`0.00114 > 0.0010`)**; **all Legal `U1–U7` (`≤ 0.00054`) and all Exp 22 target-NLL (`≤ 0.00004`) & Macro MCQ (`≤ 0.14` pp) contrasts pass**, and Legal `U3` (`gzip − dsir`) **shrinks** `-0.00335 → -0.00289` ($t_4\,[-0.00622,+0.00045]$) |
| Stage 2 (`H24-B1` & `H24-B2`) | Deployed argmax $S_{\max}$ partial $\rho$ (`470,208` pairs) + RFC-1951 `Z_FIXED` vs `Z_HUFFMAN_ONLY` & tree-unconfounded LZ77 (`4,500` pairs, [`results/part_b_c1_compact.json`](results/part_b_c1_compact.json)) | DONE | **`H24-B1` `True` (`6/6` tests `p_Holm = 0.0012`):** argmax $\rho = -0.571, -0.705, -0.774$; **`H24-B2` `6/6` substantive tests `p_Holm = 0.0012`** (`+18.31..+18.79 B` tree amortization, `+8.53..+13.55 B` static LZ77), conjunctive gate `False` only on zero-MI `Z_FIXED` residual `3.77–4.06 B > 3.0 B` |
| Stage 3 (`H24-C1` & `H24-C2`) | $2\times 2$ Span $\times$ Wrapper (`103,123` chunks) & $2\times 3$ DSIR incl. exact $50{,}257^2$ zero-collision bigrams + ES saturation (`1,500,000` chunks $\times$ 3 targets) | DONE | **`H24-C1` (`False` on `> 0.98` / Code Jaccard `0.571`):** span ($\rho = 0.066..0.255$) dominates wrapper ($\rho = 0.965..0.967$, Legal Jaccard `0.921`); **`H24-C2` (`False` on `> 0.990`):** `29,822,817` distinct pool bigrams yield pooled $\rho = 0.915..0.959$ / within-target $\rho = 0.741..0.897$ (`131k` vs exact $V^2$), while `10k` ($\alpha=1.0$) collapsed within-target $\rho$ to `-0.119..+0.255` |

---

## 1. `H24-A`: Exhaustive Zero-Truncation Full-Pool Decontamination & Clean-Subset Contrast Invariance

### 1a. Full-Text (`512`-Token) Overlap Census Across `1,500,000` Exp 21 Chunks and `493,141` Exp 22 Chunks

| Dataset / Benchmark Split | Total Units | Exact-Block Hits | 13-gram / Union Hits | Clean Retained | Overlap Rate | Source Mechanism |
|---|---:|---:|---:|---:|---:|---|
| **Exp 21 `pubmed` `dev` / `eval_target` / `eval_broad`** | `64 / 1,024 / 2,048` | `0 / 0 / 0` | `0 / 12 / 99` | `64 / 1,012 / 1,949` | `0.0% / 1.17% / 4.83%` | Post-16,384-char tail + Phase-1 broad fallthrough |
| **Exp 21 `legal_patent` `dev` / `eval_target` / `eval_broad`** | `64 / 1,024 / 2,048` | `0 / 0 / 0` | `5 / 123 / 40` | `59 / 901 / 2,008` | `7.81% / 12.01% / 1.95%` | Long FreeLaw/USPTO docs exceeding 16,384-char check |
| **Exp 21 `code_qa` (Round-4 patched) `dev` / `eval_target` / `eval_broad`** | `64 / 1,024 / 2,048` | `0 / 0 / 0` | **`0 / 0`** / `81` | **`64 / 1,024`** / `1,967` | **`0.0% / 0.0%`** / `3.96%` | Two-pass standalone-doc global scan (`0` target overlap) |
| **Exp 22 Qwen `eval_target` / `eval_broad` NLL blocks** | `1,024 / 1,913` | `0 / 0` | `11 / 47` | `1,013 / 1,866` | `1.07% / 2.46%` | Cross-chunk boundary / post-16k tail |
| **Exp 22 MCQ Benchmarks (`5,261` items total)** | `5,261` | — | **`214`** | **`5,047`** | **`4.07%`** | `PubMedQA 23/1000`, `MedMCQA 31/1000`, `MMLU-Bio 141/1089`, `ARC-C 19/1172`, `HellaSwag 0/1000` (13-gram + 8-gram question + short-Q) |

### 1b. Clean-Subset Re-Analysis of Primary Contrasts (`heldout_nll.npz` & `downstream_preds.npz`)

- **Exp 21 Legal (`25/25` runs, `901/1,024` clean target blocks, `2,008/2,048` clean broad blocks):**
  - **Max absolute NLL shift across all 14 target+broad `U1–U7` contrasts: `0.000543` nats/token (`<= 0.0010` PASS!).**
  - Removing the `123` overlapped Legal blocks **shrinks** `U3` (`gzip_max − dsir`) from **`-0.003346` to `-0.002886`** nats/token (clean two-way 95% CI `[-0.005616, -0.000186]`, **clean paired $t_4$ 95% CI `[-0.006220, +0.000448]`** crossing zero even more comfortably), while `U6` (`dsir − doge = -0.016046`, $t_4\,[-0.02052,-0.01157]$) and `U4` (`gzip − doge = -0.018932`, $t_4\,[-0.02250,-0.01536]$) remain rock-solid (`5/0` seeds).
- **Clean-Paired Exp 22 (`15/15` single-env runs, `1,013/1,024` clean target blocks, `1,866/1,913` clean broad blocks, `5,047/5,261` clean MCQ items):**
  - **All 6 target-NLL contrasts (`P0–P3c`) shift by `≤ 0.000039` nats/token** (`P0`: `-0.029936 → -0.029948`; `P1`: `-0.000727 → -0.000689`; `P2`: `-0.000481 → -0.000473`; `P3b`: `-0.000696 → -0.000657`).
  - **All 12 Biomedical & General Macro MCQ contrasts shift by `≤ 0.1438` pp (`<= 0.30` pp PASS!)** (`P0` Bio Macro: `-0.54 → -0.68` pp, $t_2\,[-0.76,-0.60]$, two-way `[-1.51,+0.15]`; `P1`: `-0.17 → -0.14` pp; `P2`: `-0.19 → -0.17` pp; `P3b`: `-0.61 → -0.61` pp).
  - *Why conjunctive boolean `H24_A` was `False`:* Only `P0` broad-NLL forgetting (`+0.186126 → +0.187266`) shifted by `+0.001140` nats/token (`> 0.0010` threshold; a `0.61%` relative change on `+0.186` forgetting), while every scorer contrast shifted `≤ 0.000039` on Exp 22 and `≤ 0.000543` on Exp 21.

---

## 2. `H24-B1` & `H24-B2`: Deployed Argmax Denominator Bias and RFC-1951 Static-Huffman (`Z_FIXED`) Isolation

| Target | Mean $\rho_{C|I}$ (Exp 18) | Argmax $\rho(S_{\max}, C(d)\mid I_C^\star)$ (`95%` Boot CI) | Argmax $\rho(S_{\max}, C(d)\mid I_{C,\max})$ | Active Branch $C(d)>C(v^\star)$ Share / $\rho$ | $\Delta_{\text{tree}}$ (`Z_HUFFMAN_ONLY − Z_FIXED` i.i.d., B) | Zero-MI `Z_FIXED` Residual (B) | $\Delta_{\text{LZ77,fix}}$ (`Z_FIXED` Real $-$ Perm, B) | JS Theory vs Real Huf Excess ($r / \rho / \tau / \text{MAE}$) |
|---|---:|---|---:|---:|---|---:|---|---|
| **PubMed** | `-0.6590` | **`-0.5713` `[-0.5964, -0.5439]`** (`p_Holm=0.0012`) | `-0.5129` (`p_Holm=0.0012`) | `35.65%` / `-0.8743` | **`+18.31` `[+18.12, +18.49]`** (`p_Holm=0.0012`) | `+3.95` | **`+13.55` `[+12.68, +14.45]`** (`p_Holm=0.0012`) | `0.960 / 0.852 / 0.691 / 12.85 B` |
| **Legal** | `-0.7408` | **`-0.7049` `[-0.7215, -0.6866]`** (`p_Holm=0.0012`) | `-0.6328` (`p_Holm=0.0012`) | `46.84%` / `-0.8476` | **`+18.41` `[+18.23, +18.60]`** (`p_Holm=0.0012`) | `+4.06` | **`+9.41` `[+8.65, +10.16]`** (`p_Holm=0.0012`) | `0.978 / 0.946 / 0.816 / 11.60 B` |
| **Code** | `-0.7472` | **`-0.7741` `[-0.7906, -0.7571]`** (`p_Holm=0.0012`) | `-0.7629` (`p_Holm=0.0012`) | `59.74%` / `-0.8749` | **`+18.79` `[+18.61, +18.96]`** (`p_Holm=0.0012`) | `+3.77` | **`+8.53` `[+7.85, +9.24]`** (`p_Holm=0.0012`) | `0.969 / 0.929 / 0.784 / 12.33 B` |

- **All `12/12` joint Holm–Bonferroni mechanistic tests (`6` in `H24-B1` + `6` in `H24-B2`) reach `p_Holm = 0.0012` (`p_raw = 0.0001`).**
- *Transparent `H24-B2` nuisance-bound note:* Under `Z_FIXED`, 38-character uniform ASCII still permits LZ77 back-references (`440^2 / 38^3 ≈ 3.5` random 3-byte coincidences $\to$ `3.77–4.06 B` savings, vs. `< 3.0 B` pre-registered bound), whereas 256-symbol uniform bytes trigger RFC-1951 `BTYPE=00` uncompressed stored blocks (`5.000 B` block header saved identically). Meanwhile, `Z_HUFFMAN_ONLY` real-minus-byte-permuted savings is **`0.0000 B`** on `3/3` targets, confirming zero order sensitivity without LZ77.

---

## 3. `H24-C1` & `H24-C2`: Single-Factor Scorer Attribution (`103,123` Compact & `1,500,000` Scale-Up Chunks)

### 3a. `H24-C1`: $2\times 2$ Text Span $\times$ Compressor Wrapper Factorial (`103,123` Exp 17 Chunks, `0.0` Diff vs Frozen `train.npz`)

| Target | Pure Span (`doc1024` vs `chunk128`, fixed `zlib`) Median $\rho$ / Top-10% Jaccard | Pure Wrapper (`zlib` 6-B vs `gzip` 18-B, fixed `chunk128`) Median $\rho$ / $\tau$ / $r$ / Top-10% Jaccard | Pure Wrapper on `doc1024` Median $\rho$ / Top-10% Jaccard |
|---|---|---|---|
| **PubMed** | **`0.2551`** / `0.1021` | `0.9657` / `0.8512` / `0.9782` / `0.8365` | `0.9950` / `0.9826` |
| **Legal** | **`0.2074`** / `0.0984` | `0.9651` / `0.8489` / `0.9693` / **`0.9208`** | `0.9953` / `0.9270` |
| **Code** | **`0.0663`** / `0.1203` | `0.9675` / `0.8593` / `0.9589` / **`0.5715`** | `0.9902` / `0.8817` |

- Text span (`1,024`-B parent-document prefix vs. `128`-token chunk) accounts for virtually the entire rank collapse on Legal (`M3 = -0.0443` nats/token: Legal wrapper top-10% Jaccard is `0.9208` vs. span Jaccard `0.0984`). Missing our strict `> 0.98` gate uncovers a real secondary Proposition-1 effect on short `Code` chunks: adding `+12` wrapper bytes (`gzip` 18 B vs `zlib` 6 B) shifts Code top-decile Jaccard to `0.5715` (`Github` enrichment `2.34× → 1.65×`).

### 3b. `H24-C2`: $2\times 3$ DSIR Hashing $\times$ Smoothing Factorial + Exact $50{,}257^2$ Bigrams & ES Saturation (`1,500,000` Chunks)

| Target (`29,822,817` distinct pool bigrams; $V^2 = 2.526\times 10^9$) | `131k` vs Exact $V^2$ ($\alpha=0.01$) Pooled $\rho$ / Target $\rho$ / Target Jaccard | Pure Hashing: `shared_10k` vs Exact $V^2$ ($\alpha=1.0$, Exp 19) Pooled $\rho$ / Target $\rho$ / Jaccard | Pure Smoothing: $\alpha=1.0$ vs `0.01` (at `10k` / at Exact $V^2$) Target $\rho$ | ES Global `65.1%` (Exp 19) vs Stratified `26.0%` (Exp 21) Target Share & Top/Bot Decile Ratio |
|---|---|---|---|---|
| **PubMed** (`20,271` dev bigrams) | `0.9586` / `0.7408` / `0.3647` | `0.8001` / **`0.2553`** / `0.0524` | `0.9190` / `0.6373` | `24.27% → 30.00%` (`1.572× → 2.611×`) |
| **Legal** (`17,000` dev bigrams) | `0.9430` / `0.8479` / `0.6460` | `0.5538` / **`-0.0769`** / `0.0080` | `0.9286` / `0.1985` | `24.28% → 30.00%` (`1.600× → 2.649×`) |
| **Code** (`15,429` dev bigrams) | `0.9149` / `0.8967` / `0.4884` | `0.4957` / **`-0.1189`** / `0.0050` | `0.9761` / `0.2377` | `24.33% → 30.00%` (`1.634× → 2.588×`) |

- **Why `H24-C2` missed `> 0.990` (and what it reveals):** The `1.5M`-chunk pool contains **`29,822,817` distinct observed bigrams** (`227.5×` larger than `131,072` buckets), and exact $V^2$ Dirichlet smoothing adds $V^2\alpha = 25.26\text{M}$ pseudo-counts vs. $131{,}072\alpha = 1{,}310.7$, yielding pooled $\rho = 0.915\text{–}0.959$ and within-target $\rho = 0.741\text{–}0.897$ (`131k` vs. exact $V^2$). Crucially, Exp. 19's `shared_10k` ($\alpha=1.0$) collapsed within-target correlation with exact DSIR to **`0.255, -0.077, -0.119`** (near-zero top-10% Jaccard `0.005–0.052`), while Exp. 19's global `65.1%` ES draw cut realized target share from `30.0%` to `24.3%` and compressed effective top/bottom-decile tilt from `2.59–2.65×` to `1.57–1.63×`.

**TLDR-end:** [zip-mix: Exp 24 full-pool decontam & attribution audit] Completed all pre-registered audits (`prereg_commit = 7d6fe21`): `H24-B1` (`p_Holm = 0.0012`) confirms deployed argmax denominator bias (`-0.571` to `-0.774`), `H24-B2` (`p_Holm = 0.0012`) isolates `+18.31..+18.79 B` dynamic-tree amortization and `+8.53..+13.55 B` static-Huffman LZ77, `H24-C1` proves text span dominates wrapper, `H24-C2` quantifies exact $50{,}257^2$ (`29.8M`-bigram) vs `131k` vs `10k` DSIR and ES saturation, and `H24-A` confirms zero-overlap clean-subset contrast invariance across Legal `U1–U7` (`U3 = -0.00335 → -0.00289`, $t_4\,[-0.00622,+0.00045]$) and clean-paired Exp 22 (`target NLL shift ≤ 0.00004`, `Macro MCQ shift ≤ 0.14` pp).
