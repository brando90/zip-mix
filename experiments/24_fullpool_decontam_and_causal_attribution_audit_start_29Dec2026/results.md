# Experiment 24 — Pool overlap, compression strategies and scorer rankings, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026/results.md>

**Status:** PARTIAL original replay. Only H24-B1 met all of its registered criteria.

**Last updated:** 12-30-2026 18:50 CST

The [preregistration](PREREG.md) and [registry draft](OSF_ASPREDICTED_PREREG_DRAFT.md) were committed at [7d6fe21](https://github.com/brando90/zip-mix/commit/7d6fe21). The original 12-29-2026 [pool and rank receipt](results/part_a_c2_scaleup.json) and [compression receipt](results/part_b_c1_compact.json) are unchanged. [Experiment 25](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) recovered the missing comparisons under a separate registration after the earlier results were known.

| Phase | State | Registered outcome |
|---|---|---|
| H24-A, overlap and loss stability | PARTIAL in original, replay DONE in Experiment 25 | Failed. The Qwen broad loss change of 0.001140 exceeded 0.0010 nats per token. |
| H24-B1, maximum similarity | DONE | Passed. Both partial rank correlations were below −0.40 on all three targets. |
| H24-B2, compression strategies | DONE | Failed. Fixed-mode savings on independent inputs exceeded the 3-byte bound on all three targets. |
| H24-C1, span and wrapper | DONE | Failed. Wrapper rank correlations were below 0.98. |
| H24-C2, bigram representation | DONE | Failed. Within-target rank correlations were below 0.990 and top-decile overlaps below 0.92. |

## 1. H24-A — Overlap census and sensitivity of held-out loss

The original census examined all 1,500,000 GPT-2 training chunks and 493,141 Qwen training chunks, decoding all 512 tokens per chunk. Block exclusions used exact rows and shared sequences of 13 normalized words. For the 5,261 multiple-choice items, the screen also checked eight-word question or question-plus-choice matches and contiguous shorter questions of at least three normalized characters. The counts below are a census of these inputs. They cannot identify paraphrases or reverse the effects of development data on selection.

| Dataset / Benchmark Split | Total Units | Exact train-row hits | Excluded by any check | Retained | Overlap Rate |
|---|---:|---:|---:|---:|---:|
| **Exp 21 `pubmed` `dev` / `eval_target` / `eval_broad`** | `64 / 1,024 / 2,048` | `0 / 0 / 0` | `0 / 12 / 99` | `64 / 1,012 / 1,949` | `0.0% / 1.17% / 4.83%` |
| **Exp 21 `legal_patent` `dev` / `eval_target` / `eval_broad`** | `64 / 1,024 / 2,048` | `0 / 0 / 0` | `5 / 123 / 40` | `59 / 901 / 2,008` | `7.81% / 12.01% / 1.95%` |
| **Exp 21 `code_qa` `dev` / `eval_target` / `eval_broad`** | `64 / 1,024 / 2,048` | `0 / 0 / 0` | **`0 / 0`** / `81` | **`64 / 1,024`** / `1,967` | **`0.0% / 0.0%`** / `3.96%` |
| **Exp 22 Qwen `eval_target` / `eval_broad` loss blocks** | `1,024 / 1,913` | Not broken out | `11 / 47` | `1,013 / 1,866` | `1.07% / 2.46%` |
| **Exp 22 multiple-choice benchmarks (`5,261` items total)** | `5,261` | — | **`214`** | **`5,047`** | **`4.07%`** |

The 123 Legal target exclusions include 121 training matches and three development matches, with one shared hit. The 214 excluded items comprised 23/1,000 PubMedQA, 31/1,000 MedMCQA, 141/1,089 MMLU-Biomedical, 19/1,172 ARC-Challenge and 0/1,000 HellaSwag. The [separate Code audit](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/code_split.json) preserved all 64 development and 1,024 target blocks and removed the 81 broad matches.

### Original scope and subsequent recovery

The original filtered comparison covered only 25/75 Experiment 21 runs (primary Legal) and 15/15 fitted Experiment 22 runs. It omitted PubMed, the Legal hardware repeat and the unmodified Qwen base. The [12-30-2026 replay](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/audit.json) covers all 90 training cells plus base. It reuses the same predictions and the same five Legal seeds on both devices. The [software audit](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/exp22_provenance.json) found that 10 of 15 Qwen training receipts lack framework versions.

All loss differences use held-out negative log-likelihood (NLL) in nats per token, lower is better. On primary Legal, gzip minus the lexical selector moved from −0.003346 to −0.002886 after excluding 123/1,024 target blocks. The filtered paired 95% Student interval over five seeds was [−0.006220, +0.000448]. The 20,000-draw seed-by-block interval was [−0.005616, −0.000186]. The paired intervals include zero on both primary targets. Across seven contrasts on both target and broad loss, the largest absolute shifts were at most 0.000662 for PubMed, 0.000544 for Legal and 0.000401 for the Legal repeat.

For Qwen, training on 100% minus 20% PubMed changed the target contrast from −0.029936 to −0.029948 and the broad contrast from +0.186126 to +0.187266. The broad shift exceeded the 0.0010 limit. The largest absolute macro accuracy shift across both benchmark groups was 0.1438 percentage points, within the 0.30 limit. With 5,047/5,261 items retained overall, the biomedical macro difference was −0.6801 points (higher is better, paired 95% interval over three seeds [−0.7648, −0.5953], two-way seed and benchmark-stratified item interval [−1.5070, +0.1457]). The joint stability criterion therefore failed.

## 2. H24-B1 and H24-B2 — Maximum similarity and compression strategy

For B1 we compared 2,449 chunks with 64 development references per target, yielding 470,208 pairs across three targets. Spearman ρ measures rank association. We correlated maximum similarity with compressed chunk size while controlling for either the winning pair's savings or the largest savings over all references. This association partly follows from size entering the denominator. The active branch is where the chunk compresses to more bytes than its winning reference. The [historical receipt](results/part_b_c1_compact.json) includes only a point estimate for this branch. The registered active-branch uncertainty and within-subfamily adjustments are missing from that receipt.

For B2, savings are the two separate compressed lengths minus the joint length. Each target contributed 500 real pairs, their 500 byte permutations and 500 independent length-matched pairs from a 38-character alphabet. The table gives raw DEFLATE byte differences (B). The mode contrast subtracts `Z_FIXED` savings from `Z_HUFFMAN_ONLY` savings on independent pairs. The order contrast subtracts shuffled-pair savings from real-pair savings under `Z_FIXED`. These zlib strategies also change LZ77 match use and may choose different block types. The differences cannot identify tree-header cost alone.

| Target | Mean selector ρ (Experiment 18) | Maximum ρ given winning savings [95% interval] | Maximum ρ given largest savings | Active share / ρ | Mode contrast, B [95% interval] | Independent fixed residual, B | Order contrast, B [95% interval] | Jensen–Shannon prediction vs observed excess (r / ρ / τ / mean absolute error in B) |
|---|---:|---|---:|---|---|---:|---|---|
| **PubMed** | `-0.6590` | **`-0.5713` `[-0.5964, -0.5439]`** (`p_Holm=0.0012`) | `-0.5129` (`p_Holm=0.0012`) | `35.65%` / `-0.8743` | **`+18.31` `[+18.12, +18.49]`** (`p_Holm=0.0012`) | `+3.95` | **`+13.55` `[+12.68, +14.45]`** (`p_Holm=0.0012`) | `0.960 / 0.852 / 0.691 / 12.85 B` |
| **Legal** | `-0.7408` | **`-0.7049` `[-0.7215, -0.6866]`** (`p_Holm=0.0012`) | `-0.6328` (`p_Holm=0.0012`) | `46.84%` / `-0.8476` | **`+18.41` `[+18.23, +18.60]`** (`p_Holm=0.0012`) | `+4.06` | **`+9.41` `[+8.65, +10.16]`** (`p_Holm=0.0012`) | `0.978 / 0.946 / 0.816 / 11.60 B` |
| **Code** | `-0.7472` | **`-0.7741` `[-0.7906, -0.7571]`** (`p_Holm=0.0012`) | `-0.7629` (`p_Holm=0.0012`) | `59.74%` / `-0.8749` | **`+18.79` `[+18.61, +18.96]`** (`p_Holm=0.0012`) | `+3.77` | **`+8.53` `[+7.85, +9.24]`** (`p_Holm=0.0012`) | `0.969 / 0.929 / 0.784 / 12.33 B` |

The 95% bootstrap intervals use 10,000 draws over chunks for B1 and pairs for B2. The six B1 two-sided permutation tests and six B2 two-sided paired sign-flip tests used 10,000 draws and joint Holm correction across 12 tests. All yielded raw p = 0.0001 and adjusted p = 0.0012 **against zero**. The mode-contrast intervals lie above 18 bytes, but the reported p values do not test the 18-byte threshold. The residual of 3.77–4.06 bytes exceeds the registered limit of 3.0. Mean real minus shuffled savings under Huffman-only mode was 0.0000 bytes on all three targets.

In the last column, r is Pearson correlation and τ is Kendall rank correlation. The theory's mean prediction minus the mean reference was −12.81, −11.58 and −12.29 bytes in table order. Rank agreement can coexist with substantial absolute error.

## 3. H24-C1 and H24-C2 — Score and selection comparisons

### C1. Text span and wrapper

We compared 1,024-byte parent prefixes with 128-token chunks across 103,123 chunks per target. The span comparison holds the zlib wrapper fixed. The wrapper comparison holds the text fixed and compares 6-byte zlib with 18-byte gzip framing. The table gives median within-domain correlations and within-target top-decile Jaccard overlap (intersection divided by union).

| Target | Span (`doc1024` vs `chunk128`, fixed `zlib`) Median $\rho$ / Top-10% Jaccard | Wrapper (`zlib` 6-B vs `gzip` 18-B, fixed `chunk128`) Median $\rho$ / $\tau$ / $r$ / Top-10% Jaccard | Wrapper on `doc1024` Median $\rho$ / Top-10% Jaccard |
|---|---|---|---|
| **PubMed** | **`0.2551`** / `0.1021` | `0.9657` / `0.8512` / `0.9782` / `0.8365` | `0.9950` / `0.9826` |
| **Legal** | **`0.2074`** / `0.0984` | `0.9651` / `0.8489` / `0.9693` / **`0.9208`** | `0.9953` / `0.9270` |
| **Code** | **`0.0663`** / `0.1203` | `0.9675` / `0.8593` / `0.9589` / **`0.5715`** | `0.9902` / `0.8817` |

Changing span altered the ranking more than changing the wrapper. The latter still changed the Code top decile substantially. The registered wrapper thresholds were ρ above 0.98, τ above 0.90, r above 0.99 and Jaccard above 0.90 on every target. This was a score comparison. It cannot attribute the earlier Legal loss difference to either change.

### C2. Bigram representation, smoothing and sampling

We compared Data Selection with Importance Resampling (DSIR) adaptations on 1,500,000 chunks per target, varying the representation and per-bin smoothing α. The 131,072-bin version counts unigrams exactly but hashes bigrams. Exact bigrams use the full vocabulary squared. At α = 0.01, switching representations also changes total bigram smoothing mass from about 1,311 to 25.26 million pseudocounts. The shared 10,000-bin variant combines unigrams and bigrams in one table.

| Target (`29,822,817` distinct pool bigrams, $V^2 = 2.526\times 10^9$) | `131k` vs Exact $V^2$ ($\alpha=0.01$) Pooled $\rho$ / Target $\rho$ / Target Jaccard | `shared_10k` vs Exact $V^2$ ($\alpha=1.0$, Exp 19) Pooled $\rho$ / Target $\rho$ / Jaccard | Smoothing $\alpha=1.0$ vs `0.01` (at `10k` / at Exact $V^2$) Target $\rho$ | Global vs stratified target share (top/bottom decile ratio) |
|---|---|---|---|---|
| **PubMed** (`20,271` dev bigrams) | `0.9586` / `0.7408` / `0.3647` | `0.8001` / **`0.2553`** / `0.0524` | `0.9190` / `0.6373` | `24.27% → 30.00%` (`1.572× → 2.611×`) |
| **Legal** (`17,000` dev bigrams) | `0.9430` / `0.8479` / `0.6460` | `0.5538` / **`-0.0769`** / `0.0080` | `0.9286` / `0.1985` | `24.28% → 30.00%` (`1.600× → 2.649×`) |
| **Code** (`15,429` dev bigrams) | `0.9149` / `0.8967` / `0.4884` | `0.4957` / **`-0.1189`** / `0.0050` | `0.9761` / `0.2377` | `24.33% → 30.00%` (`1.634× → 2.588×`) |

The [original simulation](https://github.com/brando90/zip-mix/blob/0cc9b60/experiments/24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026/run_part_a_c2_scaleup.py) used one draw per regime and target (seed 210), a nominal target share of 30% and a fourfold within-domain tilt. Global selection sampled 390,592 of 600,000 rows and pooled target-domain deciles. Stratified selection sampled 390,592 of 1,500,000 and averaged the two subdomain ratios. The reported stratified share was set to the nominal 30%. The two ratios use different denominators. Pool size, sampling fraction and stratification all changed, so these observations cannot isolate the effect of stratification or explain a change in trained loss.

**TLDR-end:** [zip-mix: Experiment 24] The maximum-similarity correlation met the registered criteria. The compression residual, rank-preservation claims and loss-stability criterion failed. The later replay fills in missing cohorts without changing that verdict.
