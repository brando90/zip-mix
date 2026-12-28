# Zip-Mix: validation-guided training-data mixtures

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/README.md>

**TLDR (updated verdict, 12-28-2026, 1,210 completed training runs):** Across 1,210 pretraining and continual-pretraining runs (5.29M to 0.5B parameters), 470,208 mechanistic pair checks, and 1,500 framing null-control pairs, **compression alignment (`1 - NCD`) does not outperform simpler lexical scoring at matched granularity and collision-free hashing, while costing 189–877× more CPU core-seconds**. **Exp 18** proves $1-\mathrm{NCD}_C(d,v)=I_C(d;v)/\max(C(d),C(v))$ to `1.11e-16` (partial $\rho=-0.66\text{ to }-0.75$) and shows via a framing null control that `27.4–27.7 B` of raw `zlib` $I_C$ on 440B chunks is container + dynamic Huffman-tree amortization even on zero-MI random ASCII (net excess `+3.0` to `+10.2 B` from LZ77). **Exp 17** (240 matched-granularity runs, 3 targets) resolves Legal's prefix confound (`−0.0443`, `8/0`), yet DSIR-style hashed 1+2-gram scoring ranks #1 by point estimate on 3/3 targets (`+0.0214` vs gzip on PubMed `0/8`, `+0.0149` Code `1/7`, `+0.0009` Legal `5/3`). **Exp 21** (**50/50 COMPLETE:** stratified, collision-free 124.0M GPT-2, `200.0M` non-repeating tokens/run from a `1.5M`-chunk pool, `exact_domain_count_parity = true`, 2 targets × 5 fresh seeds) proves that Exp 19's apparent gzip edge (`−0.0067`) was a 10k-bucket DSIR hash-collision artifact: within-domain tilting survives `0%` repetition on `2/2` targets (`5/0` seeds each), yet **`chunk_gzip_max` clears `0/2` targets on the pre-registered paired-$t_4$ bar vs collision-free DSIR** — PubMed DSIR ranks **#1** (`+0.00092`, $t_4$ `[−0.0032, +0.0050]`, `3/2`, `708.4×` cheaper), Legal `U3 = −0.00335` (2-way `[−0.0061, −0.0007]`, paired $t_4$ `[−0.0068, +0.0001]` crosses zero, `4/1`, `563–877×` costlier). **Exp 22** (**15/15 + base COMPLETE:** powered native-tokenized `Qwen/Qwen2.5-0.5B` CPT, `60.00M` exact native Qwen tokens, `100%` vs `20%` PubMed, 5,261 MCQ items) delivers a huge NLL positive control (`P0 = −0.02992` nats/token `[−0.0310, −0.0288]`), yet within-domain tilts move NLL by `< 0.0007` nats/token (`40×` smaller) and **`target_only_gzip_max` ranks LAST on biomedical MCQ (`39.47%` vs `40.74%` tokprop, `40.27%` flat, `39.82%` DSIR, `39.81%` TF-IDF max)** at **`830×` higher CPU cost** than DSIR.

- **ICML 2027 manuscript (2-column, 4 vector figures):** [paper_latex_and_notes/icml_2027_compression_not_special/main.pdf](paper_latex_and_notes/icml_2027_compression_not_special/main.pdf) (camera-ready) and [icml2027_anon.pdf](paper_latex_and_notes/icml_2027_compression_not_special/icml2027_anon.pdf) (double-blind).
- **Earlier 12-14-2026 arXiv preprint:** [paper_latex_and_notes/arxiv_2026_compression_not_special/main.pdf](paper_latex_and_notes/arxiv_2026_compression_not_special/main.pdf).
- **Final synthesis:** [experiments/12_final_conclusion_start_13Dec2026/results.md](experiments/12_final_conclusion_start_13Dec2026/results.md).

## Experiment Impact Ranking for the Paper (Sorted High → Low)

Ranked by marginal impact on **ICML 2027 Main Track acceptance** (updated `12-28-2026`), so you can decide immediately what belongs in the 8-page main body, what goes in the Appendix, and what to omit:

| Rank | Experiment | Paper Placement | Key Measured Result | Rationale (Why Add / Why Omit) |
|---:|---|---|---|---|
| **1** | **[Exp 21](experiments/21_stratified_collisionfree_125m_start_26Dec2026/results.md)** Stratified, collision-free 124.0M non-repeating scale-up (50/50 runs: 2 targets × 5 seeds × 5 arms, 1.5M-chunk pool) | **Main Body — Essential Centerpiece** | **50/50 DONE:** Within-domain tilting survives `0%` rep. on `2/2` targets (`5/0` seeds each), yet gzip clears **`0/2` targets on paired-$t_4$ vs collision-free DSIR** — PubMed DSIR **#1** (`+0.00092`, $t_4$ `[−0.0032,+0.0050]`, `708.4×` cheaper), Legal `−0.00335` (2-way `[−0.0061,−0.0007]`, $t_4$ `[−0.0068,+0.0001]` crosses 0, `4/1`, `563–877×` costlier). | **The single most impactful experiment in the repo.** Eliminates every Exp. 19 confound (pool saturation, 10k DSIR hash collisions, 3-seed $t_2$ under-coverage, single target) and proves Exp. 19's gzip edge was a DSIR hash-collision artifact. |
| **2** | **[Exp 17](experiments/17_matched_granularity_and_baselines_start_25Dec2026/results.md)** Matched-granularity 10-arm factorial + modern baselines (240 runs, 3 targets × 8 seeds) | **Main Body — Essential Core** | Resolves Legal prefix confound (`−0.0443`, `8/0`); DSIR-style #1 on 3/3 targets (`+0.0214` PubMed `0/8`, `+0.0149` Code `1/7`, `+0.0009` Legal `5/3`); matched `gzip_max` ties `tfidf_max` on 3/3; `zstd` trails Code (`+0.0164`); `bge-small-en-v1.5` fails Legal (`−0.0435`); `mi_gzip` ablation (`M6`) is target-dependent. | Directly answers the #1 reviewer critique ("you compared doc-prefix gzip to chunk TF-IDF and didn't test DSIR, zstd, or dense embeddings") across 3 diverse targets with 240 fresh-seed runs. |
| **3** | **[Exp 18](experiments/18_ncd_mechanistic_theory_start_25Dec2026/results.md)** Mechanistic decomposition + `zlib` framing null control (CPU, 470,208 pairs + 1,500 null pairs) | **Main Body — Essential Core** | Proposition 1 exact (`1.11e-16`), partial $\rho = −0.66\text{ to }−0.75$; framing null control proves `27.4–27.7 B` of raw `zlib` $I_C$ on 440B chunks is container + dynamic Huffman-tree amortization even on zero-MI random ASCII (net excess `+3.0` to `+10.2 B` from LZ77); exposes doc-vs-chunk $\rho = 0.14\text{–}0.32$ and Legal `6.90×` centroid concentration. | Gives the paper mechanistic depth ("*why* does gzip NCD behave this way?") and the post-hoc framing null control prevents an adversarial reviewer from dismantling the DEFLATE story. |
| **4** | **[Exp 22](experiments/22_powered_cpt_positive_control_start_26Dec2026/results.md)** Powered native-tokenized Qwen2.5-0.5B CPT positive control (15/15 runs + base, 60.00M exact native Qwen tokens) | **Main Body — Essential Core** | **15/15 + base DONE:** Huge NLL positive control (`P0 = −0.02992` `[−0.0310,−0.0288]`), yet within-domain tilts move NLL `< 0.0007` (`40×` smaller) and **`gzip_max` ranks LAST on bio MCQ (`39.47%` vs `40.74%` tokprop, `40.27%` flat, `39.82%` DSIR, `39.81%` TF-IDF max)** at **`830×` higher CPU cost** than DSIR. | Directly fixes Exp. 20's unpowered positive control and proves that even under native Qwen2.5 tokenization and 100% target CPT, compression offers zero downstream MCQ benefit over lexical scoring (and ranks numerically last). |
| **5** | **[Exp 19](experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results.md)** Initial 124.0M non-repeating scale-up (15 runs, 3 seeds, PubMed) | **Appendix / Brief Diagnostic Contrast** | DoGE `−0.0653` vs token-proportional; gzip edged out TF-IDF centroid (`−0.0052`) and 10k-bucket DSIR (`−0.0067`) under 65.1% ES saturation and DSIR hash collisions. | **Supersede in Main Body with Exp 21**, keeping Exp 19 as a sharp 3-sentence diagnostic contrast ("naive 10k-bucket DSIR lost by `−0.0067`; fixing hash collisions in Exp 21 flips DSIR to `#1`") + `DoGE − tokprop = −0.0653` anchor. |
| **6** | **[Exp 15](experiments/15_capacity_check_30m_pubmed_start_14Dec2026/results.md) & [Exp 16](experiments/16_capacity_check_30m_legal_code_start_14Dec2026/results.md)** 29.5M-param capacity checks across 3 targets (168 runs) | **Main Body — Compact Summary Table (1 para)** | Within-domain gain persists at 29.5M (`−0.035` to `−0.046`, `28/28` seeds); doc-prefix gzip trails chunk TF-IDF on PubMed (`+0.0169`) and Legal (`+0.0343`). | Compactly proves findings aren't a 5M-param toy artifact while setting up the granularity confound solved in Exp 17. |
| **7** | **[Exp 10](experiments/10_nontopical_reference_control_start_13Dec2026/results.md)** Non-topical reference control (CPU, 45,000 windows) | **Main Body — Supporting (2 sentences)** | Untargeted web text reproduces a median `52%` of the B4–B5 > B6–B7 slope (FineWeb-Edu `96%`, DCLM `42%`, Pile `41%`). | Cleanly refutes the mid-CR "Goldilocks" hypothesis in 2 sentences with zero GPU cost. |
| **8** | **[Exp 09](experiments/09_doge_stacked_alignment_controls_start_13Dec2026/results.md), [Exp 11](experiments/11_second_targets_replication_start_13Dec2026/results.md), [Exp 13](experiments/13_pubmed_doge_tfidf_fill_in_start_14Dec2026/results.md)** Compact DoGE-stacked & shuffled controls (488 runs, 3 targets) | **Main Body — Compact Summary Table + Appendix** | CR bins = domain matching (`+0.0002` to `+0.0100`); shuffled ranks lose the gain (`−0.0165` to `−0.0362`); 32-seed PubMed TF-IDF beat doc-gzip (`+0.0126`, `29/32`). | Establishes the CR-bin refutation and shuffled-rank causality check; fold into one tight paragraph + Table 1. |
| **9** | **[Exp 20](experiments/20_continual_pretraining_downstream_start_25Dec2026/results.md)** Initial Qwen2.5-0.5B CPT + 5 MCQ benchmarks (15 runs + base) | **Appendix (once Exp 22 completes)** | CPT lifts Bio macro `+0.83 pp` over base; all 3 scorers within `0.00008` nats/tok & `+0.00 pp [−0.56,+0.55]`, but `DoGE − tokprop = +0.08 pp` (underpowered positive control) and tilts worsen broad NLL (`+0.0009` to `+0.0021`). | Demote to Appendix once Exp 22 finishes; keep the valuable broad-NLL regression finding at 0% repetition. |
| **10** | **[Exp 14](experiments/14_seed_block_clustered_cis_start_14Dec2026/README.md)** Two-way seed × block pigeonhole bootstrap (CPU) | **Methods (statistical backbone, not separate section)** | All target headlines survive eval-block resampling. | Methodological rigor baked into every table rather than a standalone result section. |
| **11** | **[Exp 02](experiments/02_alignment_prior_analysis/README.md)** Alignment prior / CR-bin screening (CPU) | **Main Body — 1 sentence + Appendix** | Condition L3 B1–B7 Spearman spans `−0.728` to `+0.161` (no universal interior peak). | Supports the "no Goldilocks zone" point concisely. |
| **12** | **[Exp 08](experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/README.md)** Tilt dose-response `1×..16×` & Pareto frontier (96 runs) | **Appendix (1 sentence in Methods)** | Justifies the `r = 4` default tilt strength and `4×` shuffled control (`−0.0388`, `8/8`). | Good hyperparameter justification; does not need main-body space. |
| **13** | **[Exp 04](experiments/04_validation_guided_zipmix/README.md)** Initial compact pretraining screen (123 runs) | **Appendix / Run-Count Accounting Only** | Early token-proportional vs DoReMi vs DoGE vs Zip-Mix pilot. | Superseded by Exps 09, 11, 13, 17, 21. |
| **14** | **[Exps 05–07](experiments/07_training_calibration/README.md)** Supervised fine-tuning (SFT) selection studies (`05`, `06`, `07`) | **Omit from ICML Pretraining Paper (1-line note only)** | `+0.8` to `+1.3 pp` vs controls (below pre-set `2 pp` bar). | Separate SFT regime; dilutes the focused pretraining story and invites unrelated fine-tuning questions. |
| **15** | **[Exp 00](experiments/00_related_work/README.md), [Exp 01](experiments/01_baselines/README.md), [Exp 03](experiments/03_pilot_screens/README.md), [Exp 12](experiments/12_final_conclusion_start_13Dec2026/results.md)** Related work / early pilots / internal synthesis | **Omit (internal repo scaffolding)** | Internal literature notes and project synthesis log. | Not empirical experiments for the manuscript. |

| Experiment (pre-registered) | Question | Result |
|---|---|---|
| [09](experiments/09_doge_stacked_alignment_controls_start_13Dec2026/results.md) DoGE-stacked tilt + alignment controls (PubMed, 144 runs) | Does the Zip-Mix tilt add to DoGE; is compression special? | Target −0.0185 (16/16) but broad +0.0089 [+0.0059, +0.0119] crosses the +0.010 guard; ties TF-IDF tilt (+0.0021); CR bins = domain matching |
| [10](experiments/10_nontopical_reference_control_start_13Dec2026/results.md) non-topical reference control (CPU) | Is the B4–B5 > B6–B7 edge target alignment? | Mostly not: non-topical web text reproduces a median 52% |
| [11](experiments/11_second_targets_replication_start_13Dec2026/results.md) legal + code targets (216 runs) | Does it generalize? | Within-domain gain generalizes (−0.030/−0.034 on DoGE, guard passes); TF-IDF beats Zip-Mix on legal (+0.0235), ties on code |
| [12](experiments/12_final_conclusion_start_13Dec2026/results.md) final synthesis | Verdict under a frozen rule | REFUTED as compression-specific; PARTIAL generic within-domain alignment; Q2 REFUTED (Cursor + Gemini agree) |
| [13](experiments/13_pubmed_doge_tfidf_fill_in_start_14Dec2026/results.md) PubMed TF-IDF-on-DoGE (128 runs) | Last gap in "compression is not special" | TF-IDF better by +0.0126 [+0.0096, +0.0155], 29/32 seeds; call N1_holds_pubmed_stacked |
| [14](experiments/14_seed_block_clustered_cis_start_14Dec2026/README.md) seed x block CIs | Do headlines survive eval-set resampling? | Yes for all target headlines; PubMed broad cost widens to [+0.002, +0.016] |
| [15](experiments/15_capacity_check_30m_pubmed_start_14Dec2026/results.md) ~29.5M-param capacity check (72 runs) | Do the claims flip with a 5.6x larger model? | No: within-domain gain −0.037 (12/12); TF-IDF beats Zip-Mix +0.017 (12/12); Zip tilt on DoGE weakens to −0.009 (not clearly ≠ 0) |
| [16](experiments/16_capacity_check_30m_legal_code_start_14Dec2026/results.md) ~29.5M-param capacity check on legal + code (96 runs) | Does the Exp15 picture hold on the other targets? | Within-domain gain −0.046 / −0.035 (8/8); Zip tilt on DoGE −0.023 / −0.040 (8/8, unlike PubMed's −0.009); TF-IDF better on legal (+0.034), tie on code |
| [17](experiments/17_matched_granularity_and_baselines_start_25Dec2026/results.md) matched-granularity factorial + modern baselines (240 runs, 3 targets) | Does fixing prefix vs chunk granularity rescue compression; how do DSIR, zstd, MI gzip, and dense embeddings compare? | Prefix confound resolved on legal (−0.0443, 8/8); **DSIR ranks #1 on 3/3 targets** (beats chunk gzip +0.0214 PubMed 8/8, +0.0149 code 7/8, ties legal +0.0009); chunk TF-IDF max ties chunk gzip max; removing NCD denominator helps PubMed (−0.0052) and code (−0.0083) |
| [18](experiments/18_ncd_mechanistic_theory_start_25Dec2026/results.md) mechanistic & theoretical decomposition (CPU, 470,208 pairs) | Why does gzip NCD fail to beat lexical scoring? | Prop. 1 verified to 1.11e-16 (partial ρ −0.66..−0.75 with C(d)); framing null control shows 27–28 B of raw zlib I_C is container+Huffman-tree amortization; doc-vs-chunk ρ only 0.14–0.32; centroid TF-IDF concentrates 6.90× on FreeLaw vs 2.69× max TF-IDF |
| [19](experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results.md) 124.0M non-repeating scale-up (15 runs, 3.0B tokens processed, 0% rep.) | Does within-domain tilting survive zero chunk repetition at 124M / 512-tok scale? | DoGE −0.0653; chunk gzip max edged out TF-IDF centroid (−0.0052) and 10k-bucket DSIR (−0.0067) under 65% ES saturation and hash collisions (superseded by Exp 21) |
| [20](experiments/20_continual_pretraining_downstream_start_25Dec2026/results.md) Qwen2.5-0.5B non-repeating CPT + 5 MCQ benchmarks (15 runs + base) | Do NLL differences transfer to downstream accuracy? | CPT lifts biomedical macro +0.83 pp over base, but gzip, TF-IDF, and DSIR lie within 0.00008 nats/token and +0.00 pp [−0.56, +0.55] across 5,261 MCQ items (null positive control D4 = +0.08 pp [−0.42, +0.56]) |
| [21](experiments/21_stratified_collisionfree_125m_start_26Dec2026/results.md) stratified, collision-free 124.0M scale-up (50/50 runs: 2 targets × 5 seeds × 5 arms, 1.5M-chunk pool) | Does gzip keep its 512-tok edge once Exp. 19's pool saturation, DSIR hash collisions, and 3-seed noise are removed? | **50/50 COMPLETE** (`exact_domain_count_parity=true`, `0%` rep.): within-domain tilt survives on `2/2` targets (`5/0` seeds each), yet gzip clears **`0/2` targets on paired-$t_4$ vs collision-free DSIR** — PubMed DSIR **#1** (`+0.00092`, `708.4×` cheaper), Legal `−0.00335` (2-way `[−0.0061,−0.0007]`, $t_4$ `[−0.0068,+0.0001]` crosses 0, `4/1`, `563–877×` costlier). |
| [22](experiments/22_powered_cpt_positive_control_start_26Dec2026/results.md) powered native Qwen2.5-0.5B CPT positive control (60.00M exact native Qwen tokens, 15/15 runs + base) | With a powered biomedical positive control (`100%` vs `20%` PubMed) and native Qwen tokenization, does compression beat lexical scoring downstream? | **15/15 + base COMPLETE:** Huge NLL positive control (`P0 = −0.02992` `[−0.0310,−0.0288]`), yet within-domain tilts move NLL `< 0.0007` (`40×` smaller) and **`gzip_max` ranks LAST on biomedical MCQ (`39.47%` vs `40.74%` tokprop, `40.27%` flat, `39.82%` DSIR, `39.81%` TF-IDF max)** at **`830×` higher CPU cost**. |

The sections below describe the original project framing and the earlier screens (Exp02–08). They are kept for history; where they conflict with the table above, the table wins.

## Research question

Can validation-aligned compression buckets improve generalization over token-proportional sampling, Domain Reweighting with Minimax Optimization (DoReMi), Domain Reweighting with Generalization Estimation (DoGE), and strong modern data-selection methods at competitive total cost?

A small validation set describes a chosen target distribution. Success on that distribution does not establish universal optimality or artificial general intelligence. We separate unseen examples of the same target, retention on other domains, and genuinely new task-family transfer.

## Core idea (original framing; the compression-specific part is refuted, see TLDR)

Project framing ported from the May-2026 README (the hypothesis being tested, not a measured result; see the TLDR above for what the completed runs support).

> **You already know what you want the model to be good at — so let that goal choose the pre-training data.**

A practitioner can specify their goal *concretely*: through **examples / data**, or through a **rubric / constitution** (which can itself be generated as **synthetic data**). That specification is enough to assemble a small **validation "benchmark" set** that operationalizes the goal — a compact, machine-checkable picture of what "good" looks like.

Given that benchmark and the **entire** (pre-)training corpus, Compel-ZipMix assigns **every** piece of training data a **weight according to how well it aligns with the goal**, then trains on the resulting goal-aligned mixture. The guiding principle:

> **benchmark ≈ pre-train → best performance.**

This turns mixture design from a fixed, hand-tuned recipe into a **goal-conditioned** one. Change the validation benchmark — e.g. swap general MMLU for Lean / MiniF2F / a synthetic rubric — re-score the corpus, and you get a *new* mixture targeted at the *new* goal, for the cost of a single CPU-only scoring pass. No human-defined domains, no uniform prior, no retraining the data pipeline.

**How "alignment to the goal" is measured cheaply — the ZipMix mechanism.** Scoring a whole corpus against the goal has to be fast and model-free, so ZipMix uses **compression** as the alignment signal:

1. **Compression buckets** partition the corpus by compression ratio `CR(d) = bytes_zip(d) / bytes_raw(d)`, a model-free proxy for information density.
2. **Alignment prior** weights each bucket by its **ZIP-FIT** similarity (normalized compression distance) to the validation benchmark `V` — i.e. how "goal-like" the data in that bucket is.

Two project goals motivate this (see the [idea deck & research journal](https://docs.google.com/presentation/d/1cI569bcyQpxB66MUnflvBBXJKxe26GDodLig1xQ1iEI/edit?slide=id.g372a0b56031_0_223#slide=id.g372a0b56031_0_223)):

- **Goal 1 — fix DoReMi's failure modes.** Choose mixture weights for *general intelligence* + *self-improvement* + *domain-specific* skills (e.g. coding / Lean), instead of DoReMi's uniform prior over coarse, hand-defined domains. Human-labeled mixtures vs. unsupervised, information-density/compression-based ones.
- **Goal 2 — pre-train a general + domain-specific model.** Concretely, a foundation model for Lean: translate a large Python corpus to Lean (via the VeriBench agent), filter by compilation, mix into FineWeb-Edu, and let the goal-aligned weighting do the rest.

📊 **Full idea, motivation, and running research journal:** <https://docs.google.com/presentation/d/1cI569bcyQpxB66MUnflvBBXJKxe26GDodLig1xQ1iEI/edit?slide=id.g372a0b56031_0_223#slide=id.g372a0b56031_0_223>

## Earlier experiments (Exp02–08)

| Experiment | Purpose | Latest status |
|---|---|---|
| [04: validation-guided pretraining](experiments/04_validation_guided_zipmix/README.md) | From-scratch screens (`expt_v1`: 9 × 3 seeds; `expt_v2`: 8 × 6 seeds dual-window) | `expt_v1` `27/27` complete ([results](experiments/04_validation_guided_zipmix/results.md)). `expt_v3` `48/48` (seeds `6..17`) replicates the within-stratum gain (`-0.03718` fresh target, `12/12` seeds, gate `SUPPORTED`; [v3 results](experiments/04_validation_guided_zipmix/expt_v3/results.md)). `expt_v2` `48/48` complete (11-29-2026): `zipmix_domain_bin` matches compact `DoGE` on fresh target (`4.81711` vs `4.81753`), matches `domain_matched_zipmix`, regresses `+0.276` on broad; `within_domain_conditional` beats `token_proportional` in `6/6` seeds (`-0.03075` fresh, `raw p=0.03125`) ([v2 results](experiments/04_validation_guided_zipmix/expt_v2/results.md)) |
| [08: tilt dose and frontier](experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/README.md) | Twelve variants × eight fresh seeds (`18..25`, `96` runs): rank-tilt dose-response with a shuffled-rank control, and a `(token_proportional, zipmix_domain_bin)` mixture frontier next to compact `DoGE` | `96/96` complete (custom PyTorch, `skampere1` `bf16`, 12-01-2026): `within_domain_conditional` minus `tilt_4x_shuffled` on fresh target `-0.03879` nats/token (CI `[-0.04205, -0.03524]`, `8/8` seeds), dose-response and frontier `SUPPORTED` (frontier retention `65.2%` vs the `65%` floor); compact `DoGE` still beats every static mixture on broad ([results](experiments/08_tilt_dose_and_frontier_zipmix_start_01Dec2026/results.md)) |
| [05: validation-guided supervised fine-tuning](experiments/05_validation_guided_sft/README.md) | Pretrained-model benchmark accuracy with fixed labeled-token budgets | 21/21 complete; positive shuffled/wrong-target contrasts, below unchanged base |
| [06: contrastive validation-guided selection](experiments/06_contrastive_validation_zipmix/README.md) | True-minus-wrong development alignment with a source-matched control | 9/9 complete; no demonstrated benefit beyond matching source proportions |
| [07: training calibration](experiments/07_training_calibration/README.md) | Fresh calibration split, four learning rates × five seeds, then within-stratum alignment at five seeds on fresh held-out questions | 35/35 complete; Stage B advance=false, +0.8 pp vs both controls under the 2 pp bar; exploratory Exp07b (`40` cells) finds low SciQ headroom; a second, never-run implementation with a `15`-cell diagnostic at `lr 5e-6` is in [07_calibrated_conditional_sft_zipmix](experiments/07_calibrated_conditional_sft_zipmix/README.md) |
| [02: prior analysis](experiments/02_alignment_prior_analysis/README.md) | Compression distributions & length controls from public corpus pilots | Phase 2 (`60,000` docs, 10-24-2026); Phase 3–4 (`45,000` docs, `Q2 not_supported`); `phase3_4_length_controlled` (`45,000` × `2,048`-B windows: `literal_pass_not_goldilocks` / `still_refuted`); `expt_v2` (`45,000` disjoint `1,024`-B prefixes: `cr_lz4_win` `supported` `9/9` ABC, monotonic decline with CR, `+1.04`–`+1.79` pp excess) ([v2 results](experiments/02_alignment_prior_analysis/expt_v2/results.md)) |
| [03: proxy-mixture proposal](experiments/03_zipmix_fixes_doremi_proxy_mixtures/README.md) | Earlier larger pretraining design (grounded redesign 10-05-2026) | Preserved proposal, designed, not run |

[Experiment index](experiments/README.md) · [Research plan and current literature](experiments/04_validation_guided_zipmix/research_design.md) · [Pretraining v1](experiments/04_validation_guided_zipmix/results.md) · [Pretraining v2](experiments/04_validation_guided_zipmix/expt_v2/results.md) · [Fine-tuning results](experiments/05_validation_guided_sft/results.md) · [All fine-tuning comparisons](experiments/06_contrastive_validation_zipmix/cross_experiment/comparison.md)

## What the earlier screen supported (historical, before Exp09–14)

The strongest positive signal is development-target choice in fine-tuning: Zip-Mix improves science accuracy by **1.87 [0.43, 3.30] percentage points** over shuffled alignment and **3.13 [1.70, 4.57]** over the wrong target. Both exact two-sided sign-test p-values are **0.25**, testing equal probability of either method winning among non-tied seeds. Intervals are descriptive 95% Student-t intervals over three paired training seeds, conditional on 500 fixed science questions; these exploratory results do not establish significance or general superiority. All 21 fine-tuned models remain below the unchanged base on science accuracy.

The from-scratch study does not support a competitive advantage: Zip-Mix's target negative log likelihood is **0.41265 [0.39285, 0.43246] nats/token higher** than the compact DoGE comparator (same three-seed interval convention; exact sign-test p-val=0.25). Lower is better. The nine-run contrastive follow-up likewise fails to improve on its source-matched control: target difference **−1.733 [−10.625, 7.159] percentage points**, p-val=1.0. Full tables, costs and controls are in the linked reports.

The next useful step is to calibrate the fine-tuning recipe on a separate training/validation partition, then test alignment within fixed source-by-compression groups on fresh uninspected evaluation questions. The [next-stage design](experiments/04_validation_guided_zipmix/NEXT_STAGE_DESIGN.md) is prospective and has not been launched. The requested [single Opus 5.5 maximum-effort review](experiments/04_validation_guided_zipmix/qa/opus55_max_review.md) prompted six fixes and a scoring redesign; later verification is deterministic.

## Method and important distinctions

For document `d`, compression ratio is compressed bytes divided by raw bytes. Compression bins partition the corpus. A bucket prior sums nonnegative development-alignment scores and then normalizes across nonempty buckets. A hierarchical sampler selects a bucket and then training data within it.

The historical Zip-Mix draft uses maximum similarity over development examples. The published ZIP-FIT algorithm uses mean similarity; experiments label these separately. The runnable pretraining screen uses equal-length token blocks and weights by their mass, a documented extension of the draft's document-level sampler.

```mermaid
flowchart LR
    T[Candidate training data] --> B[Compression bins]
    T --> A[Compression similarity]
    D[Separate development target] --> A
    A --> W[Sampling weights per bin]
    B --> W
    W --> M[Train a fresh model]
    C[Population and learned-mixture controls] --> M
    M --> E[Evaluate unused target and retention examples]
```

**Development targeting must improve outcomes on unused examples.** Evaluation scores never feed back into the frozen mixture, training budget, or stopping decision. Fixed training seeds pair methods; separate costs account for preprocessing and learned-mixture reference/proxy training.

When alignment scores are nearly constant, the sum-of-scores prior is almost the population prior. A concentrated histogram alone therefore cannot demonstrate useful targeting. Comparisons include population sampling, uniform buckets, Compel, direct compression alignment, and a shuffled-alignment control.

DoReMi uses a trained reference and **excess loss**, not simply raw loss on difficult data. DoGE uses gradient alignment with a target development distribution. Compact local adaptations are labeled explicitly; paper-scale reproductions and competitive tuning remain necessary for claims against those methods. Equal final-training tokens are reported separately from total cost, including reference/proxy models, scoring and tuning.

## Layout and execution

```text
experiments/             # plans, experiment-specific code, manifests, reports
paper_latex_and_notes/   # current preprint (arxiv_2026_compression_not_special/) + superseded drafts
AGENTS.md, CLAUDE.md     # byte-identical project instructions
.cursor/rules/           # Cursor always-on rules; same policy as AGENTS.md
```

Each active experiment owns its runnable commands, frozen configuration, data provenance, deterministic checks and live results. Large corpora, checkpoints and private host receipts stay outside Git. Follow the experiment runbook rather than launching an unconstrained corpus-scale run from this overview.

## References and project materials

- [DoReMi paper](https://arxiv.org/abs/2305.10429) and [official implementation](https://github.com/sangmichaelxie/doremi)
- [DoGE paper](https://arxiv.org/abs/2310.15393) and [official implementation](https://github.com/Olivia-fsm/DoGE)
- [Aioli implementation](https://github.com/HazyResearch/aioli), [Olmix](https://arxiv.org/abs/2602.12237), [On-Policy Mix](https://arxiv.org/abs/2605.15220): relevant modern comparisons, currently researched rather than reproduced
- [Earlier literature notes](experiments/00_related_work/README.md), containing historical claims that require source verification
- [Paper workspace](https://www.overleaf.com/project/6861da6f7c236a3466d7e749), [slides](https://docs.google.com/presentation/d/1XoQ24_KofQUOeSxLE_lNVjYAw0lMtsm9spF6ertwL7s/edit), [research journal](https://docs.google.com/presentation/d/1cI569bcyQpxB66MUnflvBBXJKxe26GDodLig1xQ1iEI/edit)

Project contributors: Brando Miranda, Elyas Obbad and Sanmi Koyejo.
