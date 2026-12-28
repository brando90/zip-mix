# Experiment 12: final synthesis (12-13-2026, updated ~7:40 PM PST with Exp11)

Status: **final for this round**. Exp11 (two new targets, 216/216 runs) is included. The decision rule is frozen in [PREREG.md](PREREG.md). The interim version was af5e1a6.

## Main hypothesis (precise)
A small target validation set (64 dev blocks) can choose a pretraining mixture before expensive training, by gzip-NCD compression alignment (Zip-Mix = max over dev blocks of 1 − NCD). The claim is that this mixture beats token-proportional sampling, DoReMi and DoGE on held-out target NLL at competitive cost, and that compression alignment and compression-ratio (CR) bins are what carry the signal. Q2 ("Goldilocks"): mid-CR bins B4–B5 ([0.67, 0.80)) are better aligned and more useful than B6–B7 (≥ 0.80).

## Verdict
**REFUTED as stated. PARTIAL for a generic, not compression-specific, version. Q2 REFUTED.**

Under the frozen rule:
- (a) holds.
- (b) holds on the 2 new targets but fails narrowly on PubMed's broad guard.
- (c) fails on all 3 targets: TF-IDF ties Zip-Mix on PubMed and code (CIs include 0) and beats it on legal; CR bins add nothing (slightly hurt on code).

Setting for all numbers: compact 5.29M-parameter CausalLM, 8.39M tokens per run, Pile with 10 domains. The target is PubMed unless marked legal (FreeLaw + USPTO) or code (Github + StackExchange) from Exp11. NLL is in nats/token (lower is better) on fresh eval_window2 (PubMed 122 target / 508 broad blocks; legal 125 / 505; code 127 / 503). Intervals are 20k-draw paired seed-bootstrap 95% CIs, with exact sign tests.

| Part | Contrast (source) | Result | Status |
|---|---|---|---|
| (a) | within_domain_conditional − token_proportional, target (Exp04 v3 seeds 6..17; Exp08 seeds 18..25; Exp09 seeds 26..41) | −0.03718 [−0.04340, −0.03060] 12/12; −0.03680 8/8; −0.03418 [−0.03859, −0.02989] 16/16 | **Robust**, 3 independent seed sets (36 seeds) |
| (a) | ranked tilt vs shuffled ranks (Exp08 primary; Exp09 P2 on DoGE) | −0.03879 [−0.04205, −0.03524] 8/8; −0.01652 [−0.01989, −0.01279] 15/16, Holm p = 0.00104 | Ranking matters, robust |
| (b) | DoGE + 4× Zip-Mix tilt − DoGE, target (Exp09 P1) | −0.01847 [−0.02286, −0.01382], 16/16, Holm p = 9.2e-5 | Target gain over DoGE |
| (b) | same, broad guard (Exp09) | +0.00893 [+0.00589, +0.01190]; CI upper > +0.010 guard | **Fails guard** (narrowly): verdict PARTIAL_target_gain_with_broad_cost |
| (b) | DoGE + 4× Zip-Mix tilt − DoGE on new targets (Exp11 G1, seeds 42..53) | legal −0.03042 [−0.03713, −0.02358] 12/12; code −0.03437 [−0.04080, −0.02807] 12/12; Holm p 0.0029 each; broad +0.00268 [−0.00056, +0.00590] and −0.00568: **guard passes** | Generalizes to 3 targets |
| (a) | ranked vs shuffled tilt on DoGE, new targets (Exp11 G2) | legal −0.03624, code −0.03358, 12/12 each | Ranking matters on 3 targets |
| (b) | CR-bin Zip-Mix (zipmix_domain_bin) − DoGE (Exp09; Exp04 v2) | target −0.00728 (sign p = 0.21, 11/5); broad +0.27978 [+0.27439, +0.28514] 16/16 (v2: +0.27588) | Does not beat DoGE; large broad cost |
| (c) | Zip-Mix tilt − TF-IDF tilt, same 64 dev blocks (Exp09 P3) | +0.00211 [−0.00194, +0.00588] | **Tie**: compression not special |
| (c) | Zip-Mix-on-DoGE − TF-IDF-on-DoGE (Exp11 G3) | legal **+0.02351** [+0.01625, +0.03017] 1/11, Holm p 0.0127 (TF-IDF better); code −0.00269 [−0.00632, +0.00097] (tie) | **Compression is not special**; TF-IDF is equal or better |
| (c) | zipmix_domain_bin − domain_matched_zipmix (Exp09; v2; v3) | +0.00017 [−0.00286, +0.00357]; −0.00130 (p = 0.69); −0.00036 (p = 0.77) | **CR bins add nothing** beyond domain matching (3 replications on PubMed; Exp11 legal +0.00194, code +0.01002) |
| (c) | Zip-Mix max − ZIP-FIT mean (Exp09, secondary, unadjusted) | −0.00731 [−0.01181, −0.00298]; t p = 0.007, sign p = 0.077 | Weak, not Holm-tested |
| Q2 | B4–B5 − B6–B7 alignment, length-controlled L3 (Exp02) | +0.00073..+0.01260 1−NCD (53/54 draws) but monotone decline from B1–B3 (Spearman −0.728..−0.624); no mid peak; full-document CR still_refuted | **Refuted** (literal_pass_not_goldilocks) |
| Q2 | non-topical references (Exp10) | same-corpus web text reproduces median 52% of the B4–B5 > B6–B7 gap (FineWeb-EDU 96%, DCLM ~42%, Pile ~41%); fiction reverses it; under Zip-Max aggregation pooled ratio 1.07 | The remaining edge is mostly generic web-likeness |

Earlier, separate evidence points the same way:
- Exp04 expt_v1: CR-bin Zip-Mix was +0.413 worse than DoGE.
- Exp05: SFT selection. Positive shuffled/wrong-target contrasts, but below the unchanged base.
- Exp06: contrastive selection. No alignment benefit.
- Exp07 (and its second implementation): alignment-guided SFT gained +0.8 to +1.3 pp, under the 2 pp bar.

## What is robust and what is not
Robust:
- Reweighting *within* domains by alignment to a small target dev set improves target NLL by about 0.034–0.037 nats/token over token-proportional sampling. This replicated on 36 fresh seeds.
- The rank ordering matters: shuffled ranks lose.
- On top of DoGE it adds 0.018 (PubMed), 0.030 (legal) and 0.034 (code) nats/token on the target, 40/40 seeds. The broad cost is within the +0.010 guard on the two new targets.
- The within-domain gain over token-proportional also holds on the new targets: −0.032 (legal) and −0.030 (code), 12/12 each.

Not robust, or not supported:
- That compression is the special ingredient. TF-IDF ties it on PubMed and code, and beats it on legal (Exp11).
- That CR bins carry signal. They do not beyond domain identity.
- That the tilt beats DoGE without broad cost everywhere. It passes on legal and code, but on PubMed it costs +0.009 broad, with a CI that crosses the guard.
- Q2.
- Scale: 5.3M parameters, 8.4M tokens, data repeated about 0.6 epochs over a 13.2M-token pool.
- The seed CIs hold the eval blocks fixed. Seed x block two-way bootstrap CIs are now in experiments/14_seed_block_clustered_cis_start_14Dec2026 (12-14): every target headline still excludes 0; the PubMed broad cost widens to [+0.00200, +0.01577].

## Cost
Exp11 took about 30 minutes wall clock on 2 shared A100s (216 runs). Each Exp09 run took about 27 s (static) or about 66 s (DoGE-based) on one A100. The Exp09 total was about 1.25 GPU-hours. Zip-Mix scoring is CPU-only and takes minutes. So cost is competitive. Cost was never the problem.

## QA
- Design QA: Cursor (cursor-agent) and Gemini (agy) reviewed Exp09/10/11 before results.
- Results QA: both reviewers independently called the main hypothesis REFUTED as compression-specific (PARTIAL as generic within-domain tilt) and Q2 REFUTED. Both said headline numbers match receipts.
- Errata from results QA, fixed in 78ac2d3:
  - The Exp09 cost (1.8 → about 1.25 GPU-hours).
  - The Exp08 comparator label.
  - "max beats mean" softened.
  - The Exp10 Zip-Max ratio qualified for DCLM.
- Independent recompute: Exp11 qa_recompute.py max abs difference vs analysis.json = 0.0 (means, sign p, Holm p). Exp09 qa_recompute.py matches analysis.json, and analyze.py reproduces analysis.json byte-exactly. Exp10 qa_recompute max abs difference = 0. Exp02/04/08 numbers are quoted from their audited results.md.

## Publishability
Reviewer consensus (Cursor and Gemini agree):
- **arXiv: yes, as a negative/clarifying preprint.** It must lead with both refutations and the generic within-domain alignment result. Endorsement: cs.LG requires endorsement only for first-time submitters in the category. Brando already has cs.LG preprints (e.g., ZIP-FIT), so he should be auto-endorsed. Confirm in the arXiv account before submitting.
- **Stanford SDR (sdr.stanford.edu, indexed in SearchWorks with a PURL/DOI): yes.** Self-deposit as a technical report once a corrected PDF exists. There is no peer-review bar.
- **Negative-results workshop (e.g., ICBINB "I Can't Believe It's Not Better"): yes.** It fits the format well.
- **TMLR: not yet, but closer.** Exp11 supplies 3 targets and the symmetric TF-IDF-on-DoGE arm. It still needs a non-repeating scale-up (≥ 100M parameters, ≥ 1B tokens) and block-clustered CIs.

## Paper-draft check (paper_latex_and_notes/)
- DMLR_2026_CompelZipMix and ICLR_2025_CompelZipMix are **not usable as is**. The abstract still has placeholders ("X-parameter proxy", "Y pp", "X× faster"). It claims ZipMix-Static beats uniform and transfers to 10×/100× models, which no receipt supports. It frames CR buckets as the mechanism, which the evidence refutes.
- mega_tech_report.pdf (from 11-30, Exp04 v2) predates Exp08–Exp11.
- The repo README closing section still headlines the v1 result. It needs rewriting to the verdict above.

## Remaining steps (ordered)
1. Done: Exp11 (ace50de). Optional: Cursor/Gemini results review of Exp11 (only the recompute ran on it).
2. Add block-clustered (seed × block) bootstrap CIs to the Exp09/Exp11 headline contrasts.
3. Rewrite the paper as a negative/clarifying report. Proposed title direction: "Compression alignment is not special: within-domain validation alignment helps across three targets, CR bins do not".
   - Replace the abstract.
   - Drop the dark-matter scaling section.
   - Use the Exp09/10/11 tables.
   - Related work: ZIP-FIT, DoGE, DoReMi, DSIR, RegMix, perplexity/embedding-based selection.
4. Update the repo README to the final verdict.
5. Build the PDF, deposit it in SDR, and post it to arXiv (cs.LG, maybe cs.CL).
6. Optional for TMLR:
   - A topic-filtered L3 non-topical reference.
   - A non-repeating scale-up at ≥ 100M parameters / ≥ 1B tokens comparing DoGE, DoGE+TF-IDF and DoGE+Zip-Mix, on SNAP.

## 12-14-2026 addendum (outside QA of Exp11; errata)
- Cursor and Gemini reviewed the Exp11 results read-only on 12-14 (experiments/11_.../qa_results_12-14/). Both **AGREE** with this verdict under the frozen rule (REFUTED as stated; PARTIAL generic within-domain alignment; Q2 REFUTED). Earlier text implying an outside review of Exp11 receipts before 12-14 was wrong; only the recompute had run.
- Eval block counts above were PubMed's; they are now given per target.
- Nuance for (c): on legal the TF-IDF advantage is entirely the FreeLaw sub-domain (+0.089 per-domain G3), while Zip-Mix wins on USPTO (−0.041, 12/12). See Exp11 results.md errata item 6. The claim stays "compression is not special", not "lexical beats compression".
- The +0.010 guard pass on legal/code is for Zip-Mix-on-DoGE; TF-IDF-on-DoGE on legal has broad upper +0.01085.

## 12-14-2026 addendum 2: Exp13 (PubMed TF-IDF-on-DoGE fill-in, 32 fresh seeds, pre-registered in 13db32b)
- Frozen call **N1_holds_pubmed_stacked** (robust under seed x block CIs): Zip-Mix-on-DoGE − TF-IDF-on-DoGE = **+0.01264** [+0.00964, +0.01551], 3/29 seeds (TF-IDF better). This replaces the population-mass tie (Exp09 P3, +0.00211) as the PubMed DoGE-stacked comparison. With the DoGE-stacked tilt, Zip-Mix does not beat TF-IDF in aggregate on any target (PubMed and legal TF-IDF better; code tie), subject to the granularity caveat (document-level Zip-Mix vs chunk-level TF-IDF; on legal, Zip-Mix wins USPTO).
- Replication: DoGE + 4x Zip-Mix tilt − DoGE on PubMed target −0.01326 (31/32); broad +0.00978 [+0.00727, +0.01231] again over the guard. (b) stays failed on PubMed; no pooling.
- Exploratory 2x tilt: target −0.0082, broad +0.0016 [−0.0011, +0.0043]: a dose trade-off, not a gate.
- Verdict unchanged: **REFUTED as stated (compression-specific); PARTIAL generic within-domain alignment; Q2 REFUTED.** Cursor and Gemini both AGREE (experiments/13_.../qa_results/).

## 12-14-2026 addendum 3: Exp15 (~29.4M-parameter capacity check, PubMed, fixed tokens; PREREG 16dd36e)
- Frozen call **claims_survive_capacity**: C1 within-domain tilt − token-proportional −0.03665 (12/12); C2 Zip tilt on DoGE − DoGE −0.00876 [−0.01502, −0.00318] (9/3, Holm sign p 0.146, two-way CI includes 0: weak); C3 Zip-on-DoGE − TF-IDF-on-DoGE +0.01687 (0/12, TF-IDF better).
- N1 (compression not special) is stronger at 30M; TF-IDF-on-DoGE gains −0.0256 target with broad −0.0005. The Zip-Mix tilt on DoGE costs +0.0118 broad.
- Verdict unchanged: REFUTED as compression-specific; PARTIAL generic within-domain alignment (the lexical tilt is the better instance); Q2 REFUTED.

## 12-14-2026 addendum 4: Exp16 (29.5M capacity check on legal and code; PREREG ee5241e)
- Frozen calls: claims_survive_capacity on both targets. Within-domain tilt vs token-proportional: legal −0.0459, code −0.0346 (8/8 each). Zip tilt on DoGE: legal −0.0233, code −0.0396 (8/8; two-way CIs exclude 0). Zip-on-DoGE − TF-IDF-on-DoGE: legal +0.0343 (0/8, TF-IDF better), code +0.0057 (3/5; inconclusive: two-way CI crosses 0 and −0.010). Legal's advantage is again FreeLaw-only (+0.099 vs USPTO −0.029).
- Reading across Exp15/16: the within-domain gain survives a 5.6x larger model on all three targets; compression stays non-special (TF-IDF better in aggregate on PubMed and legal, inconclusive on code); the DoGE-stacked Zip-Mix gain is target-dependent at 29.5M (PubMed −0.009, legal −0.023, code −0.040), with no interaction test.
- Verdict unchanged: REFUTED as compression-specific; PARTIAL generic within-domain alignment; Q2 REFUTED (Cursor AGREE).

## 12-26-2026 addendum 5: Exps 17–20 (Mechanistic theory, 240-run matched-granularity factorial, 124M non-repeating scale-up, 0.5B CPT downstream)
- **Exp 18 (CPU, 470,208 pairs):** Theorem 1 ($1-\mathrm{NCD}_C(d,v)=I_C(d;v)/\max(C(d),C(v))$) holds to `1.11e-16` with partial Spearman `−0.66..−0.75` against $C(d)$; 65–72% of DEFLATE savings come from single-byte Huffman frequencies; 1,024-B prefix vs 128-token chunk gzip $\rho$ is only `0.14–0.32`; centroid TF-IDF concentrates `6.90×` on FreeLaw over USPTO vs `2.69×` for max TF-IDF.
- **Exp 17 (240/240 runs, 3 targets, fresh seeds `106..113`):** Resolves the prefix granularity confound on Legal (`−0.04432`, 8/8 seeds; FreeLaw `−0.0996`, 8/8), yet purely lexical **DSIR ranks #1 on all 3 targets** (`+0.02140` over chunk gzip on PubMed 8/8; `+0.01486` on code 7/8; `+0.00089` tie on legal), matched max-to-max TF-IDF ties gzip on 3/3 targets, and removing the NCD denominator (`MI gzip`) improves gzip on PubMed (`−0.00524`) and code (`−0.00831`).
- **Exp 19 (15/15 runs, 124.0M GPT-2, 200.0M unique tokens/run = 390,592 non-repeating 512-tok chunks, 0.0% rep., 1,024 target / 2,048 broad blocks):** Generic within-domain tilting improves target NLL over DoGE (`3/3` seeds; 2-way CIs exclude 0, though 3-seed paired $t_2$ CIs cross 0 on S1--S3) and lowers broad NLL relative to DoGE (`−0.00451` gzip, `−0.00689` TF-IDF). On packed 512-token chunks, `chunk_gzip_max` edges out `chunk_tfidf_centroid` (`−0.00523`, 3/0) and 10k-bucket `chunk_dsir` (`−0.00672`, 3/0), a small edge (`10–12×` smaller than DoGE's `−0.06527`) at `198–357×` higher CPU scoring cost (`6,963` vs `20–35` core-s).
- **Exp 20 (15/15 + base, `Qwen/Qwen2.5-0.5B`, 50M unique tokens, 0% rep., 5,261 MCQ items):** CPT lifts biomedical macro accuracy `+0.83 pp` over base, while `gzip`, `TF-IDF`, and `DSIR` tie to `0.00006` nats/token and `+0.00 pp [−0.56, +0.55]` downstream.
- **Overall verdict:** REFUTED as compression-specific in practice (DSIR wins 3/3 at matched 128-token scale, ties to 0.00006 nats / +0.00 pp in 0.5B CPT, and runs `200–350×` faster; the small `−0.005` edge of 512-token max gzip at 124M is reported transparently as a scale/cost trade-off); PARTIAL generic within-domain alignment now verified with 0% repetition at 124M scale; Q2 REFUTED. See ICML 2027 manuscript in `paper_latex_and_notes/icml_2027_compression_not_special/`.


## Addendum 6: Stratified Collision-Free 124M Scale-Up (Exp 21, 50/50) & Powered Native Qwen2.5 CPT (Exp 22, 15/15 + Base) (`12-28-2026`)

- **Exp 21 (`50/50` complete, 2 targets × 5 fresh seeds `210–214`, 1.5M-chunk pool, exact domain parity, `0.0%` rep.):** Resolves all Exp 19 confounds. Within-domain tilting survives `0%` repetition decisively on `2/2` targets (`5/0` seeds each: PubMed `dsir − doge = −0.02232`, `gzip − doge = −0.02140`; Legal `gzip − doge = −0.01932`, `dsir − doge = −0.01598`). Pre-registered `2/2`-target paired-$t_4$ compression bar FAILS (`0/2` targets): PubMed collision-free DSIR ranks **#1** (`U3 = +0.00092`, $t_4$ `[−0.0032, +0.0050]`, `3/2`, `708.4×` cheaper), while Legal `U3 = −0.00335` (2-way `[−0.0061, −0.0007]`, paired $t_4$ `[−0.0068, +0.0001]` crosses zero, `4/1`, `563–877×` costlier).
- **Exp 22 (`15/15` + base complete, native `Qwen/Qwen2.5-0.5B`, `60.00M` exact native Qwen tokens, 5,261 MCQ items):** Massive NLL positive control (`P0`: `100%` vs `20%` PubMed = `−0.02992` nats/token `[−0.03104, −0.02882]`, broad `+0.18620`, bio MCQ `−0.46` pp `[−1.26, +0.33]`). Within `100%` PubMed, all $4\times$ tilts move NLL by `< 0.0007` nats/token (`40×` smaller than `P0`), and **`target_only_gzip_max` ranks LAST on biomedical MCQ (`39.47%` vs `40.74%` tokprop, `40.27%` flat, `39.82%` DSIR, `39.81%` TF-IDF max)** at **`830×` higher CPU cost** than DSIR.
- **Final verdict (1,210 completed runs):** **REFUTED** as compression-specific across all tested regimes (5.29M, 29.5M, 124.0M non-repeating, and 0.5B native CPT); **SUPPORTED** for generic within-domain alignment on top of domain-level reweighting even at `0.0%` repetition (`2/2` targets, `5/0` seeds each at 124.0M), with **collision-free DSIR** matching or beating gzip at `563×–877×` lower CPU core-second cost.
