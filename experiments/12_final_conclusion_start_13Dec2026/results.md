# Experiment 12: final synthesis (interim, 12-13-2026 ~7:05 PM PST)

Status: **interim**. Exp11 (second targets, 216 runs) was running on skampere1 when this was written. This file must be updated when Exp11 lands. The decision rule is frozen in [PREREG.md](PREREG.md).

## Main hypothesis (precise)
A small target validation set (64 dev blocks) can choose a pretraining mixture before expensive training, by gzip-NCD compression alignment (Zip-Mix = max over dev blocks of 1 − NCD). The claim is that this mixture beats token-proportional sampling, DoReMi and DoGE on held-out target NLL at competitive cost, and that compression alignment and compression-ratio (CR) bins are what carry the signal. Q2 ("Goldilocks"): mid-CR bins B4–B5 ([0.67, 0.80)) are better aligned and more useful than B6–B7 (≥ 0.80).

## Verdict
**REFUTED as stated. PARTIAL for a generic, not compression-specific, version. Q2 REFUTED.**

Under the frozen rule:
- (a) holds.
- (b) fails narrowly on the broad guard.
- (c) fails clearly.

Setting for all numbers: compact 5.29M-parameter CausalLM, 8.39M tokens per run, Pile with 10 domains, PubMed target. NLL is in nats/token (lower is better) on fresh eval_window2 (122 target blocks, 508 broad blocks). Intervals are 20k-draw paired seed-bootstrap 95% CIs, with exact sign tests.

| Part | Contrast (source) | Result | Status |
|---|---|---|---|
| (a) | within_domain_conditional − token_proportional, target (Exp04 v3 seeds 6..17; Exp08 seeds 18..25; Exp09 seeds 26..41) | −0.03718 [−0.04340, −0.03060] 12/12; −0.03680 8/8; −0.03418 [−0.03859, −0.02989] 16/16 | **Robust**, 3 independent seed sets (36 seeds) |
| (a) | ranked tilt vs shuffled ranks (Exp08 primary; Exp09 P2 on DoGE) | −0.03879 [−0.04205, −0.03524] 8/8; −0.01652 [−0.01989, −0.01279] 15/16, Holm p = 0.00104 | Ranking matters, robust |
| (b) | DoGE + 4× Zip-Mix tilt − DoGE, target (Exp09 P1) | −0.01847 [−0.02286, −0.01382], 16/16, Holm p = 9.2e-5 | Target gain over DoGE |
| (b) | same, broad guard (Exp09) | +0.00893 [+0.00589, +0.01190]; CI upper > +0.010 guard | **Fails guard** (narrowly): verdict PARTIAL_target_gain_with_broad_cost |
| (b) | CR-bin Zip-Mix (zipmix_domain_bin) − DoGE (Exp09; Exp04 v2) | target −0.00728 (sign p = 0.21, 11/5); broad +0.27978 [+0.27439, +0.28514] 16/16 (v2: +0.27588) | Does not beat DoGE; large broad cost |
| (c) | Zip-Mix tilt − TF-IDF tilt, same 64 dev blocks (Exp09 P3) | +0.00211 [−0.00194, +0.00588] | **Tie**: compression not special |
| (c) | zipmix_domain_bin − domain_matched_zipmix (Exp09; v2; v3) | +0.00017 [−0.00286, +0.00357]; −0.00130 (p = 0.69); −0.00036 (p = 0.77) | **CR bins add nothing** beyond domain matching (3 replications) |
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
- On top of DoGE it adds about 0.018 nats/token on the target.

Not robust, or not supported:
- That compression is the special ingredient. TF-IDF ties it.
- That CR bins carry signal. They do not beyond domain identity.
- That any variant beats DoGE without broad cost. The tilt costs +0.009 broad, with a CI that crosses the guard.
- Q2.
- Generality beyond one PubMed target (pending Exp11).
- Scale: 5.3M parameters, 8.4M tokens, data repeated about 0.6 epochs over a 13.2M-token pool.
- The seed CIs hold the 122 eval blocks fixed. Block-clustered CIs have not been computed.

## Cost
Each Exp09 run took about 27 s (static) or about 66 s (DoGE-based) on one A100. The Exp09 total was about 1.25 GPU-hours. Zip-Mix scoring is CPU-only and takes minutes. So cost is competitive. Cost was never the problem.

## QA
- Design QA: Cursor (cursor-agent) and Gemini (agy) reviewed Exp09/10/11 before results.
- Results QA: both reviewers independently called the main hypothesis REFUTED as compression-specific (PARTIAL as generic within-domain tilt) and Q2 REFUTED. Both said headline numbers match receipts.
- Errata from results QA, fixed in 78ac2d3:
  - The Exp09 cost (1.8 → about 1.25 GPU-hours).
  - The Exp08 comparator label.
  - "max beats mean" softened.
  - The Exp10 Zip-Max ratio qualified for DCLM.
- Independent recompute: Exp09 qa_recompute.py matches analysis.json, and analyze.py reproduces analysis.json byte-exactly. Exp10 qa_recompute max abs difference = 0. Exp02/04/08 numbers are quoted from their audited results.md.

## Publishability
Reviewer consensus (Cursor and Gemini agree):
- **arXiv: yes, as a negative/clarifying preprint.** It must lead with both refutations and the generic within-domain alignment result. Endorsement: cs.LG requires endorsement only for first-time submitters in the category. Brando already has cs.LG preprints (e.g., ZIP-FIT), so he should be auto-endorsed. Confirm in the arXiv account before submitting.
- **Stanford SDR (sdr.stanford.edu, indexed in SearchWorks with a PURL/DOI): yes.** Self-deposit as a technical report once a corrected PDF exists. There is no peer-review bar.
- **Negative-results workshop (e.g., ICBINB "I Can't Believe It's Not Better"): yes.** It fits the format well.
- **TMLR: not yet.** It needs at least one more target (Exp11) or ideally 3, a non-repeating scale-up (≥ 100M parameters, ≥ 1B tokens), block-clustered CIs, and a TF-IDF-on-DoGE comparison (in Exp11).

## Paper-draft check (paper_latex_and_notes/)
- DMLR_2026_CompelZipMix and ICLR_2025_CompelZipMix are **not usable as is**. The abstract still has placeholders ("X-parameter proxy", "Y pp", "X× faster"). It claims ZipMix-Static beats uniform and transfers to 10×/100× models, which no receipt supports. It frames CR buckets as the mechanism, which the evidence refutes.
- mega_tech_report.pdf (from 11-30, Exp04 v2) predates Exp08–Exp11.
- The repo README closing section still headlines the v1 result. It needs rewriting to the verdict above.

## Remaining steps (ordered)
1. Finish Exp11 and fold it in here, including the doge_tfidf_tilt4x arm.
   - Analyze with analyze.py (refuses a verdict without all 108 cells per target).
   - Run an independent recompute.
   - Commit results.md.
2. Add block-clustered (seed × block) bootstrap CIs to the Exp09/Exp11 headline contrasts.
3. Rewrite the paper as a negative/clarifying report. Proposed title direction: "Compression alignment is not special: within-domain validation alignment helps, CR bins do not".
   - Replace the abstract.
   - Drop the dark-matter scaling section.
   - Use the Exp09/10/11 tables.
   - Related work: ZIP-FIT, DoGE, DoReMi, DSIR, RegMix, perplexity/embedding-based selection.
4. Update the repo README to the final verdict.
5. Build the PDF, deposit it in SDR, and post it to arXiv (cs.LG, maybe cs.CL).
6. Optional for TMLR:
   - A third target.
   - A topic-filtered L3 non-topical reference.
   - A non-repeating scale-up at ≥ 100M parameters / ≥ 1B tokens comparing DoGE, DoGE+TF-IDF and DoGE+Zip-Mix, on SNAP.
