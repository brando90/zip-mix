# Experiment 12 PREREG: final synthesis of the Zip-Mix main hypothesis

Committed 12-13-2026 at about 7:00 PM PST. The synthesis results.md had not been written yet. Exp11 (second targets) was running and had no results.

## Question
Do the receipts on main confirm, refute, or leave inconclusive the main hypothesis? The hypothesis: a small validation set can choose a pretraining mixture by compression alignment (Zip-Mix, a gzip-NCD score) before expensive training, and beat token-proportional sampling, DoReMi and DoGE at competitive cost. Q2 (Goldilocks) is the secondary claim: mid-compressibility bins B4–B5 beat high-compressibility bins B6–B7.

## Inputs (no new training)
Exp02 L1–L3, Exp04 expt_v1/v2/v3, Exp08, Exp09, Exp10, and Exp11 if it finishes. Every headline number is recomputed from the raw JSON/CSV by an independent script, and two external reviewers (Cursor, Gemini) read it.

## Decision rule (fixed before writing results)
The main hypothesis has three parts:
- (a) Alignment-guided reweighting beats token-proportional sampling on the target.
- (b) It beats or improves DoGE without breaching the +0.010 nats/token broad guard.
- (c) The gain is specific to compression: Zip-Mix beats a non-compression scorer (TF-IDF), and CR-bin reweighting beats domain matching.

Verdicts:
- **CONFIRMED** if (a), (b) and (c) all hold.
- **REFUTED (as stated)** if (c) fails, or if (b) fails on the broad guard.
- **PARTIAL** for a generic validation-alignment version if (a) holds.
- **INCONCLUSIVE** if the key contrasts have CIs that include 0.

Q2 is **REFUTED** unless a mid-band peak survives length control and non-topical references.

## Prediction
The main hypothesis will be REFUTED as stated, because compression is not special (Exp09 P3 tie with TF-IDF; domain-bin gives no gain over domain-matched). A PARTIAL holds for generic within-domain validation alignment, which is robust on PubMed. Q2 will be REFUTED. Exp11, if done, will show the within-domain alignment gain on at least one non-PubMed target, with TF-IDF again matching Zip-Mix.
