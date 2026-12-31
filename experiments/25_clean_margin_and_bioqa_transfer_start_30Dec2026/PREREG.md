# Experiment 25 — Clean loss margins and biomedical transfer, 12-30-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/PREREG.md>

**TLDR:** Test whether a cheaper lexical selector loses less than 0.005 nats per token to gzip on two cleaned targets. Separately test whether five matched training seeds show a downstream benefit when training on biomedical questions. Freeze before any new pool preparation, scoring, training or final test in this study.

## Scope and disclosure

As of 12-30-2026 the authors have seen Experiments 21–24 at 0cc9b60, including full-set effects and the first Legal clean analysis. A is a conditional reanalysis of known data. B uses the source specification of Experiment 23, whose first pool and score summaries were seen. That pool did not check all packed data. No downstream B training results were seen. This is a separate compute and software variant for 16 GB cards. Neither track overwrites or retroactively completes an earlier registration.

**ICML 2027 form answer — Yes.** The paper includes analyses of newly generated synthetic and simulated data, including randomized compression controls and sampling experiments, as well as new model-training measurements. The present study uses existing public texts, benchmark answers and archived predictions, plus newly sampled training schedules and model outputs. There are no new human participants, human labels, model judges or model-written annotations here. This is a time-stamped repository plan. No anonymous public registry deposit is claimed. Leave the optional registry URL empty absent a verified anonymous record. Report all failures and deviations separately.

## A. Can a practically important gzip improvement be excluded?

Recompute the incomplete Experiment 24 A audit on the original arrays. Use all 25 runs each for PubMed, Legal and the second Legal hardware run (five arms, seeds 210–214), and all 15 paired Qwen runs (five arms, 310–312) plus base. Never count duplicate Legal seeds twice. Use the same 1,500,000 GPT-2 and 493,141 Qwen training blocks, 64 development blocks per target, and full 512-token decoding. Exclude evaluation blocks with an exact match or normalized word 13-gram shared with training or development. Exclude benchmark items with full-text 13-gram, question or question-plus-choice 8-gram or short-question hits under the Experiment 24 index. Report overlap counts, all seven U and six P contrasts and the original conjunctive thresholds (absolute shift at most 0.0010 nats/token and 0.30 percentage points, zero significant paired gzip wins on the two primary targets). Preserve any missed clause. Use the original per-seed paired Student intervals and 20,000-draw paired seed-by-block or seed-by-item percentile intervals, stratified by benchmark for macros. No selection on these descriptive comparisons.

Primary difference D is gzip maximum minus Data Selection with Importance Resampling (DSIR-style, exact unigrams and 131,072 hashed bigram bins) held-out target negative log-likelihood, nats/token, negative favors gzip. Average the same retained blocks within each seed, then weight five seeds equally. Test H0 mean D <= −0.005 against > −0.005 by one-sided paired Student t with 4 degrees of freedom separately on PubMed and primary Legal. This author-chosen loss tolerance is about 0.5% perplexity, a deployment trade-off given scoring expense, not a community standard. Holm correction across the two tests at family alpha 0.025. Both must pass for a joint claim. Report two-sided 95% paired intervals, 20,000-draw two-way intervals, raw and adjusted p and a descriptive worst loss compatible with the paired interval. Hardware Legal is sensitivity only. Missing arms or seeds invalidate the corresponding inference. This does not establish equivalence, transfer across domains or absence of smaller effects.

## B. Biomedical multiple-choice positive control and conditional comparison

Use Qwen/Qwen2.5-0.5B (base, no instruction template), PyTorch 2.6.0+cu124, Transformers 4.51.3, datasets 3.6.0, bfloat16, gradient checkpointing on RTX A4000, microbatch 4 accumulated 8 times. This matches the recent 16 GB training route. Experiment 23 specified a different platform and microbatch. Use its five arm names and schedule algorithm, including seed offsets 40000 and 40001. Seeds 320, 321, 322, 323, 324 crossed with all five arms plus one unmodified base. No other model, tuning, early success stop, replacement seed or pooled hardware. Run only on free devices. Leave unfinished cells in the denominator. Same-cell recovery allowed for an infrastructure failure with identical inputs.

Prepare a new pool with seed 20261228. Use MedMCQA train and PubMedQA artificial, at most 65,000 packed blocks per source. Training formats, with literal newlines, are

```
Question: {question}
Options: (A) {opa} (B) {opb} (C) {opc} (D) {opd}
Answer: {correct answer text}
Explanation: {first 1200 explanation characters}
```

Omit missing MedMCQA explanations. PubMedQA uses

```
Abstract: {first 1200 characters of joined contexts}
Question: {question}
Answer: {final decision}
Explanation: {first 800 long-answer characters}
```

Filter against all 5,261 benchmark items using normalized questions (contiguous words for short questions of at least three characters), question and question-with-options 8-grams, and 13-grams of context and full text. Use separate source-document buffers, 32 development and 512 target test blocks per source. Check the packed blocks too. Remove training and broad-pool hits against the benchmark or development/target index, then exclude overlapping broad evaluation rows. Preserve counts and hashes. Reject an incomplete manifest or insufficient training quota. These checks do not detect paraphrases.

Five arms are tokprop_5pct (flat 5%), bioqa_50_flat and bioqa_50_{gzip_max,tfidf_cent,dsir}_tilt4x (50% with fourfold within-source rank tilt). Use equal source quotas within biomedical data, unrestricted uniform draw from retained broad rows without replacement, and 64 development blocks for maximum gzip similarity, centroid term frequency–inverse document frequency or DSIR-style scoring with exact unigrams, 131,072 hashed bigrams and smoothing 0.01. Verify no repeated row and identical counts across 50% arms. Use AdamW (0.9, 0.95), weight decay 0.1, gradient clipping 1, peak 0.00002, 5% linear warmup rounded down and cosine decay toward 10%. Each cell gets 1,831 updates of 32 × 512 tokens = 29,999,104 tokens. Report scoring cost separately.

Use the exact deterministic evaluation in Experiment 20 eval_downstream.py at 0cc9b60. PubMedQA labeled (1,000) uses `Abstract: {context}\nQuestion: {question}\nAnswer:` with yes/no/maybe. MedMCQA validation (1,000), MMLU biomedical (1,089) and ARC-Challenge test (1,172) use `Question: {question}\nAnswer:` and dataset answer texts. HellaSwag validation (1,000) uses the context and alternative endings. Prefix each choice by one space. No generation, sampling, temperature, beams or examples. Tokenize prompt and choice separately without special tokens. Keep rightmost prompt within 512 tokens, maximize mean conditional choice log probability, first maximum wins.

Higher accuracy is better. Average each of the first three benchmark accuracies equally in percentage points, then average seeds. Q0 = 50% flat minus 5% flat. Q1 and Q2 = gzip minus DSIR and gzip minus centroid. Use two-sided paired 95% Student t intervals over five seeds and 20,000-draw two-way percentile intervals (seed 0, same sampled seeds across benchmarks, independently resampled items within benchmark). Q0 must reach +1.5 points, all five positive, both lower limits above zero. Only then consider a gzip advantage, requiring positive lower limits by both methods for both Q1 and Q2. Additionally require Holm-adjusted one-sided paired t p < 0.025 against zero for each claimed contrast across Q0–Q2. Together with A this bounds family error at 0.05. Report all other outcomes, including general macro, individual benchmarks, loss, base and tilted-minus-flat contrasts, descriptively. No conclusion on partial cells. No pooling with Experiment 23.

## Secondary data integrity check

For the staged Code experiment, reuse only the frozen development and target blocks and scores after hash checks. Mask the existing broad evaluation set against all training and development blocks by exact row or word 13-gram. Record retained denominators and any integrity failure. This is a deterministic census, with no hypothesis test or Code training in Experiment 25.
