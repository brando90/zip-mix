# Honest ICML 2027 readiness and award assessment, 12-31-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/paper_latex_and_notes/icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-31-2026.md>

**As of 12-31-2026 15:08 CST.** Experiment 25B is complete. The [final analysis](../../experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md) validated 25/25 runs plus the unmodified base. The study missed the registered minimum gain, so the submission hold remains.

## Verdict

**ICML 2027 main track: 5/10, hold. Award: NO.** The true archival target remains Transactions on Machine Learning Research (TMLR) at about 7/10 after revision. These scores are editorial judgments.

The paper is not ready to submit to ICML 2027. The descriptive loss-tolerance reanalysis still passes on PubMed only (gzip minus Data Selection with Importance Resampling, five paired seeds: PubMed +0.001125 nats/token, paired 95% interval [−0.002942, +0.005192], Holm p = 0.01390 against −0.005; Legal −0.002886 [−0.006220, +0.000448], Holm p = 0.07657). The joint 1/2 result is unchanged. Article continued pretraining still does not establish a biomedical question-answering gain.

Increasing the share of biomedical questions from 5% to 50% improved accuracy on all five paired seeds. The mean gain was 1.173 percentage points (paired 95% interval [+0.914, +1.433], seed and item 95% interval [+0.481, +1.877]). The positive control required at least 1.5 points on average. Neither comparison with a lexical selector establishes a gzip advantage.

An award paper would need a clear, surprising, well-powered finding that changes practice. The current evidence is a careful negative and mixed audit at compact scale. That is not an award case.

## History of the 12-31-2026 harvest

At the 01:13 CST cutoff, Wave 4 had validated 20/25 runs plus the base, up from 0/25 at the end of Wave 3. The five importance-resampling runs were still training. The [registration](../../experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/PREREG.md) ruled out a transfer conclusion at that point.

At 14:58 CST, the [coordinator](../../experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/CKPT_wave4.md) verified the last five runs and scored the full panel under the original registration. The ICML 2027 p-hacking form answer remains **Yes**.
