# Honest ICML 2027 readiness and award assessment, 12-31-2026

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/paper_latex_and_notes/icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-31-2026.md>

**As of 12-31-2026 01:13 CST.** Wave 4 harvested Experiment 25B. This note answers: is the paper ready to submit to ICML 2027, and is it an award paper?

## Verdict

**ICML 2027 main track: 5/10, hold. Award: NO.** The true archival target remains Transactions on Machine Learning Research (TMLR) at about 7/10 after revision. These scores are editorial judgments.

The paper is not ready to submit to ICML 2027. The descriptive loss-tolerance reanalysis still passes on PubMed only (gzip minus Data Selection with Importance Resampling, five paired seeds: PubMed +0.001125 nats/token, paired 95% interval [−0.002942, +0.005192], Holm p = 0.01390 against −0.005; Legal −0.002886 [−0.006220, +0.000448], Holm p = 0.07657). The joint 1/2 result is unchanged. Article continued pretraining still does not establish a biomedical question-answering gain.

Experiment 25B is the remaining decisive test. At the minute-45 cutoff, 20/25 training cells plus the unmodified base had validated receipts. The five missing cells are the lexical-importance arm. The registration forbids a transfer conclusion on partial cells. Until Q0–Q2 are scored on 25/25, a reviewer can still say the downstream comparison has no positive control.

An award paper would need a clear, surprising, well-powered finding that changes practice. The current evidence is a careful negative and mixed audit at compact scale. That is not an award case.

## What Wave 4 changed

Wave 3 left 0/25 training cells complete. Wave 4 validated 20/25 cells and the base against the frozen pool digest, software versions, token counts and evaluation arrays. No new registration was required because no new data were generated and no new final test was run. The existing [Experiment 25 registration](../../../experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/PREREG.md) remains the freeze. The ICML 2027 p-hacking form answer remains **Yes**.

## #1 blocker for the next wave

Finish the five `bioqa_50_dsir_tilt4x` cells, harvest 25/25 plus base, then run the registered analysis. Harvest command: [CKPT_wave4.md](../../../experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/CKPT_wave4.md).
