# paper_latex_and_notes

**Current preprint (12-14-2026):** [arxiv_2026_compression_not_special/](arxiv_2026_compression_not_special/) — "Compression Alignment Is Not Special: A Pre-Registered Negative Result on Validation-Guided Pretraining Mixtures". Built PDF: arxiv_2026_compression_not_special/main.pdf. Uses only receipts from experiments 02, 04, 08–14 (numbers traceable to results.md / analysis.json / experiments/14 clustered CIs).

**Superseded drafts (do not submit):** DMLR_2026_CompelZipMix/, ICLR_2025_CompelZipMix/ and mega_tech_report.* contain placeholder numbers ("X-parameter proxy", "Y pp"), claims no receipt supports (ZipMix-Static beats uniform, 10x/100x transfer) and frame CR buckets as the mechanism, which Exp09–13 refute. Kept for history only.

Build: `cd arxiv_2026_compression_not_special && latexmk -pdf main.tex` (or pdflatex, bibtex, pdflatex x2).
