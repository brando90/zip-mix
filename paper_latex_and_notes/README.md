# paper_latex_and_notes

- **Current ICML 2027 manuscript (`12-28-2026`, `1,210` completed training runs, 4 vector figures):** [icml_2027_compression_not_special/](icml_2027_compression_not_special/) — *"Compression Alignment Is Not Special: Mechanistic, Controlled, and Non-Repeating Evidence on Validation-Guided Pretraining"*. Built PDFs: `main.pdf` (camera-ready, 12p, strict 8p body) and `icml2027_anon.pdf` (double-blind anonymized, 12p, 0 leaks). Verified via `verify_numbers.py` against all frozen JSON receipts (Exps 14, 16–22 + OS CPU microbenchmark). Honest venue & award audit: [HONEST_ICML2027_READINESS_ASSESSMENT_12-28-2026.md](icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-28-2026.md).
- **Combined chronological technical report (Rule 93, `13` results, `16` pages):** [mega_tech_report.pdf](mega_tech_report.pdf) (rebuilt via `python3 ~/agents-config/skills/mega-tech-report/scripts/build_mega_report.py --latex-dir paper_latex_and_notes`).
- **Earlier arXiv preprint (`12-14-2026`, Exps 02–16):** [arxiv_2026_compression_not_special/main.pdf](arxiv_2026_compression_not_special/main.pdf).
- **Superseded historical drafts (do not submit):** `DMLR_2026_CompelZipMix/` and `ICLR_2025_CompelZipMix/`.

Build ICML 2027 PDFs:
```bash
cd paper_latex_and_notes/icml_2027_compression_not_special
python3 scripts/make_figures.py
python3 verify_numbers.py
latexmk -pdf main.tex && latexmk -pdf icml2027_anon.tex
```
