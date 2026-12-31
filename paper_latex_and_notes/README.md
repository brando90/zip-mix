# paper_latex_and_notes

- **Current ICML 2027 manuscript (`12-31-2026`, official `icml2027.sty` v2.0, `1,210` primary training runs through Experiment 22 + `25` biomedical question runs + `25` Legal hardware-replication runs, 4 Type-42 vector PDF figures):** [icml_2027_compression_not_special/](icml_2027_compression_not_special/) — *"When Does Compression Improve Validation-Guided Data Selection?"*. Built PDFs: `main.pdf` (preprint, 13p, strict 8p body + Impact & AI Disclosure on p. 9, 0 Type-3 fonts) and `icml2027_anon.pdf` (double-blind anonymized, 13p, 0 Type-3 fonts). Deterministically verified via `verify_numbers.py --self-test` (31 negative-mutation traps) and zero-leak cold-replay archive `build_anonymous_supplement.py` across Exps 10–25. Honest venue & award audit: [HONEST_ICML2027_READINESS_ASSESSMENT_12-31-2026.md](icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-31-2026.md) (superseding [12-29 assessment](icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-29-2026.md)).
- **Combined chronological technical report (Rule 93, `17` results):** [mega_tech_report.pdf](mega_tech_report.pdf) (rebuilt via `python3 ~/agents-config/skills/mega-tech-report/scripts/build_mega_report.py --latex-dir paper_latex_and_notes`).
- **Earlier arXiv preprint (`12-14-2026`, Exps 02–16):** [arxiv_2026_compression_not_special/main.pdf](arxiv_2026_compression_not_special/main.pdf).
- **Superseded historical drafts (do not submit):** `DMLR_2026_CompelZipMix/` and `ICLR_2025_CompelZipMix/`.

Build & verify ICML 2027 PDFs and anonymous supplement:
```bash
cd paper_latex_and_notes/icml_2027_compression_not_special
python3 scripts/make_figures.py
latexmk -pdf -outdir=_build main.tex && cp _build/main.pdf main.pdf
latexmk -pdf -outdir=_build icml2027_anon.tex && cp _build/icml2027_anon.pdf icml2027_anon.pdf
python3 verify_numbers.py --self-test
python3 build_anonymous_supplement.py
```
