# paper_latex_and_notes

- **Current ICML 2027 manuscript (12-26-2026, 1,145 training runs, 4 vector figures):** [icml_2027_compression_not_special/](icml_2027_compression_not_special/) — *"Compression Alignment Is Not Special: Mechanistic, Controlled, and Non-Repeating Evidence on Validation-Guided Pretraining Mixtures"*. Built PDFs: `main.pdf` (camera-ready) and `icml2027_anon.pdf` (double-blind anonymized, `<= 8` pages main body + Impact Statement + References + Appendix). Verified via `verify_numbers.py` against all frozen JSON receipts (Exps 02–20).
- **Earlier arXiv preprint (12-14-2026, Exps 02–16):** [arxiv_2026_compression_not_special/main.pdf](arxiv_2026_compression_not_special/main.pdf).
- **Superseded historical drafts (do not submit):** `DMLR_2026_CompelZipMix/`, `ICLR_2025_CompelZipMix/`, and `mega_tech_report.*` predate Exps 09–20 and are kept for history only.

Build ICML 2027 PDFs:
```bash
cd paper_latex_and_notes/icml_2027_compression_not_special
python3 scripts/make_figures.py
python3 verify_numbers.py
latexmk -pdf main.tex && latexmk -pdf icml2027_anon.tex
```
