# Multi-Family Adversarial `agy` QA Log (12-26-2026)

This folder preserves the full read-only adversarial Area Chair QA transcripts run via `agy` across two independent model families (`gemini-4-neon-xhigh` and `claude-opus-5-5-high`) on the ICML 2027 manuscript in `paper_latex_and_notes/icml_2027_compression_not_special/`.

## Round 1 (Parallel Cross-Family Adversarial Audit on Commit `c80c6bb`)

- **Prompt:** [`qa_prompt.txt`](qa_prompt.txt)
- **Reviewer 1 (`gemini-4-neon-xhigh`):** [`qa_agy_gemini_neon_xhigh.txt`](qa_agy_gemini_neon_xhigh.txt) — Score **4/10** as-is (`<5%` ICML acceptance as-is; `35–45%` after P0/P1 fixes; `65–75%` after P2 GPU reruns; `<1%` Outstanding Paper).
- **Reviewer 2 (`claude-opus-5-5-high`):** [`qa_agy_claude_opus_5_5_high.txt`](qa_agy_claude_opus_5_5_high.txt) — Score **3/10** as-is (`~5%` ICML acceptance as-is; `~10–15%` after text fixes; `20–30%` after decisive GPU rerun; `<1%` Outstanding Paper).

### Every P0/P1 Item Resolved Before Round 2
1. Fixed `$512\times$` chunks-vs-tokens typo (`200.0M non-repeating tokens/run = 390,592 unique 512-token chunks`) across `body.tex`, `experiments/README.md`, and `experiments/12_.../results.md`.
2. Fixed `"3.75B unique tokens"` -> `"3.75B non-repeating tokens processed from a shared 307.2M-token pool (0% within-run repetition)"` and clarified Exp. 20's GPT-2 chunk budget prior to Qwen2.5 re-tokenization.
3. Fixed Exp. 19 DoGE proxy size (`30M` -> `44.9M`, `44,881,408` params).
4. Ran a dedicated CPU framing/header null control (`experiments/18_.../run_framing_control.py` -> `results/framing_null_control.json`) quantifying `27.4–27.7 B` of `zlib` (`wbits=15`) container + dynamic Huffman-tree amortization on zero-MI i.i.d. ASCII pairs; reported both median (`64.7–71.7%`) and mean (`41.5–58.1%`) raw `Z_HUFFMAN_ONLY` fractions alongside net excess DEFLATE savings (`+3.02` to `+10.17 B`).
5. Downgraded `"Theorem 1"` -> `"Proposition 1"` with explicit $C(d)\le C(v)$ and $I_C \le 0$ boundary regimes and discrete monotonicity.
6. Retitled and reframed manuscript honestly to match Exp. 19 (`Is Compression Alignment Special for Validation-Guided Pretraining? Rarely, Slightly, and at 200--350x CPU Cost`), disclosing all 4 Exp. 19 confounds (10k-bucket DSIR hash collisions on 50,257 vocab, 65.1% global ES saturation compressing tilt to `~1.6×` and target share `30.05% -> 24.3–24.7%`, missing `tfidf_max`, and 3-seed paired $t_2$ CIs crossing zero on S1–S3).
7. Fixed Table 4 (separated Macro arm means from Item-Pooled contrasts, filled all arm Broad NLL values, added contrast Broad NLL `+0.00092` to `+0.00208` and General CIs, fixed MMLU-Bio `+1.22 pp`, max pairwise NLL gap `0.00008`, `±0.5–0.7 pp` half-widths, and disclosed Exp. 20's null positive control `DoGE - tokprop = +0.08 pp [-0.42, +0.56]`).
8. Added Appendix D (`Pre-Registered Predictions vs. Outcomes and Protocol Deviations`) disclosing every failed prediction (`T2`, `P3`, `M5/M7`, `S1/S2`, `S3/S4`) and every design deviation (`bf16->fp32`, `250M->200M`, `1M->600k` pool, `5,000->2,449` chunks, macro->pooled, `S5` relabeling), plus the Exp. 17 Holm–Bonferroni sign-test floor (`min p = 0.0547 > 0.05`) and Exp. 17 dense SHA-256 backfill receipt note.
9. Switched to author-year `natbib` (`[round]`), `times` 10pt ICML-matching 2-column geometry, left-margin line numbers in `icml2027_anon.tex`, expanded `refs.bib` to 34 verified entries, removed `"Zip-Mix"` and `"documented in the repository"` under `\ifanon`, redrew all 4 vector PDF figures (100% receipt-backed, zero label/title overlaps, verified visually via `pdftoppm`), and hardened `verify_numbers.py` (single-line cell-aligned checks + regression guards).

## Round 2 (Confirming Audit)

- **Prompt:** [`qa_prompt_round2.txt`](qa_prompt_round2.txt)
- **Reviewer (`claude-opus-5-5-high`):** [`qa_agy_round2_claude_opus_5_5_high.txt`](qa_agy_round2_claude_opus_5_5_high.txt)
- **Verdict:** **Zero P0 defects remain**; every Round-1 P0/P1 item verified resolved; `verify_numbers.py` passes; ICML 2027 Main Track **5/10 (25–30% acceptance)**, **TMLR ~85% ready**, Outstanding Paper **`<1%`**. Final Round-2 P2 polish (filling Exp. 20 arm Broad NLL in Table 4, dropping empty column, tightening `check_row` single-line matching, harmonizing Appendix D wording) was applied immediately before final commit.

## Optional P2 GPU Roadmap (Requires Human Approval Before Launch)
To push ICML 2027 Main Track competitiveness from `5/10` (borderline) to `6–8/10` (solid accept), both reviewers converged on two follow-up GPU studies (~22–40 L40S GPU-hours):
1. **Exp. 19 v2:** $\ge 5$ seeds, $\ge 2$ targets (PubMed + Legal or Code), $\ge 1.5$M-chunk pool (`<= 25%` sampling fraction), per-domain stratified ES without replacement, matched `chunk_gzip_max`, `chunk_tfidf_max`, `chunk_tfidf_centroid`, and collision-free DSIR ($\ge 100$k hash buckets).
2. **Exp. 20 v2:** Native-tokenized `200–500M` token CPT on a domain shift where `DoGE - tokprop` clears a powered positive control ($\ge +1.5$ pp, CI $> 0$).


## Round 3 (Post-Exp. 21 50/50 & Exp. 22 15/15+Base Adversarial Audit on Commit `462efc5`, `12-28-2026`)

- **Reviewer 1 (`gemini-4-neon-xhigh`):** [`qa_agy_round3_gemini_neon_xhigh.txt`](qa_agy_round3_gemini_neon_xhigh.txt) — Exhaustive 138-line audit; scored **4.5/10** as-is due to 4 P0 defects and **6.0–6.5/10 (35–45% ICML Main Track, 92–95% TMLR, <0.5% Outstanding Paper)** after P0+P1 fixes.
- **Reviewer 2 (`claude-opus-5-5-high`):** Blocked by third-party quota (`RESOURCE_EXHAUSTED 429`, resets in 108h); Round 2 preserves the full `claude-opus-5-5-high` cross-family review.

### Every Round-3 P0/P1/P2 Item Resolved
1. **[P0-1] Anonymity leak fixed:** Removed `Sherlock` and `mercury2` from Appendix C (replaced with anonymous GPU hardware descriptors) and added both to `verify_numbers.py` regression guards + `icml2027_anon.pdf` `pdftotext` checks.
2. **[P0-2] Occluded legends & clipped labels fixed:** Moved Fig. 1(b), Fig. 3(a)–(b), and Fig. 4(a)–(b) legends clear of data/text (`bbox_to_anchor` above Fig. 4 panels), shortened axis labels, widened `w_pad`, and visually verified every rendered page via `pdftoppm`.
3. **[P0-3] Timing receipts reconciled:** Removed unbacked `877×` / `20,716.7` numbers; anchored all text/figures/README strictly to committed JSON receipts (`563–830×` vs. DSIR, `189–204×` vs. TF-IDF) and explicitly disclosed `wall × 32` decode/dispatch inclusion and naive per-pair `zlib` without `compressobj.copy()` caching.
4. **[P0-4 & P1-2] Exp. 22 disclosure & pre-registered macro $t_2$ CIs:** Switched Table 4 & Fig. 4(b) to pre-registered macro-averaged contrasts + paired $t_2$ 95% CIs (including NLL $t_2$ CIs), disclosed Seed 311's mid-seed `transformers` switch (`5.27.1 → 4.51.3`, `0.000000` 0-step NLL parity), updated Table 8 to `Mixed (NLL ok; MCQ inverted/null)` with all Exp. 22 deviations (`1,913` broad blocks, `151,665` vocab, no `tfidf_centroid`).
5. **[P1-1, P1-3, P1-4, P1-5, P2]:** Fixed all 10/14 Table 3 broad-NLL bolding cells, explicitly noted gzip's `-0.0066` PubMed broad edge and `-0.0107` Legal centroid-TF-IDF edge, softened Exp. 19→21 causal wording (disclosing DSIR `alpha: 1.0 → 0.01`), qualified Exp. 18's framing null with $-\mathrm{JS}(P_x\|P_y)$, hardened `verify_numbers.py`, fixed `+0.0101` / `-0.0345` 1-ULP roundings, updated `main.tex` date to `December 28, 2026`, and trimmed the Abstract.

## Round 4 (Dual-Family Post-Microbenchmark & Pre-Launch Code/Paper Audit on Commit `f6d3fbb`, `12-28-2026`)

- **Prompt:** [`qa_prompt_round4.txt`](qa_prompt_round4.txt)
- **Reviewer 1 (`personal-codex`, `gpt-6-astra` / Codex `high`):** [`qa_codex_round4.txt`](qa_codex_round4.txt) — Verdict: **5.0/10 (`20–30%`)** ICML 2027 Main Track today (`6.0–6.5/10`, `40–55%` post-runs); **TMLR `65–75%`** today (`80–90%` post-runs); Award **`<0.1%` / `<0.3%`**.
- **Reviewer 2 (`agy`, `gemini-4-carbon-high`):** [`qa_agy_round4_gemini_carbon_high.txt`](qa_agy_round4_gemini_carbon_high.txt) — Verdict: **5.5–6.0/10 (`28–38%`)** ICML 2027 Main Track today after page-8 fix (`6.5–7.0/10`, `50–62%` post-runs); **TMLR `90–95%`** today; Award **`<0.1%` / `<0.3%`**.

### Every Round-4 P0/P1/P2 Item Resolved
1. **[P0-1] ICML 8-page main-body limit fixed:** Pulled `Table 4` (`\begin{table*}[t]`) ahead of Section 6 and added `\clearpage` before `\section*{Impact Statement}` so all main prose, figures, and tables end strictly on Page 8 and Impact Statement + References begin on Page 9 (verified via `pdftotext` on both `icml2027_anon.pdf` and `main.pdf`).
2. **[P0-2] Exp. 21/22 CPU cost framing & 128-token OS CPU microbenchmark:** Reported elapsed wall ratios (`17.6–25.9×`) alongside nominal core-s ratios (`189–830×`) and the controlled single-threaded 128-token (`seq_len=129`) OS CPU microbenchmark (`789.0×` vs. DSIR, `107.2×` vs. TF-IDF; `compressobj.copy()` `22.6%` slower / `0.82×` speedup = `967.6×`), and updated Fig. 4(a) to a consistent DSIR baseline.
3. **[P0-3] Exp. 23 pre-launch decontamination & pipeline bugs fixed:** Lowered short-question threshold from `15` to `3` chars (catching `"What is ATP?"`), added template-invariant 13-gram indexing (question-only, prompt+choices, context), switched to document-disjoint chunk packing in isolated buffers, added `--broad-pool-dir` broad-pool decontamination (`clean_broad_indices.npy`), enforced exact 50/50 sub-domain quota assertions, and added `model.train()` in `train_exp23.py` and `train_exp22.py`; covered by 3 unit tests in `test_exp23.py`.
4. **[P0-4] Exp. 21 `code_qa` cross-subdomain & buffer-bleed decontamination fixed:** Switched `prepare_code_qa_split.py` to standalone 1-block-per-document packing (zero cross-doc bleed), raised default `--cand-per-domain` to `1600`, implemented two-pass global `select_globally_disjoint_dev_eval` asserting zero global 13-gram or doc-ID overlap, and added a regression test in `test_exp21.py`.
5. **[P1/P2] Statistical, theoretical, and repo precision:** Added Exp. 22 `P0` two-way seed$\times$item CI `[-1.28, +0.35]` alongside paired $t_2$ `[-0.64, -0.30]`; narrowed Legal $p=0.054$ and Exp. 19$\to$21 attribution wording; disclosed Sherlock Legal replication's `U5`/`U7` $t_4$ shift under `bf16`/TF32 variance; clarified `1,210` primary runs (`1,235` incl. replication); fixed Proposition 1 $I_C=0 / I_C<0$ cases, untied rank ratio $r^{(n-1)/n}$, Exp. 18 mean-level partial $\rho$ and byte-unit $-\frac{|x|+|y|}{8}\mathrm{JS}_\pi$, Exp. 17 Holm $p=0.0547$ & span+wrapper change, `prepare_pool.py` 16,384-char truncation & Phase-1 fallthrough, Table 8 completeness, `verify_numbers.py` dynamic Table 1 + Exp. 19 + `P0` two-way CI checks, Fig. 3(b) CI-type distinction, broken README Exp 01/03 links, and split mega-report fragments (`04a`, `18`, `18b`) so all `1,210` primary runs are accounted for with zero back-dating.
