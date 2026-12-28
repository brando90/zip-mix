# Honest ICML 2027 Readiness & Award Paper Assessment (`12-28-2026`, Dual-Family QA Calibrated)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/paper_latex_and_notes/icml_2027_compression_not_special/HONEST_ICML2027_READINESS_ASSESSMENT_12-28-2026.md>

**As of:** `12-28-2026` (`1,210` primary training runs + `25` cross-hardware Legal replication runs = `1,235` total across `Exps. 02–22`, `470,208` mechanistic pair checks, `1,500` framing null-control pairs, and controlled single-threaded OS CPU microbenchmark; calibrated directly against independent Round-4 dual-family QA by `personal-codex` and `agy` `gemini-4-carbon-high` after fixing every P0/P1 finding).

---

## 1. Direct, Unvarnished Dual-Family Consensus Verdict

| Target Venue / Outcome | Independent Reviewer Calibration TODAY (`12-28-2026`, after Round-4 P0/P1 fixes) | POST Clean GPU Upgrades (Exp. 22 Seed 311 running on `mercury2` GPU 4 + globally decontaminated Exp. 21 `code_qa` + Exp. 23 Bio-QA CPT clearing `Q0 >= +1.5 pp`) | Bottom-Line Recommendation |
|---|---:|---:|---|
| **TMLR (Transactions on Machine Learning Research)** | **65–75% (`personal-codex`) to 90–95% (`agy`)** *(~80–85% consensus)* | **80–90% (`codex`) to 95%+ (`agy`)** | **True natural venue today.** Pre-registered negative/diagnostic audits, transparent failed-prediction tables (Table 8), and deterministic receipt checks fit TMLR directly without penalizing 124M scale. |
| **ICML 2027 Main Track** | **5.0–6.0 / 10 (`20–38%` accept)** *(Codex `5/10` 20–30%; `agy` `5.5–6.0/10` 28–38%)* | **6.0–7.0 / 10 (`40–62%` accept)** *(Codex `6–6.5/10` 40–55%; `agy` `6.5–7.0/10` 50–62%)* | **Borderline / Weak Reject today; competitive Borderline-to-Accept post-runs.** Strongest defensible claim: *no demonstrated consistent advantage* for compression over simpler lexical scorers at much lower wall/CPU cost. |
| **ICML 2027 Oral / Best / Outstanding Paper Award** | **`< 0.1%`** *(Effectively 0%)* | **`< 0.3%`** *(Effectively 0%)* | **Not an award paper.** Diagnostic refutations of heuristic selectors with a 2-line algebraic identity (Proposition 1) and sub-Chinchilla (`1.6` tok/param) scale do not win ICML awards. |

---

## 2. What Is Solid & Verified Today (Zero P0 Layout / Leak / Receipt Defects)

1. **Strict 8-page main body & zero anonymity leaks:** Round-4 QA caught `Table 4` floating onto Page 9; moved `Table 4` onto Page 8, verified main body ends strictly on Page 8 (`Impact Statement` + `References` start cleanly on Page 9), `0` Overfull/Undefined warnings, blank PDF author metadata, and `0` double-blind identity leaks.
2. **Principal tables verified against committed JSON receipts:** Both `personal-codex` and `agy` independently reproduced all principal table contrasts, CIs, and all 210 Exp. 21 per-seed target/broad differences (including the 25-run 48 GB GPU hardware replication).
3. **Matched-granularity 3-target factorial (Exp. 17, `240/240` runs):** Resolves Legal's `-0.0443` nats/token prefix/wrapper gap (`8/0` seeds); DSIR-style hashed 1+2-grams rank #1 by point estimate on `3/3` targets (`+0.0214` `[+0.0071,+0.0388]` PubMed `0/8`, Holm sign $p=0.0547$; `+0.0149` Code `1/7`; `+0.0009` Legal `5/3`).
4. **Zero-repetition stratified 124.0M centerpiece (Exp. 21, `50/50` + `25/25` hardware replication):** Within-domain tilting survives `0.0%` repetition on `2/2` targets (`5/0` seeds each), while `chunk_gzip_max` clears `0/2` pre-registered paired-$t_4$ targets vs. collision-free DSIR (PubMed DSIR #1 `+0.00092`, $t_4\,[-0.0032,+0.0050]$; Legal `-0.00335`, $t_4\,[-0.0068,+0.0001]$, $p=0.054$ — transparently noting that failure to reject zero does not prove equivalence and a small legal edge remains plausible). Same-seed 48 GB GPU replication reproduces `U3 = -0.00333` (`4/1`) while `U5`/`U7` lose $t_4$ significance under `bf16`/TF32 reduction variance.
5. **Mechanistic & systems honesty (Exp. 18):** Proposition 1 holds to `1.11e-16` (mean-level partial $\rho=-0.66\text{ to }-0.75$); framing null control shows `27.4–27.7 B` of raw `zlib` $I_C$ on ~440 B chunks already appear on zero-MI random ASCII (with properly weighted byte-unit $-\tfrac{|x|+|y|}{8}\mathrm{JS}_\pi$ explanation); and CPU costs are reported transparently as **both** elapsed wall-clock ratios (`17.6–25.9×`), nominal `wall × 32` core-second ratios (`189–830×`), and single-threaded `OMP=1` `getrusage` OS CPU ratios excluding decode on 128-token (`seq_len=129`) chunks (`789.0×` vs. DSIR, `107.2×` vs. TF-IDF; `compressobj.copy()` is `22.6%` slower / `0.82×` speedup = `967.6×`).

---

## 3. Honest Residual Gaps & Live Execution Plan

1. **Exp. 22 Seed 311 clean single-environment rerun — RUNNING LIVE on `mercury2` GPU 4 (`tmux zipmix_m2_e22_s311`, `100%` GPU util, `transformers 4.51.3` offline, `$0.00` spend):** Rerunning all 5 arms + `base_unmodified` inside one pinned environment to eliminate the mid-seed `5.27.1 → 4.51.3` confound completely (`~4.2h` for first 2 arms, `~10.5h` for all 5).
2. **Globally decontaminated Exp. 23 Bio-QA CPT positive control (`3/3` pytest PASS):** Round-4 QA caught short-question (`< 15` chars), template-mismatch, buffer-bleed, cross-source, broad-pool, and `model.train()` bugs — ALL patched and unit-tested before any GPU run executed! Ready to re-run prep & launch 5-seed GPU CPT once Sherlock runner restarts and GPU QOS drops `< 100/100`.
3. **Globally decontaminated Exp. 21 `code_qa` (`6/6` pytest PASS):** Round-4 QA caught cross-subdomain dev/eval ordering and buffer bleed in `prepare_code_qa_split.py` — patched to standalone-document two-pass global dev-first selection and unit-tested! Ready to re-run prep/scoring + 25 GPU runs once Sherlock runner / GPU slots open.
4. **Structural scope limits (disclosed transparently in Section 7 & Appendix D):** `124.0M` models trained to `200.0M` tokens (`1.6` tok/param, `12.5×` below Chinchilla); `prepare_pool.py`'s 16,384-char check and Phase-1 fallthrough disclosed; official `icml2027.sty` swap pending release.
