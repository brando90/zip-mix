# Experiment 24 Results: Full-Pool Decontamination, Static-Huffman (`Z_FIXED`) Isolation, and Single-Factor Scorer Attribution (`12-29-2026`)

**Status:** RUNNING (started `2026-12-29T15:07:00-06:00` after `PREREG.md` commit freeze on `origin/main`)
**Last updated:** `12-29-2026 15:07 CST`

## Phase Table

| Phase | Scope | Status | Notes |
|---|---|---|---|
| Stage 0 | Pre-registration (`PREREG.md` + `OSF_ASPREDICTED_PREREG_DRAFT.md`) committed to `origin/main` | DONE | Locked prior to any script execution per ICML 2027 Scientific Rigor 12 |
| Stage 1 (`H24-A`) | Exhaustive `1,500,000`-chunk Exp 21 + `493,141`-chunk Exp 22 full-text decontamination & clean-subset contrast re-analysis | IN PROGRESS | Running on `mercury2` 96-core CPU against `/dfs/scratch0/brando9/zipmix_icml2027/` |
| Stage 2 (`H24-B`) | Deployed `S_max` argmax denominator-bias partial $\rho$ (`470,208` pairs) + RFC-1951 `Z_FIXED` static-vs-dynamic Huffman & LZ77 isolation (`4,500` pairs) | PENDING | Queued on `skampere1` CPU against frozen Exp 04/11/18 splits |
| Stage 3 (`H24-C`) | Exp 17 $2\times 2$ Span $\times$ Wrapper (`103,123` chunks) & Exp 19$\to$21 $2\times 3$ DSIR incl. exact 64-bit zero-collision bigrams (`1,500,000` chunks $\times$ 3 targets) | PENDING | Queued on `skampere1` & `mercury2` CPUs |

**TLDR-end:** [zip-mix: Exp 24 full-pool decontam & attribution audit] Pre-registered `H24-A`, `H24-B1`, `H24-B2`, and `H24-C` (plus anonymous OSF/AsPredicted draft and ICML 2027 Rigor 12 p-hacking disclosure) before launching exhaustive pool scans and RFC-1951 `Z_FIXED` mechanistic tests.
