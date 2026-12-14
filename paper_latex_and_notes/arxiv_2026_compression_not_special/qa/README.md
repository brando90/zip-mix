# Draft review (12-14-2026, read-only): Cursor (cursor-agent) + Gemini (agy gemini-4-carbon-high)

Both: tables match the receipts; ready for an arXiv cs.LG / SDR negative preprint after fixes. Consensus fixes applied in this commit:
- Title: dropped "Pre-Registered" (only Exp09-13 had decision rules committed before running).
- Abstract: legal TF-IDF win qualified (FreeLaw-driven; Zip-Mix wins USPTO); code CR-bin wording (point estimate worse; two-way CI includes 0); "more than 800 runs" replaced by the itemized pretraining count 707 (Exp04 123, Exp08 96, Exp09 144, Exp11 216, Exp13 128); "71 of 72 seed-level comparisons".
- Setup: broad blocks are the eight non-target domains; corpus-statistics source footnote.
- Results reordered: refutations (compression not special; no Goldilocks) first, then the positive within-domain result.
- Max vs mean: "edges out", sign p 0.077, only gzip tested (no "which compressor" claim).
- Granularity caveat names the 1,024-byte document prefix.
- Q2: "untargeted web text from the same corpora", per-corpus ratios, Zip-Max pooled ratio 1.07, full-document CR refuted, dropped the domain-confounded Exp04 v1 0.413 number.
- Code CR-bin seed CI corrected to [+0.0041, +0.0157] (analysis.json).
- Bib: DoGE ICML 2024; RegMix, Data Mixing Laws, Perplexed by Perplexity ICLR 2025; Data Mixing Laws author order.
Not applied: Table 2 neg/pos column (counts given in text); jiang2023gzip tie-breaking caveat (we only cite it as prior use of compressors for classification).

## Final re-review (round 2, 12-14 ~01:45)
Cursor: tables match receipts; asked for DoGE year 2024, abstract CR-bin wording, capacity band -0.0346 (all applied in b0f3c63).
Codex: all 34 table rows agree; found LZ4 (not gzip) CR bins, Spearman range misattributed to all comparisons, trade-off sentence conflicting with 29.5M lexical results, abstract over 1,920 chars (all applied afterwards). Codex suggested wording on Q2 and the TF-IDF claim was used in adapted form.
