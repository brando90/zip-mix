# Experiment 02 expt_v2 — Fixed `1,024`-Byte Window Control for Q2 and Q5

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/02_alignment_prior_analysis/expt_v2/PROTOCOL.md>

**As of:** 11-29-2026 (America/Los_Angeles). Locked prospectively before running `run_fixed_window.py`.

## Research question

In `experiments/02_alignment_prior_analysis` (Phase 3–4 pilot), raw document byte length correlated at Spearman `-0.995` to `-0.977` with ZIP-FIT mean similarity and pairwise correlations across MMLU, GSM8K, and ARC-Challenge exceeded `0.996`. This controlled follow-up (`expt_v2`) slices every document to an exact `1,024`-byte UTF-8 prefix (matching `experiments/04_validation_guided_zipmix` and forcing `window_bytes = 1024`, zero window-length variance) to test:

1. **Q2 (length-controlled):** After removing document-length variance inside `1 - gzip NCD`, does ZIP-FIT (mean similarity) or Zip-Mix (maximum similarity) concentrate in mid compression-ratio buckets `B4–B5` (`[0.67, 0.80)`) rather than high-CR buckets `B6–B7` (`[0.80, infinity)`)?
2. **Q5 (retargetability):** Once document length is held strictly constant at `1,024` bytes, do different alignment references (`MMLU validation`, `GSM8K train questions`, `ARC-Challenge validation`) induce genuinely different document rankings and `Pile` domain rankings?

## Inputs and frozen hashes

- `../data_cache/fineweb_edu_texts.parquet` (20,000 docs; SHA-256 `f22c43c831644de620f7ce033d762b94185ee21ec641700ece6610bb343adfa4`)
- `../data_cache/dclm_texts.parquet` (20,000 docs; SHA-256 `1d9457f9bd4f2ce833376b3b915d24b7e2612cc83f7ce579c87cbb0f877f6f57`)
- `../data_cache/pile_texts.parquet` (20,000 docs; SHA-256 `9c7f882d25684858ab3194b26e93d5916fa7840724434962aa4494e870e640e8`)
- `../results/val_suite_manifest_seed42.json` (200 MMLU + 200 GSM8K + 200 ARC-Challenge strings, answers excluded; SHA-256 `40b29efa33b124c58d65c067fad2da8c569561ba83e1fc523529b5d54c89b763`)

## Sampling and window specification

- **Eligibility:** UTF-8 byte length `len(text.encode("utf-8")) >= 1024`.
- **Disjoint 3-draw partition:** For each corpus, sort eligible rows deterministically by `doc_id`, shuffle once with `np.random.default_rng(20261129)`, and take 3 strictly disjoint draws of `5,000` documents (`draw0`, `draw1`, `draw2`; `15,000` unique documents per corpus, `45,000` documents total, zero overlap across draws).
- **Fixed window:** `x = raw[:1024]` (`len(x) == 1024` bytes for every document).
- **Axes evaluated:**
  - `cr_lz4_win = len(lz4.frame.compress(x)) / 1024` (**primary** window-matched P7 bucket axis).
  - `cr_lz4_full = len(lz4.frame.compress(raw)) / len(raw)` (continuity full-document P7 bucket axis).
  - Also recorded: `cr_gzip_win = gzip_len(x, 9) / 1024`, `full_byte_length = len(raw)`, `domain`.
- **NCD scorer:** `prior_core.score_one(x, prepared, level=9, ks=(50, 100))`, gated on `prior_core.control_gap` passing (`pos_max > 0.5`, `max_beats_mean`, `copy_beats_noise`).

## Decision rule

Identical to Phase 3–4 (`../PROTOCOL.md`): for each `(corpus, suite, aggregation)` on P7 buckets (`B1`..`B7`, Laplace `tau = 1e-3`, `10,000` permutations with `PERM_SEED=42`, `1,000` document bootstraps with `BOOT_SEED=43`):
- **A:** mid-band (`B4+B5`) excess weight `(alpha_mid - pop_mid) > 0` with one-sided permutation `p < 0.05`.
- **B:** `(mean_mid - mean_high) > 0` (`B4+B5` minus `B6+B7`) with one-sided permutation `p < 0.05`.
- **C:** mid-minus-high stays positive in at least 3 `full_byte_length` quartiles with `>= 30` docs in both bands.

Evaluated across 3 disjoint draws (`>= 2/3` majority) for both `cr_lz4_win` (primary) and `cr_lz4_full` (continuity), keeping `zipfit_mean` (ZIP-FIT headline) and `zipmix_max` (Zip-Mix) separate.

**TLDR-end:** [zip-mix: exp02 expt_v2 protocol] Locked fixed 1,024-byte window control over 45,000 disjoint corpus documents testing Q2 and Q5 without document-length confounding.
