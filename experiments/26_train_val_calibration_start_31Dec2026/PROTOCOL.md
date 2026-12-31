# Experiment 26 export contract, 12-31-2026

**As of 12-31-2026.** The [preregistration](PREREG.md) fixes the split design and checks. The repository contains aggregate receipts. This export contract describes the additional data needed for a live audit.

## Candidate export

`candidates.jsonl` is UTF-8 JSON Lines with exactly `source`, `origin_id` and `question` in each row. The two allowed source IDs are `medmcqa_train` and `pubmedqa_artificial`. Use one candidate per canonical origin group. An origin ID is a globally namespaced, opaque identifier for the underlying document or question family. The same origin keeps the same ID across source aliases, candidate records and protected units. Export question strings from an approved source revision. Keep the input question-only.

## Protected exclusion index

`protected.jsonl` is UTF-8 JSON Lines with exactly `suite`, `unit_id`, `origin_ids`, `exact` and `eightgrams`. A unit is an archived benchmark item or a block. Use a unique unit ID within each suite and all constituent origin IDs for a packed block. The two fingerprint lists contain unique lowercase SHA-256 hex strings of normalized whole questions and every contiguous normalized eight-word span, respectively. Compute each fingerprint on UTF-8 text with words joined by one ASCII space. [calibrate.py](calibrate.py) supplies the common `question_words` and `fingerprints` functions.

| Suite ID | Expected distinct units | Unit |
|---|---:|---|
| `pubmedqa_labeled` | 1,000 | Benchmark question |
| `medmcqa_validation` | 1,000 | Benchmark question |
| `mmlu_biomedical` | 1,089 | Benchmark question |
| `arc_challenge_test` | 1,172 | Benchmark question |
| `hellaswag_validation` | 1,000 | Benchmark item |
| `exp25b_dev` | 64 | Archived development block |
| `exp25b_target` | 1,024 | Archived held-out target block |
| `exp25b_broad` | 1,864 | Retained archived broad evaluation block |

Each benchmark unit supplies one whole-question fingerprint for its question or prompt. Target and development blocks supply the whole fingerprints of constituent questions and their eight-word fingerprints. Broad blocks without question fields may use eight-word fingerprints of the normalized block text and an empty whole-question list. An empty eight-word list is valid for a short prompt. Each row needs at least one origin ID and one fingerprint. The export owner verifies that the index covers the complete authorized snapshots, uses matching origin IDs and contains the expected fingerprints. Share only approved derived signatures. Never supply raw protected content, hidden items or answers to this audit.

## Provenance receipt and output

`provenance.json` has exactly these keys.

- `schema` is `exp26-v1`. `kind` is `owner_approved` for owner-verified exports and `synthetic` for fixtures.
- `candidates_sha256` and `protected_sha256` are the lowercase SHA-256 digests of the exact JSON Lines file bytes.
- `source_revisions` maps both candidate source IDs to immutable revision IDs. `protected_revisions` maps all eight suite IDs to immutable revision IDs. IDs are 1–200 characters matching the ASCII pattern `[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}`.

The tool checks schema, byte digests, declared coverage, duplicate units and observable matches. The owner supplies the attestation for snapshot membership, correct origin grouping and completeness of the fingerprints. These claims cannot be verified from the export format alone.

A duplicate count is the number of candidate rows that match an earlier row in stable source, origin and normalized-question order. A protected count is the number of candidate rows that hit a suite by the named check. Counts can overlap across columns. A shared eight-word span is a conservative lexical flag. Exact and lexical matching can miss paraphrases and other contextual overlap. Global quartiles use input questions only, before labels or outcomes enter the design. In the balance table, total variation ranges from zero for identical train and validation cell proportions to one for disjoint cell distributions. Validation fractions can differ slightly by cell because the allocation rounds down to a whole group. The receipt records the Unicode data and zlib runtime versions for reproduction.

## Later eligibility

Use the pinned unmodified base for any later authorized calibration. Before training, freeze the audited IDs and revisions, a complete paired-seed manifest, the common validation set, both fixed question-share policies and the broad-pool input. Match source-by-compression proportions inside the two biomedical shares while preserving the model and token pins. Preserve [Experiment 25B's original isolation requirements](../25_clean_margin_and_bioqa_transfer_start_30Dec2026/PREREG.md), including short-question screening, question-with-options and full-text checks, packed-block checks and broad-pool exclusions.

For a separately authorized five-pair validation calibration, retain all ten planned cells in the denominator and interpret the contrast only with complete pairs. Compute each source's correct-question fraction, weight the two sources equally, and subtract the 5% accuracy from the 50% accuracy in percentage points for each seed. Use a two-sided paired Student 95% interval across seeds and the preregistered 25B two-way percentile procedure (20,000 draws, seed 0, shared resampled pairs across sources and item resampling within source). A favorable validation calibration requires a mean of at least +1.5 points, five positive differences, positive lower limits by both interval methods and a one-sided paired Student p < 0.025/3 against zero. This uses the most conservative old Holm cutoff without running the selector contrasts. It is a proposed validation-only readout, conditional on separate authorization and complete input gates. The Experiment 25B decision and submission hold remain in force.
