#!/usr/bin/env python3
"""Length-controlled gzip NCD for Experiment 02.

This module does not edit the locked Phase 3–4 decision rule in
``../PROTOCOL.md``. Condition L1 and condition L2 are a new, named follow-up.

Zip-Mix is the maximum of similarity over reference blocks.
ZIP-FIT (arXiv:2410.18194) is the mean of similarity over the same blocks.
Similarity is 1 minus gzip normalized compression distance (NCD).
Compression ratio (CR) is compressed bytes divided by raw bytes.

The document window and every reference block have the same byte length, so
the scored strings do not differ in length. Buckets use the proposal P7 edges
on the LZ4 CR of that window.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from prior_core import (  # noqa: E402
    AGGREGATIONS,
    AGG_COLUMN,
    ALPHA_LEVEL,
    BOOTSTRAP,
    BOOT_SEED,
    GZIP_LEVEL,
    HIGH_INDEX,
    MID_INDEX,
    N_BUCKETS,
    N_SEEDS_REQUIRED,
    PERMUTATIONS,
    PERM_SEED,
    P7_NAMES,
    SEED_MAJORITY,
    assign_p7_array,
    band_mean,
    control_gap,
    gzip_len,
    population_share,
    prepare_suites,
    score_one,
    similarity_from_lengths,
    spearman,
    summarize_scores,
)

WINDOW_BYTES = 2048
N_BLOCKS = 32
K_PREFIXES = (8, 16)
N_DOCS = 5000
CORPUS_SEEDS = (42, 123, 456)
REFERENCE_SEED = 42
SHUFFLE_BUFFER = 10_000
MIN_RAW_BYTES = WINDOW_BYTES
LOW_INDEX = (0, 1, 2)
MIN_BAND_N = 30
# |Spearman(full document byte length, similarity)| below this, on a majority
# of seeds, is the pre-registered length-decoupling bar. Window length itself
# has variance 0 by construction.
LENGTH_DECOUPLE_ABS = 0.20
LENGTH_CONFOUND_ABS = 0.50
# A decreasing similarity-versus-CR slope at least this steep, together with
# a literal B4+B5 > B6+B7 pass, is a compressibility slope rather than a
# mid-band peak above the low band.
MONOTONE_SPEARMAN = -0.30
RETARGET_MAX = 0.90
TIED_MIN = 0.99
AB_REFUTED_MAX = 4
CORPORA = ("fineweb_edu", "dclm", "pile")
L1_SUITES = ("l1_mmlu", "l1_gsm8k", "l1_arc")
L2_SUITES = ("l2_mmlu_stem_bio", "l2_gsm8k_solutions", "l2_code")
ALL_SUITES = L1_SUITES + L2_SUITES
CONDITION_OF = {name: ("L1" if name in L1_SUITES else "L2") for name in ALL_SUITES}

# MMLU validation subjects for the L2 science reference.
# Biology plus the standard STEM subject names. Clinical and professional
# medicine subjects are not in this list.
MMLU_STEM_BIO_SUBJECTS = (
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "electrical_engineering",
    "elementary_mathematics",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_mathematics",
    "high_school_physics",
    "high_school_statistics",
    "machine_learning",
    "medical_genetics",
)

SUITE_LABEL = {
    "l1_mmlu": "L1 MMLU validation questions, concatenated",
    "l1_gsm8k": "L1 GSM8K train questions, concatenated",
    "l1_arc": "L1 ARC-Challenge validation questions, concatenated",
    "l2_mmlu_stem_bio": "L2 MMLU STEM and biology questions, concatenated",
    "l2_gsm8k_solutions": "L2 GSM8K question plus worked solution, concatenated",
    "l2_code": "L2 HumanEval and MBPP code, concatenated",
}

# Predictions recorded before any corpus document is scored.
# q2 is the ZIP-FIT call on the window LZ4 CR axis.
PREDICTIONS = {
    "L1": {
        "q2_zipfit": "still_refuted",
        "q2_zipmix": "still_refuted",
        "length": "length_decoupled",
        "retarget": "partial_retarget",
    },
    "L2": {
        "q2_zipfit": "still_refuted",
        "q2_zipmix": "still_refuted",
        "length": "length_decoupled",
        "retarget": "retargets",
    },
}


def fixed_window(raw: bytes, n: int = WINDOW_BYTES) -> bytes:
    """Return the first ``n`` bytes. Reject a shorter document. Do not pad."""
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError("fixed_window expects bytes")
    if len(raw) < n:
        raise ValueError(f"document has {len(raw)} bytes, window is {n}")
    out = bytes(raw[:n])
    if len(out) != n:
        raise RuntimeError("window length mismatch")
    return out


def build_blocks(texts, window_bytes: int = WINDOW_BYTES, n_blocks: int = N_BLOCKS,
                 separator: bytes = b"\n") -> list[bytes]:
    """Concatenate source strings and cut non-overlapping blocks of ``window_bytes``.

    The blocks are a prefix of the concatenation. They do not overlap and they
    do not repeat the source. A short remainder is dropped. The call fails if
    the source cannot fill ``n_blocks`` blocks, so a suite is never silently
    shortened after the procedure is fixed.
    """
    parts = []
    for text in texts:
        raw = text if isinstance(text, (bytes, bytearray)) else str(text).encode("utf-8")
        raw = bytes(raw)
        if raw:
            parts.append(raw)
    if not parts:
        raise ValueError("no reference text")
    blob = separator.join(parts)
    need = int(window_bytes) * int(n_blocks)
    if len(blob) < need:
        raise ValueError(f"reference text is {len(blob)} bytes, need {need} for {n_blocks} blocks of {window_bytes}")
    blocks = []
    for i in range(int(n_blocks)):
        start = i * int(window_bytes)
        block = blob[start:start + int(window_bytes)]
        if len(block) != int(window_bytes):
            raise RuntimeError("block length mismatch")
        blocks.append(block)
    if len(set(blocks)) != len(blocks):
        # Identical blocks would make the mean and the max the same item twice.
        # Keep them if the source really repeats, but surface the count.
        pass
    return blocks


def block_self_similarity(block: bytes, level: int = GZIP_LEVEL) -> float:
    prepared = prepare_suites({"probe": [bytes(block)]}, level=level)
    row = score_one(bytes(block), prepared, level=level, ks=())
    return float(row["s_max_probe"])


def shuffled_block(block: bytes, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.frombuffer(bytes(block), dtype=np.uint8).copy()
    rng.shuffle(arr)
    out = arr.tobytes()
    if len(out) != len(block):
        raise RuntimeError("shuffled block changed length")
    return out


def shuffled_is_worse(block: bytes, seed: int = 0, level: int = GZIP_LEVEL) -> dict:
    """A copy of the block must be closer to itself than to a byte shuffle of equal length."""
    real = bytes(block)
    shuf = shuffled_block(real, seed=seed)
    prepared = prepare_suites({"real": [real], "shuf": [shuf]}, level=level)
    row = score_one(real, prepared, level=level, ks=())
    return {
        "real": float(row["s_max_real"]),
        "shuf": float(row["s_max_shuf"]),
        "real_beats_shuf": bool(row["s_max_real"] > row["s_max_shuf"]),
    }


def run_controls(blocks: dict, level: int = GZIP_LEVEL) -> dict:
    """Positive control used as a gate. The corpus scorer must refuse to run when ``ok`` is false.

    Oracle: a reference block compressed against itself has similarity above 0.5.
    The same block's Zip-Mix maximum exceeds its ZIP-FIT mean when other blocks
    are in the set, and exceeds an equal-length random byte string.
    A byte-shuffle of the block, still the same length, has lower similarity.
    """
    suite_blocks = [bytes(b) for b in blocks["l1_mmlu"]]
    gap = control_gap(suite_blocks[0], suite_blocks[1:8], level=level)
    self_sim = block_self_similarity(suite_blocks[0], level=level)
    shuf = shuffled_is_worse(suite_blocks[0], seed=0, level=level)
    # Also gate on one L2 block so a broken code/solution concatenation cannot hide.
    l2 = block_self_similarity(bytes(blocks["l2_code"][0]), level=level)
    ok = bool(
        gap["max_beats_mean"]
        and gap["copy_beats_noise"]
        and gap["pos_max"] > 0.5
        and self_sim > 0.5
        and l2 > 0.5
        and shuf["real_beats_shuf"]
    )
    out = {
        "pos_max": gap["pos_max"],
        "pos_mean": gap["pos_mean"],
        "neg_max": gap["neg_max"],
        "max_beats_mean": bool(gap["max_beats_mean"]),
        "copy_beats_noise": bool(gap["copy_beats_noise"]),
        "self_similarity_l1": self_sim,
        "self_similarity_l2_code": l2,
        "shuffled_similarity": shuf["shuf"],
        "real_beats_shuffled": bool(shuf["real_beats_shuf"]),
        "ok": ok,
    }
    return out


def permutation_band_diff(scores, buckets, left, right, n_perm: int = PERMUTATIONS,
                          seed: int = PERM_SEED) -> dict:
    """One-sided permutation test of mean(left band) minus mean(right band).

    Buckets stay fixed. Scores are shuffled. Positive means the left band has
    the higher mean similarity. p = (count of null statistics >= observed + 1) / (n_perm + 1).
    """
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    left_m = np.isin(buckets, np.asarray(list(left), dtype=int))
    right_m = np.isin(buckets, np.asarray(list(right), dtype=int))
    n_left = int(left_m.sum())
    n_right = int(right_m.sum())
    if n_left == 0 or n_right == 0:
        return {
            "mean_diff": float("nan"),
            "p": float("nan"),
            "n_left": n_left,
            "n_right": n_right,
            "n_perm": int(n_perm),
            "perm_seed": int(seed),
        }
    obs = float(scores[left_m].mean() - scores[right_m].mean())
    rng = np.random.default_rng(seed)
    work = scores.copy()
    ge = 0
    for _ in range(int(n_perm)):
        rng.shuffle(work)
        diff = float(work[:n_left].mean() - work[n_left:n_left + n_right].mean())
        if diff >= obs - 1e-12:
            ge += 1
    return {
        "mean_diff": obs,
        "p": (ge + 1) / (int(n_perm) + 1),
        "n_left": n_left,
        "n_right": n_right,
        "n_perm": int(n_perm),
        "perm_seed": int(seed),
        "ge": ge,
    }


def score_column(aggregation: str, suite: str, k: int | None = None) -> str:
    prefix = AGG_COLUMN[aggregation]
    return f"{prefix}_{suite}" if k is None else f"{prefix}_{suite}_k{k}"


def summarize_draw(frame, cr_axis: str, suite: str, aggregation: str,
                   n_perm: int = PERMUTATIONS, n_boot: int = BOOTSTRAP,
                   k: int | None = None) -> dict:
    """One corpus draw, one alignment reference, one aggregation, one CR axis.

    ``frame`` columns required: the similarity column, ``cr_axis``, and
    ``full_byte_length``. Quartile part C uses the full document byte length,
    which still varies after the window is fixed. It is a residual-length
    check. It is not the Q2 call.
    """
    col = score_column(aggregation, suite, k)
    scores = frame[col].to_numpy(dtype=float)
    cr = frame[cr_axis].to_numpy(dtype=float)
    length = frame["full_byte_length"].to_numpy(dtype=float)
    window = frame["window_bytes"].to_numpy(dtype=float)
    buckets = assign_p7_array(cr)
    summary = summarize_scores(
        scores, buckets, length, cr,
        cr_gzip=frame["cr_gzip_win"].to_numpy(dtype=float) if "cr_gzip_win" in frame.columns else None,
        n_perm=n_perm, n_boot=n_boot,
    )
    low = permutation_band_diff(scores, buckets, MID_INDEX, LOW_INDEX, n_perm=n_perm, seed=PERM_SEED)
    n_low = int(np.isin(buckets, list(LOW_INDEX)).sum())
    n_mid = int(summary["n_mid"])
    low_eligible = n_low >= MIN_BAND_N and n_mid >= MIN_BAND_N
    mean_low, _ = band_mean(scores, buckets, LOW_INDEX)
    goldilocks = bool(
        low_eligible
        and np.isfinite(low["mean_diff"])
        and low["mean_diff"] > 0
        and low["p"] < ALPHA_LEVEL
    )
    monotone = bool(
        np.isfinite(summary["spearman_score_cr"])
        and summary["spearman_score_cr"] < MONOTONE_SPEARMAN
        and low_eligible
        and np.isfinite(low["mean_diff"])
        and low["mean_diff"] < 0
    )
    window_std = float(np.std(window))
    out = {
        "cr_axis": cr_axis,
        "suite": suite,
        "condition": CONDITION_OF[suite],
        "aggregation": aggregation,
        "k": N_BLOCKS if k is None else int(k),
        "window_std": window_std,
        "window_bytes_mean": float(np.mean(window)),
        "n_low": n_low,
        "mean_low": mean_low,
        "low_minus_note": "mean_mid_minus_mean_low",
        "mid_minus_low": low["mean_diff"],
        "perm_mid_low_p": low["p"],
        "low_eligible": low_eligible,
        "goldilocks_seed": goldilocks,
        "monotone_seed": monotone,
        "pass_A": bool(summary["pass_A"]),
        "pass_B": bool(summary["pass_B"]),
        "pass_C_full_length": bool(summary["pass_C"]),
        "length_control_full": summary["length_control"],
        "excess_mid": summary["excess_mid"],
        "mean_diff": summary["mean_diff"],
        "mean_mid": summary["mean_mid"],
        "mean_high": summary["mean_high"],
        "n_mid": summary["n_mid"],
        "n_high": summary["n_high"],
        "pop_mid": summary["pop_mid"],
        "pop_high": summary["pop_high"],
        "perm_excess_p": summary["perm_excess_p"],
        "perm_diff_p": summary["perm_diff_p"],
        "boot_excess_lo": summary["boot_excess_lo"],
        "boot_excess_hi": summary["boot_excess_hi"],
        "boot_diff_lo": summary["boot_diff_lo"],
        "boot_diff_hi": summary["boot_diff_hi"],
        "spearman_score_cr": summary["spearman_score_cr"],
        "spearman_score_cr_p": summary["spearman_score_cr_p"],
        "spearman_length_score": summary["spearman_length_score"],
        "spearman_length_score_p": summary["spearman_length_score_p"],
        "spearman_length_cr": summary["spearman_length_cr"],
        "partial_pearson_score_cr_length": summary["partial_pearson_score_cr_length"],
        "partial_pearson_p": summary["partial_pearson_p"],
        "partial_spearman_score_cr_length": summary["partial_spearman_score_cr_length"],
        "spearman_lz4_gzip": summary["spearman_lz4_gzip"],
        "score_mean": summary["score_mean"],
        "counts": summary["counts"],
        "mean_score_by_bucket": summary["mean_score"],
        "excess_by_bucket": summary["excess"],
        "pop": summary["pop"],
        "n": summary["n"],
    }
    return out


def majority_flag(flags, n_required: int = N_SEEDS_REQUIRED, need: int = SEED_MAJORITY) -> str:
    flags = list(flags)
    if len(flags) != n_required:
        return "missing_seed"
    return "pass" if sum(bool(f) for f in flags) >= need else "fail"


def collapse_settings(seed_rows: list[dict], corpora=CORPORA, suites=ALL_SUITES) -> list[dict]:
    """Collapse three corpus seeds to one row per corpus, suite, aggregation, and CR axis."""
    groups = defaultdict(list)
    for row in seed_rows:
        key = (row["cr_axis"], row["aggregation"], row["corpus"], row["suite"])
        groups[key].append(row)
    collapsed = []
    for (cr_axis, aggregation, corpus, suite), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: int(r["seed"]))
        collapsed.append({
            "cr_axis": cr_axis,
            "aggregation": aggregation,
            "corpus": corpus,
            "suite": suite,
            "condition": CONDITION_OF[suite],
            "n_seeds": len(rows),
            "pass_A": majority_flag([r["pass_A"] for r in rows]) == "pass",
            "pass_B": majority_flag([r["pass_B"] for r in rows]) == "pass",
            "pass_C_full_length": majority_flag([r["pass_C_full_length"] for r in rows]) == "pass",
            "goldilocks": majority_flag([r["goldilocks_seed"] for r in rows]) == "pass",
            "monotone": majority_flag([r["monotone_seed"] for r in rows]) == "pass",
            "low_eligible_majority": majority_flag([r["low_eligible"] for r in rows]) == "pass",
            "missing_seed": len(rows) != N_SEEDS_REQUIRED,
            "seeds": [int(r["seed"]) for r in rows],
        })
    return collapsed


def q2_call(rows: list[dict], corpora=CORPORA, suites=()) -> str:
    """Call for one condition, one aggregation, and one CR axis.

    ``rows`` are majority-collapsed. The literal question is whether B4+B5
    beats B6+B7 (parts A and B). A Goldilocks rescue also requires B4+B5 to
    beat B1+B2+B3. A pass that is a decreasing function of CR is labeled
    ``literal_pass_but_monotone`` and is not a rescue of the mid-band claim.
    """
    suites = tuple(suites)
    expected = {(c, s) for c in corpora for s in suites}
    got = {(r["corpus"], r["suite"]) for r in rows}
    if got != expected or any(r.get("missing_seed") for r in rows):
        return "incomplete"
    by_c = {c: [r for r in rows if r["corpus"] == c] for c in corpora}

    def ab(r):
        return bool(r["pass_A"] and r["pass_B"])

    n_ab = sum(ab(r) for r in rows)
    every = all(sum(ab(r) for r in by_c[c]) >= 2 for c in corpora)
    if every and all(sum(ab(r) and r["goldilocks"] for r in by_c[c]) >= 2 for c in corpora):
        return "rescued_goldilocks"
    if every and all(sum(ab(r) and r["monotone"] for r in by_c[c]) >= 2 for c in corpora):
        return "literal_pass_but_monotone"
    if every:
        return "literal_pass_not_goldilocks"
    if n_ab <= AB_REFUTED_MAX:
        return "still_refuted"
    return "partial"


def length_call(seed_rows: list[dict]) -> str:
    """Decoupling of full-document byte length from similarity, given a fixed window.

    ``length_decoupled``: every corpus-by-suite group has at least 2 seeds with
    absolute Spearman correlation below ``LENGTH_DECOUPLE_ABS``, and every
    window length standard deviation is 0.
    ``length_still_confounded``: some corpus has at least 2 suites with at
    least 2 seeds above ``LENGTH_CONFOUND_ABS``.
    """
    if not seed_rows:
        return "incomplete"
    if any(float(r["window_std"]) != 0.0 for r in seed_rows):
        return "window_length_not_fixed"
    groups = defaultdict(list)
    for row in seed_rows:
        groups[(row["corpus"], row["suite"])].append(row)
    decoupled = True
    confounded_suites = defaultdict(int)
    for (corpus, suite), rows in groups.items():
        if len(rows) != N_SEEDS_REQUIRED:
            return "incomplete"
        n_small = 0
        n_large = 0
        for row in rows:
            r = row["spearman_length_score"]
            if r is None or (isinstance(r, float) and math.isnan(r)):
                continue
            if abs(float(r)) < LENGTH_DECOUPLE_ABS:
                n_small += 1
            if abs(float(r)) > LENGTH_CONFOUND_ABS:
                n_large += 1
        if n_small < SEED_MAJORITY:
            decoupled = False
        if n_large >= SEED_MAJORITY:
            confounded_suites[corpus] += 1
    if any(n >= 2 for n in confounded_suites.values()):
        return "length_still_confounded"
    if decoupled:
        return "length_decoupled"
    return "length_partial"


def retarget_call(pair_values: list[float]) -> str:
    """Whether alignment references reorder documents.

    ``pair_values`` are Spearman correlations between suite pairs on ZIP-FIT
    similarity, one value per corpus, seed, and pair.
    ``retargets`` if the maximum is below 0.90.
    ``still_tied`` if the minimum is above 0.99.
    """
    vals = [float(v) for v in pair_values if v is not None and np.isfinite(v)]
    if not vals:
        return "incomplete"
    mx = max(vals)
    mn = min(vals)
    if mx < RETARGET_MAX:
        return "retargets"
    if mn > TIED_MIN:
        return "still_tied"
    return "partial_retarget"


def pairwise_spearman(frame, suites, aggregation: str = "zipfit_mean") -> list[dict]:
    rows = []
    for i, a in enumerate(suites):
        for b in suites[i + 1:]:
            ca = score_column(aggregation, a)
            cb = score_column(aggregation, b)
            r, p = spearman(frame[ca].to_numpy(dtype=float), frame[cb].to_numpy(dtype=float))
            rows.append({
                "suite_a": a,
                "suite_b": b,
                "aggregation": aggregation,
                "condition": CONDITION_OF[a],
                "spearman": r,
                "p": p,
                "n": int(len(frame)),
            })
    return rows


def bucket_rows(frame, cr_axis: str, suite: str, aggregation: str) -> list[dict]:
    buckets = assign_p7_array(frame[cr_axis].to_numpy(dtype=float))
    scores = frame[score_column(aggregation, suite)].to_numpy(dtype=float)
    share = population_share(buckets)
    from prior_core import alignment_prior, excess_weight, mean_by_bucket
    alpha = alignment_prior(scores, buckets)
    excess = excess_weight(alpha, share)
    means, counts = mean_by_bucket(scores, buckets)
    rows = []
    for b in range(N_BUCKETS):
        rows.append({
            "cr_axis": cr_axis,
            "suite": suite,
            "condition": CONDITION_OF[suite],
            "aggregation": aggregation,
            "bucket": P7_NAMES[b],
            "bucket_index": b,
            "n": int(counts[b]),
            "pop": float(share[b]),
            "alpha": float(alpha[b]),
            "excess": float(excess[b]),
            "mean_similarity": float(means[b]) if counts[b] else float("nan"),
        })
    return rows


def finite_range(values) -> tuple[float, float]:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return float("nan"), float("nan")
    return float(min(vals)), float(max(vals))


def prediction_rows(observed: dict) -> list[dict]:
    rows = []
    for condition, pred in PREDICTIONS.items():
        got = observed.get(condition, {})
        for key, expected in pred.items():
            actual = got.get(key)
            rows.append({
                "condition": condition,
                "quantity": key,
                "predicted": expected,
                "observed": actual,
                "match": actual == expected,
            })
    return rows
