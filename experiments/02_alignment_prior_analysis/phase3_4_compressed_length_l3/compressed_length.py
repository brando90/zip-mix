#!/usr/bin/env python3
"""Compressed-length controls for the Experiment 02 length-controlled follow-up.

Condition L3 keeps gzip normalized compression distance (NCD) and changes the
reference blocks: each block is a non-overlapping prefix whose gzip length is
the closest available match to that document window's gzip length.

Condition L4 keeps the length-controlled 2,048-byte blocks and replaces
similarity with sum-normalized similarity, which divides the shared compressed
length by C(x) + C(y).

Condition L4b keeps those same blocks and uses min-normalized similarity,
which divides the shared compressed length by min(C(x), C(y)). L4 still has
C(x) in the denominator, so a pure savings / C(window) slope can remain.
L4b removes that denominator when the block is the shorter compressed string.

Zip-Mix is the maximum over the 32 blocks. ZIP-FIT (arXiv:2410.18194) is the
mean over the same 32 blocks. The two are not averaged.

This module does not edit the locked Phase 3-4 procedure or the length-controlled
procedure. Predictions below were fixed before corpus scoring.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from prior_core import GZIP_LEVEL, gzip_len, similarity_from_lengths  # noqa: E402

WINDOW_BYTES = 2048
N_BLOCKS = 32
K_PREFIXES = (8, 16)
N_DOCS = 5000
CORPUS_SEEDS = (42, 123, 456)
REFERENCE_SEED = 42
SPAN_CAP = 8192
CURVE_STRIDE = 4
MIN_BLOCK_BYTES = 32
# A pair is tightly matched when |C(block) - C(window)| is at most this many bytes.
MATCH_TIGHT = 8
# The match label also requires this wider band on a pre-registered fraction of pairs.
MATCH_WIDE = 16
MATCH_MEDIAN_MAX = 8.0
MATCH_FRAC_MIN = 0.90
# Pair-level absolute misses above this cap share one histogram bin.
# The match median is exact when it falls below the cap.
MISS_HIST_CAP = 512
# Numeric bands recorded before scoring. They are not the Q2 call.
L3_SPEARMAN_BAND = (-0.25, 0.15)
L3_ABS_GAP_MAJORITY = 0.005
L4_CODE_SPEARMAN_MAX = -0.40
L4B_FLAT_BAND = (-0.25, 0.25)

L1_SUITES = ("l1_mmlu", "l1_gsm8k", "l1_arc")
L2_SUITES = ("l2_mmlu_stem_bio", "l2_gsm8k_solutions", "l2_code")
ALL_SUITES = L1_SUITES + L2_SUITES
SOURCE_FAMILY = {name: ("L1" if name in L1_SUITES else "L2") for name in ALL_SUITES}
SIMILARITY_CONDITIONS = ("L3", "L4", "L4b")

# Call predictions. The first four fields identify the row. The last is the call.
# cr_lz4_win is the headline axis. cr_lz4_full is reported and is not the headline.
CALL_PREDICTIONS = (
    ("L3", "L1", "zipfit_mean", "cr_lz4_win", "still_refuted"),
    ("L3", "L1", "zipmix_max", "cr_lz4_win", "still_refuted"),
    ("L3", "L2", "zipfit_mean", "cr_lz4_win", "still_refuted"),
    ("L3", "L2", "zipmix_max", "cr_lz4_win", "still_refuted"),
    ("L3", "L1", "zipfit_mean", "cr_lz4_full", "still_refuted"),
    ("L3", "L2", "zipfit_mean", "cr_lz4_full", "still_refuted"),
    ("L4", "L1", "zipfit_mean", "cr_lz4_win", "literal_pass_not_goldilocks"),
    ("L4", "L1", "zipmix_max", "cr_lz4_win", "literal_pass_not_goldilocks"),
    ("L4", "L2", "zipfit_mean", "cr_lz4_win", "literal_pass_not_goldilocks"),
    ("L4", "L2", "zipmix_max", "cr_lz4_win", "literal_pass_not_goldilocks"),
    ("L4", "L1", "zipfit_mean", "cr_lz4_full", "still_refuted"),
    ("L4", "L2", "zipfit_mean", "cr_lz4_full", "still_refuted"),
    ("L4b", "L1", "zipfit_mean", "cr_lz4_win", "literal_pass_not_goldilocks"),
    ("L4b", "L1", "zipmix_max", "cr_lz4_win", "literal_pass_not_goldilocks"),
    ("L4b", "L2", "zipfit_mean", "cr_lz4_win", "still_refuted"),
    ("L4b", "L2", "zipmix_max", "cr_lz4_win", "still_refuted"),
    ("L4b", "L1", "zipfit_mean", "cr_lz4_full", "still_refuted"),
    ("L4b", "L2", "zipfit_mean", "cr_lz4_full", "still_refuted"),
)

HERE = Path(__file__).resolve().parent
PUBLISHED_RESULTS = HERE.parent / "phase3_4_length_controlled" / "results"
PUBLISHED_MANIFEST = PUBLISHED_RESULTS / "reference_blocks_manifest.json"


def shared_compressed_length(cx: float, cy: float, cxy: float) -> float:
    """Bytes of compressed length saved by compressing x and y together.

    C(x) + C(y) - C(xy). Positive means the joint member is shorter than the
    two members side by side. Gzip overhead can make it negative.
    """
    return float(cx) + float(cy) - float(cxy)


def sim_sum(cx: float, cy: float, cxy: float) -> float:
    """Sum-normalized similarity. Denominator is C(x) + C(y).

    This is the condition L4 similarity. It uses both compressed lengths.
    When C(x) = C(y) it equals half of (1 - NCD).
    """
    denom = float(cx) + float(cy)
    if denom <= 0:
        raise ValueError("sum of compressed lengths must be positive")
    return shared_compressed_length(cx, cy, cxy) / denom


def sim_min(cx: float, cy: float, cxy: float) -> float:
    """Min-normalized similarity. Denominator is min(C(x), C(y)).

    This is the condition L4b similarity. When the reference block is the
    shorter compressed string, the window's compressed length is not the
    denominator. When C(x) = C(y) it equals 1 - NCD.
    """
    denom = float(cx) if float(cx) <= float(cy) else float(cy)
    if denom <= 0:
        raise ValueError("min compressed length must be positive")
    return shared_compressed_length(cx, cy, cxy) / denom


def source_blob(texts) -> bytes:
    """Join source strings with one newline, matching the length-controlled cut."""
    parts = []
    for text in texts:
        raw = text if isinstance(text, (bytes, bytearray)) else str(text).encode("utf-8")
        raw = bytes(raw)
        if raw:
            parts.append(raw)
    if not parts:
        raise ValueError("no reference text")
    return b"\n".join(parts)


def compression_curve(span: bytes, stride: int = CURVE_STRIDE, min_len: int = MIN_BLOCK_BYTES,
                      level: int = GZIP_LEVEL):
    """Gzip length of prefixes of ``span``.

    Lengths start at ``min_len``, step by ``stride``, and always include the
    full span. The arrays are increasing in raw length.
    """
    if not isinstance(span, (bytes, bytearray)):
        raise TypeError("compression_curve expects bytes")
    span = bytes(span)
    if len(span) < int(min_len):
        raise ValueError(f"span is {len(span)} bytes, minimum block is {min_len}")
    if int(stride) < 1:
        raise ValueError("stride must be positive")
    lengths = list(range(int(min_len), len(span) + 1, int(stride)))
    if lengths[-1] != len(span):
        lengths.append(len(span))
    clens = [gzip_len(span[:n], level=level) for n in lengths]
    return np.asarray(lengths, dtype=np.int32), np.asarray(clens, dtype=np.int32)


def choose_length(lengths: np.ndarray, clens: np.ndarray, target: int) -> tuple[int, int]:
    """Raw length whose gzip length is closest to ``target``.

    Ties keep the shorter raw length. ``lengths`` must be increasing, and
    ``np.argmin`` returns the first minimum, which is that shorter length.
    """
    if len(lengths) == 0 or len(lengths) != len(clens):
        raise ValueError("lengths and clens must be non-empty and aligned")
    err = np.abs(clens.astype(np.int64) - int(target))
    idx = int(np.argmin(err))
    return int(lengths[idx]), int(clens[idx])


def build_anchors(blob: bytes, n_blocks: int = N_BLOCKS, span_cap: int = SPAN_CAP,
                  stride: int = CURVE_STRIDE, min_len: int = MIN_BLOCK_BYTES,
                  level: int = GZIP_LEVEL) -> list[dict]:
    """Cut ``n_blocks`` non-overlapping spans and store each gzip-length curve.

    Span length is min(span_cap, len(blob) // n_blocks). Spans are a prefix of
    the concatenation. They do not overlap. A trailing remainder is unused.
    """
    blob = bytes(blob)
    if len(blob) < int(n_blocks) * int(min_len):
        raise ValueError(
            f"reference text is {len(blob)} bytes, need at least {int(n_blocks) * int(min_len)}"
        )
    span_len = min(int(span_cap), len(blob) // int(n_blocks))
    if span_len < int(min_len):
        raise ValueError(f"span length {span_len} is below the minimum block")
    anchors = []
    for i in range(int(n_blocks)):
        start = i * span_len
        span = blob[start:start + span_len]
        if len(span) != span_len:
            raise RuntimeError("span length mismatch")
        lengths, clens = compression_curve(span, stride=stride, min_len=min_len, level=level)
        anchors.append({
            "order": i,
            "start": start,
            "span_len": span_len,
            "span": span,
            "lengths": lengths,
            "clens": clens,
            "min_clen": int(clens.min()),
            "max_clen": int(clens.max()),
        })
    # Non-overlap: each start plus span fits before the next start.
    for a, b in zip(anchors, anchors[1:]):
        if a["start"] + a["span_len"] > b["start"]:
            raise RuntimeError("anchors overlap")
    if anchors[-1]["start"] + anchors[-1]["span_len"] > len(blob):
        raise RuntimeError("last anchor runs past the blob")
    return anchors


def block_for_target(anchor: dict, target: int) -> tuple[bytes, int, int]:
    """Return (block bytes, raw length, gzip length) matched to ``target``."""
    raw_len, cy = choose_length(anchor["lengths"], anchor["clens"], target)
    block = anchor["span"][:raw_len]
    if len(block) != raw_len:
        raise RuntimeError("matched block length mismatch")
    return block, raw_len, cy


def _prefix_aggs(sims: np.ndarray, ks=K_PREFIXES) -> dict:
    out = {
        "s_mean": float(sims.mean()) if len(sims) else float("nan"),
        "s_max": float(sims.max()) if len(sims) else float("nan"),
        "n": int(len(sims)),
    }
    for k in ks:
        if len(sims) >= k:
            out[f"s_mean_k{k}"] = float(sims[:k].mean())
            out[f"s_max_k{k}"] = float(sims[:k].max())
    return out


def score_l3(window: bytes, anchors: list[dict], level: int = GZIP_LEVEL, verify_curve: bool = False) -> dict:
    """Standard similarity 1 - NCD against per-window compressed-length matches.

    ``verify_curve`` recompresses the chosen block and checks it against the
    stored curve. The corpus scorer leaves it off. Tests and the positive
    control turn it on for one block.
    """
    if len(window) != WINDOW_BYTES:
        raise ValueError(f"window is {len(window)} bytes, expected {WINDOW_BYTES}")
    cx = gzip_len(window, level=level)
    sims = np.empty(len(anchors), dtype=float)
    misses = np.empty(len(anchors), dtype=float)
    raw_lens = np.empty(len(anchors), dtype=np.int32)
    cys = np.empty(len(anchors), dtype=np.int32)
    for i, anchor in enumerate(anchors):
        block, raw_len, cy = block_for_target(anchor, cx)
        if verify_curve and gzip_len(block, level=level) != cy:
            raise RuntimeError("curve gzip length does not match the block")
        cxy = gzip_len(window + block, level=level)
        sims[i] = similarity_from_lengths(cx, cy, cxy)
        misses[i] = abs(cy - cx)
        raw_lens[i] = raw_len
        cys[i] = cy
    out = _prefix_aggs(sims)
    out.update({
        "cx": int(cx),
        "cy_mean": float(cys.mean()),
        "raw_mean": float(raw_lens.mean()),
        "match_abs_mean": float(misses.mean()),
        "match_abs_max": float(misses.max()),
        "n_within_8": int((misses <= MATCH_TIGHT).sum()),
        "n_within_16": int((misses <= MATCH_WIDE).sum()),
        "miss_hist": np.bincount(
            np.minimum(misses.astype(np.int64), MISS_HIST_CAP),
            minlength=MISS_HIST_CAP + 1,
        ),
    })
    return out


def score_fixed(window: bytes, blocks: list[bytes], cys: list[int], level: int = GZIP_LEVEL) -> dict:
    """1 - NCD, sum-normalized similarity, and min-normalized similarity.

    ``blocks`` and ``cys`` are the length-controlled reference blocks. The
    1 - NCD values replicate that run. Sum-normalized similarity is condition
    L4. Min-normalized similarity is condition L4b.
    """
    if len(window) != WINDOW_BYTES:
        raise ValueError(f"window is {len(window)} bytes, expected {WINDOW_BYTES}")
    if len(blocks) != len(cys) or len(blocks) == 0:
        raise ValueError("blocks and cached gzip lengths must align")
    cx = gzip_len(window, level=level)
    ncd = np.empty(len(blocks), dtype=float)
    summed = np.empty(len(blocks), dtype=float)
    mined = np.empty(len(blocks), dtype=float)
    for i, (block, cy) in enumerate(zip(blocks, cys)):
        cxy = gzip_len(window + bytes(block), level=level)
        ncd[i] = similarity_from_lengths(cx, cy, cxy)
        summed[i] = sim_sum(cx, cy, cxy)
        mined[i] = sim_min(cx, cy, cxy)
    out = {"cx": int(cx)}
    for key, sims in (("rep", ncd), ("l4", summed), ("l4b", mined)):
        aggs = _prefix_aggs(sims)
        out[f"s_mean_{key}"] = aggs["s_mean"]
        out[f"s_max_{key}"] = aggs["s_max"]
        for k in K_PREFIXES:
            if f"s_mean_k{k}" in aggs:
                out[f"s_mean_{key}_k{k}"] = aggs[f"s_mean_k{k}"]
                out[f"s_max_{key}_k{k}"] = aggs[f"s_max_k{k}"]
    return out


def median_from_histogram(hist) -> float:
    """Median of a 0-based integer histogram, using the same two central ranks as ``np.median``.

    Even counts average the two central values. Odd counts return the central value.
    """
    counts = np.asarray(hist, dtype=np.int64)
    total = int(counts.sum())
    if total <= 0:
        return float("nan")
    want = ((total - 1) // 2, total // 2)
    found = []
    rank = 0
    next_want = 0
    for value, count in enumerate(counts.tolist()):
        rank += int(count)
        while next_want < len(want) and rank > want[next_want]:
            found.append(float(value))
            next_want += 1
        if next_want >= len(want):
            break
    if len(found) != len(want):
        raise RuntimeError("histogram did not cover the median rank")
    return float(sum(found) / len(found))


def match_label_from_histogram(hist) -> str:
    """``match_ok`` from a pair-level absolute-miss histogram.

    The median is at most 8 bytes and at least 90 percent of pairs are within 16 bytes.
    """
    counts = np.asarray(hist, dtype=np.int64)
    total = int(counts.sum())
    if total <= 0:
        return "match_failed"
    median = median_from_histogram(counts)
    within = int(counts[: MATCH_WIDE + 1].sum())
    frac = within / total
    if median <= MATCH_MEDIAN_MAX and frac >= MATCH_FRAC_MIN:
        return "match_ok"
    return "match_failed"


def match_label(abs_misses: np.ndarray) -> str:
    """``match_ok`` when the median absolute miss is at most 8 bytes and at
    least 90 percent of block-window pairs are within 16 bytes.

    Misses stay in the scored denominator. This label says whether L3
    actually controlled compressed length. It is not the Q2 call.
    The median uses the same two central ranks as ``np.median``.
    """
    values = np.asarray(abs_misses, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return "match_failed"
    capped = np.minimum(values.astype(np.int64), MISS_HIST_CAP)
    hist = np.bincount(capped, minlength=MISS_HIST_CAP + 1)
    return match_label_from_histogram(hist)


def within_closed_band(values, low: float, high: float) -> bool:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return False
    return min(vals) >= float(low) and max(vals) <= float(high)


def majority_under(values, threshold: float) -> bool:
    vals = [abs(float(v)) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return False
    return sum(v < float(threshold) for v in vals) * 2 > len(vals)


def prediction_rows(observed_calls: dict) -> list[dict]:
    """Compare pre-registered calls with observed calls.

    ``observed_calls`` maps (condition, family, aggregation, cr_axis) to a call string.
    """
    rows = []
    for condition, family, aggregation, axis, predicted in CALL_PREDICTIONS:
        actual = observed_calls.get((condition, family, aggregation, axis))
        rows.append({
            "condition": condition,
            "source_family": family,
            "aggregation": aggregation,
            "cr_axis": axis,
            "predicted": predicted,
            "observed": actual,
            "match": actual == predicted,
        })
    return rows


def finite_range(values) -> tuple[float, float]:
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not vals:
        return float("nan"), float("nan")
    return float(min(vals)), float(max(vals))


def nan_to_none(value):
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value
