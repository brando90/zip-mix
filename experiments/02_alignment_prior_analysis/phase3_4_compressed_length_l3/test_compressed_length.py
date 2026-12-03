"""CPU tests for conditions L3, L4, and L4b. No corpus download."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase3_4_length_controlled"))
sys.path.insert(0, str(HERE.parent / "scripts"))

import compressed_length as cl  # noqa: E402
import length_controlled as lc  # noqa: E402
import prior_core as pc  # noqa: E402


def test_sum_and_min_identities_when_compressed_lengths_match():
    # shared = 100 + 100 - 150 = 50. 1 - NCD = 50/100. Sum-normalized = 50/200.
    cx = cy = 100
    cxy = 150
    assert cl.shared_compressed_length(cx, cy, cxy) == 50
    assert pc.similarity_from_lengths(cx, cy, cxy) == pytest.approx(0.5)
    assert cl.sim_sum(cx, cy, cxy) == pytest.approx(0.25)
    assert cl.sim_min(cx, cy, cxy) == pytest.approx(0.5)
    assert cl.sim_min(cx, cy, cxy) == pytest.approx(pc.similarity_from_lengths(cx, cy, cxy))
    assert cl.sim_sum(cx, cy, cxy) * 2 == pytest.approx(pc.similarity_from_lengths(cx, cy, cxy))


def test_fixed_savings_slope_is_removed_by_min_normalization_only():
    """The length-controlled report's mechanism: similarity falls as C(window) rises
    when the savings stay fixed and the denominator is C(window).

    Sum-normalized similarity still falls. Min-normalized similarity does not,
    once the block is the shorter compressed string.
    """
    cy = 892
    savings = 40
    low_cx, high_cx = 957, 1107
    def pack(cx):
        cxy = cx + cy - savings
        return (
            pc.similarity_from_lengths(cx, cy, cxy),
            cl.sim_sum(cx, cy, cxy),
            cl.sim_min(cx, cy, cxy),
        )
    ncd_lo, sum_lo, min_lo = pack(low_cx)
    ncd_hi, sum_hi, min_hi = pack(high_cx)
    assert ncd_hi < ncd_lo
    assert sum_hi < sum_lo
    assert min_lo == pytest.approx(min_hi)
    assert min_lo == pytest.approx(savings / cy)


def test_choose_length_breaks_ties_toward_the_shorter_block():
    lengths = np.array([10, 20, 30], dtype=np.int32)
    clens = np.array([5, 5, 9], dtype=np.int32)
    raw, cy = cl.choose_length(lengths, clens, target=5)
    assert (raw, cy) == (10, 5)
    raw, cy = cl.choose_length(lengths, clens, target=9)
    assert (raw, cy) == (30, 9)
    raw, cy = cl.choose_length(lengths, clens, target=7)
    # |5-7|=2, |9-7|=2. The shorter raw length wins the tie.
    assert (raw, cy) == (10, 5)


def test_anchors_do_not_overlap_and_hit_an_interior_target():
    rng = np.random.default_rng(1)
    blob = rng.integers(0, 256, size=8000, dtype=np.uint8).tobytes()
    anchors = cl.build_anchors(blob, n_blocks=2, span_cap=3000, stride=4, min_len=32)
    assert anchors[0]["start"] + anchors[0]["span_len"] <= anchors[1]["start"]
    assert anchors[1]["start"] + anchors[1]["span_len"] <= len(blob)
    window = blob[: cl.WINDOW_BYTES]
    scored = cl.score_l3(window, anchors, verify_curve=True)
    assert scored["n"] == 2
    assert scored["match_abs_max"] <= cl.MATCH_TIGHT
    assert scored["n_within_8"] == 2
    with pytest.raises(ValueError):
        cl.score_l3(b"short", anchors)
    with pytest.raises(ValueError):
        cl.build_anchors(b"tiny", n_blocks=4, min_len=32)


def test_self_match_beats_a_byte_shuffle():
    block = (b"alpha beta gamma delta " * 80)[:512]
    own = pc.gzip_len(block)
    self_ncd = pc.similarity_from_lengths(own, own, pc.gzip_len(block + block))
    self_sum = cl.sim_sum(own, own, pc.gzip_len(block + block))
    self_min = cl.sim_min(own, own, pc.gzip_len(block + block))
    rng = np.random.default_rng(0)
    shuf = rng.permutation(np.frombuffer(block, dtype=np.uint8).copy()).tobytes()
    shuf_c = pc.gzip_len(shuf)
    joint = pc.gzip_len(block + shuf)
    assert self_ncd > 0.5
    assert self_ncd > pc.similarity_from_lengths(own, shuf_c, joint)
    assert self_sum > cl.sim_sum(own, shuf_c, joint)
    assert self_min > 0.5
    assert self_min > cl.sim_min(own, shuf_c, joint)


def test_match_label_uses_the_pre_registered_cuts():
    sample = np.array([0, 1, 1, 4, 9, 9], dtype=float)
    assert cl.median_from_histogram(np.bincount(sample.astype(int))) == pytest.approx(float(np.median(sample)))
    tight = np.array([0, 1, 2, 3, 4, 8, 16], dtype=float)
    assert cl.match_label(tight) == "match_ok"
    wide = np.full(100, 9.0)
    assert cl.match_label(wide) == "match_failed"
    tail = np.concatenate([np.zeros(80), np.full(20, 40.0)])
    # Median is 0, but only 80 percent are within 16 bytes.
    assert cl.match_label(tail) == "match_failed"
    assert cl.match_label(np.array([])) == "match_failed"


def test_predictions_locked_before_scoring():
    headlines = {
        (cond, fam, agg, axis): call
        for cond, fam, agg, axis, call in cl.CALL_PREDICTIONS
    }
    assert headlines[("L3", "L1", "zipfit_mean", "cr_lz4_win")] == "still_refuted"
    assert headlines[("L3", "L2", "zipfit_mean", "cr_lz4_win")] == "still_refuted"
    assert headlines[("L4", "L2", "zipfit_mean", "cr_lz4_win")] == "literal_pass_not_goldilocks"
    assert headlines[("L4b", "L2", "zipfit_mean", "cr_lz4_win")] == "still_refuted"
    assert headlines[("L4b", "L1", "zipfit_mean", "cr_lz4_win")] == "literal_pass_not_goldilocks"
    assert all(call != "rescued_goldilocks" for *_, call in cl.CALL_PREDICTIONS)
    assert len(cl.CALL_PREDICTIONS) == 18


def _planted_frame(score_of_bucket: dict) -> pd.DataFrame:
    rows = []
    # Edges that land one CR value in each P7 bucket, 40 documents each.
    crs = [0.20, 0.55, 0.63, 0.70, 0.76, 0.85, 0.95]
    names = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
    for cr, name in zip(crs, names):
        for i in range(40):
            rows.append({
                "cr_lz4_win": cr,
                "cr_gzip_win": cr,
                "full_byte_length": 3000 + i,
                "window_bytes": 2048,
                "s_mean_l1_mmlu": score_of_bucket[name],
                "s_max_l1_mmlu": score_of_bucket[name],
            })
    return pd.DataFrame(rows)


def test_planted_flat_scores_fail_A_and_B():
    frame = _planted_frame({name: 0.05 for name in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]})
    row = lc.summarize_draw(frame, "cr_lz4_win", "l1_mmlu", "zipfit_mean", n_perm=200, n_boot=40)
    assert row["pass_A"] is False
    assert row["pass_B"] is False


def test_planted_mid_peak_passes_A_and_B_and_the_low_band():
    scores = {"B1": 0.01, "B2": 0.01, "B3": 0.01, "B4": 0.20, "B5": 0.20, "B6": 0.02, "B7": 0.02}
    frame = _planted_frame(scores)
    row = lc.summarize_draw(frame, "cr_lz4_win", "l1_mmlu", "zipfit_mean", n_perm=200, n_boot=40)
    assert row["pass_A"] is True
    assert row["pass_B"] is True
    assert row["mean_diff"] > 0
    assert row["goldilocks_seed"] is True


def test_q2_call_labels_match_the_length_controlled_rule():
    def collapsed(pass_ab, gold, mono, corpus, suite):
        return {
            "corpus": corpus,
            "suite": suite,
            "pass_A": pass_ab,
            "pass_B": pass_ab,
            "goldilocks": gold,
            "monotone": mono,
            "missing_seed": False,
        }
    suites = lc.L1_SUITES
    corpora = lc.CORPORA
    rows = []
    for corpus in corpora:
        for suite in suites:
            rows.append(collapsed(True, False, False, corpus, suite))
    assert lc.q2_call(rows, suites=suites) == "literal_pass_not_goldilocks"
    rows = []
    for corpus in corpora:
        for i, suite in enumerate(suites):
            rows.append(collapsed(i < 2, True, False, corpus, suite))
    assert lc.q2_call(rows, suites=suites) == "rescued_goldilocks"
    rows = []
    for corpus in corpora:
        for suite in suites:
            rows.append(collapsed(False, False, False, corpus, suite))
    assert lc.q2_call(rows, suites=suites) == "still_refuted"
