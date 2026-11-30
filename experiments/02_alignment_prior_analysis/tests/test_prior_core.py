"""Unit tests for the Phase 3 / Phase 4 scoring and prior functions.

These tests do not download corpora. They lock the definitions that the
pilot decision rule uses: P7 edges, Zip-Mix max versus ZIP-FIT mean,
sum-score alpha versus population share, and the length split.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import prior_core as pc


def test_gzip_length_matches_library_and_ignores_mtime():
    raw = b"The quick brown fox jumps over the lazy dog. " * 20
    assert pc.gzip_len(raw) == len(__import__("gzip").compress(raw, compresslevel=9, mtime=0))
    assert pc.gzip_len(raw) == len(__import__("gzip").compress(raw, compresslevel=9, mtime=123))


def test_ncd_hand_trace_on_a_repeated_string():
    doc = b"abc123 " * 80
    cx = pc.gzip_len(doc)
    cy = pc.gzip_len(doc)
    cxy = pc.gzip_len(doc + doc)
    hand = (cxy - min(cx, cy)) / max(cx, cy)
    assert pc.ncd_from_lengths(cx, cy, cxy) == pytest.approx(hand)
    sim = pc.similarity_from_lengths(cx, cy, cxy)
    assert sim == pytest.approx(1.0 - hand)
    assert sim > 0.5


def test_zipmix_max_exceeds_zipfit_mean_when_one_item_matches():
    item = b"alignment reference sentence about gravity and orbits. " * 4
    other = b"unrelated kitchen inventory of spoons and plates. " * 4
    gap = pc.control_gap(item, [other, b"third topic about rivers and silt. " * 4])
    assert gap["max_beats_mean"]
    assert gap["copy_beats_noise"]
    assert gap["pos_max"] > 0.5
    assert gap["pos_max"] > gap["pos_mean"]


def test_p7_edges_match_the_proposal():
    assert pc.assign_p7(0.0) == 0
    assert pc.assign_p7(0.499999) == 0
    assert pc.assign_p7(0.50) == 1
    assert pc.assign_p7(0.669999) == 2
    assert pc.assign_p7(0.67) == 3
    assert pc.assign_p7(0.729999) == 3
    assert pc.assign_p7(0.73) == 4
    assert pc.assign_p7(0.799999) == 4
    assert pc.assign_p7(0.80) == 5
    assert pc.assign_p7(0.899999) == 5
    assert pc.assign_p7(0.90) == 6
    assert pc.assign_p7(1.4) == 6
    values = np.array([0.1, 0.55, 0.66, 0.70, 0.75, 0.85, 1.1])
    assert list(pc.assign_p7_array(values)) == [pc.assign_p7(v) for v in values]


def test_flat_scores_have_near_zero_excess_despite_unbalanced_buckets():
    # B4+B5 hold 570 of 1000 documents. A constant score must not look concentrated.
    buckets = np.array([0] * 10 + [1] * 40 + [2] * 150 + [3] * 290 + [4] * 280 + [5] * 200 + [6] * 30)
    scores = np.full(len(buckets), 0.25)
    alpha = pc.alignment_prior(scores, buckets)
    share = pc.population_share(buckets)
    excess = pc.excess_weight(alpha, share)
    assert alpha.sum() == pytest.approx(1.0)
    assert abs((alpha[3] + alpha[4]) - (share[3] + share[4])) < 1e-4
    assert np.max(np.abs(excess)) < 1e-3
    # The sum-score weight still sits on the populous band. That is not a finding.
    assert (alpha[3] + alpha[4]) == pytest.approx(share[3] + share[4], abs=1e-3)
    assert (share[3] + share[4]) == pytest.approx(0.57)


def test_empty_bucket_gets_only_smoothing_mass():
    buckets = np.array([3, 3, 4, 4, 5])
    scores = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    alpha = pc.alignment_prior(scores, buckets)
    assert alpha[0] == pytest.approx(pc.TAU / (5.0 + pc.N_BUCKETS * pc.TAU))
    assert alpha.sum() == pytest.approx(1.0)


def test_planted_mid_band_beats_population_and_high_band():
    rng = np.random.default_rng(0)
    buckets = np.array([3] * 200 + [4] * 200 + [5] * 150 + [6] * 50 + [2] * 100)
    scores = np.where(np.isin(buckets, [3, 4]), 0.9, 0.1) + rng.normal(0, 0.01, len(buckets))
    length = np.full(len(buckets), 2000.0)
    cr = np.array([0.70] * 200 + [0.76] * 200 + [0.85] * 150 + [0.95] * 50 + [0.63] * 100)
    summary = pc.summarize_scores(
        scores, buckets, length, cr, n_perm=400, n_boot=200, perm_seed=1, boot_seed=2,
    )
    assert summary["excess_mid"] == pytest.approx(summary["alpha_mid"] - summary["pop_mid"])
    assert summary["excess_mid"] > 0.05
    assert summary["mean_diff"] > 0.5
    assert summary["pass_A"]
    assert summary["pass_B"]
    assert summary["perm_excess_p"] < 0.05
    assert summary["perm_diff_p"] < 0.05


def test_flat_permutation_does_not_reject():
    buckets = np.array([3] * 300 + [4] * 300 + [5] * 200 + [6] * 100 + [2] * 100)
    scores = np.full(len(buckets), 0.4)
    perm = pc.permutation_tests(scores, buckets, n_perm=200, seed=7)
    # Smoothing tau shifts a flat prior by a few millionths of a share. That is not concentration.
    assert abs(perm["excess_mid"]) < 1e-4
    assert perm["perm_excess_p"] > 0.05


def test_partial_correlation_removes_a_shared_length_factor():
    rng = np.random.default_rng(1)
    length = rng.uniform(500, 20000, 800)
    score = -0.001 * length + rng.normal(0, 0.05, 800)
    cr = 0.0008 * length + rng.normal(0, 0.05, 800)
    raw, raw_p = pc.spearman(score, cr)
    part, _part_p = pc.partial_pearson(score, cr, length)
    assert raw < -0.8
    assert raw_p < 1e-6
    assert abs(part) < 0.15


def test_partial_correlation_keeps_a_length_free_association():
    rng = np.random.default_rng(2)
    length = rng.uniform(500, 20000, 500)
    cr = rng.normal(0.75, 0.05, 500)
    score = 0.8 * cr + rng.normal(0, 0.01, 500)
    part, _ = pc.partial_pearson(score, cr, length)
    assert part > 0.8


def test_length_control_requires_three_eligible_quartiles():
    rows = [
        {"eligible": True, "mid_higher": True},
        {"eligible": True, "mid_higher": True},
        {"eligible": True, "mid_higher": True},
        {"eligible": True, "mid_higher": False},
    ]
    assert pc.length_control_flag(rows) == "pass"
    rows[2]["mid_higher"] = False
    assert pc.length_control_flag(rows) == "fail"
    rows[2]["eligible"] = False
    rows[3]["eligible"] = False
    assert pc.length_control_flag(rows) == "not_estimable"


def test_stratified_sample_hits_the_count_and_uses_every_group():
    groups = [list(range(0, 50)), list(range(50, 60)), list(range(60, 160))]
    order = pc.stratified_indices(groups, 30, seed=42)
    assert len(order) == 30
    assert len(set(order.tolist())) == 30
    # Second draw is identical.
    assert list(pc.stratified_indices(groups, 30, seed=42)) == list(order)
    quotas = pc.largest_remainder_quotas([50, 10, 100], 30)
    assert quotas.sum() == 30
    assert (quotas <= np.array([50, 10, 100])).all()
    assert quotas.min() >= 1


def test_majority_rule_keeps_a_missing_seed_visible():
    assert pc.criterion_majority([True, True, False]) == "pass"
    assert pc.criterion_majority([True, False, False]) == "fail"
    assert pc.criterion_majority([True, True]) == "missing_seed"


def test_prefix_scores_are_nested_and_max_is_at_least_the_mean():
    raw = b"document about prime numbers and modular arithmetic. " * 30
    items = [
        b"prime numbers and modular arithmetic appear here. " * 2,
        b"a cookbook paragraph about yeast and salt. " * 2,
        b"railway timetable for a coastal line. " * 2,
        b"prime modular " * 8,
    ]
    prepared = pc.prepare_suites({"toy": items})
    row = pc.score_one(raw, prepared, ks=(2,))
    assert row["s_max_toy"] >= row["s_mean_toy"]
    assert row["s_max_toy"] >= row["s_max_toy_k2"]
    assert row["n_sim_toy"] == 4
