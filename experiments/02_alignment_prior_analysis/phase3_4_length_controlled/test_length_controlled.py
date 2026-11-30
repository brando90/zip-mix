"""CPU tests for the length-controlled NCD condition. No corpus download."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

import length_controlled as lc  # noqa: E402
import prior_core as pc  # noqa: E402


def test_window_is_exact_and_rejects_short_documents():
    raw = ("alpha " * 1000).encode("utf-8")
    window = lc.fixed_window(raw, lc.WINDOW_BYTES)
    assert len(window) == lc.WINDOW_BYTES
    assert window == raw[: lc.WINDOW_BYTES]
    assert np.std([len(lc.fixed_window(raw, lc.WINDOW_BYTES))]) == 0
    with pytest.raises(ValueError):
        lc.fixed_window(b"too short", lc.WINDOW_BYTES)


def test_blocks_are_exact_nonoverlapping_prefix():
    texts = [f"item-{i:04d}-" + ("beta " * 30) for i in range(40)]
    blocks = lc.build_blocks(texts, window_bytes=128, n_blocks=4)
    assert len(blocks) == 4
    assert all(len(block) == 128 for block in blocks)
    blob = b"\n".join(text.encode("utf-8") for text in texts)
    assert b"".join(blocks) == blob[: 128 * 4]
    # Adjacent blocks do not share a byte offset.
    assert blocks[0] != blocks[1]
    with pytest.raises(ValueError):
        lc.build_blocks(["short"], window_bytes=128, n_blocks=4)


def test_ncd_trace_matches_score_one_byte_for_byte():
    document = b"compression alignment example"
    reference = b"compression distance example"
    cx = pc.gzip_len(document)
    cy = pc.gzip_len(reference)
    cxy = pc.gzip_len(document + reference)
    expected = pc.similarity_from_lengths(cx, cy, cxy)
    prepared = pc.prepare_suites({"probe": [reference]})
    got = pc.score_one(document, prepared, ks=())
    assert got["gzip_clen"] == cx
    assert got["s_mean_probe"] == pytest.approx(expected)
    assert got["s_max_probe"] == pytest.approx(expected)


def test_positive_control_copy_beats_shuffle_and_noise():
    phrase = b"The mitochondria produces adenosine triphosphate. "
    block = (phrase * 80)[:256]
    others = []
    for i in range(8):
        others.append((f"unrelated topic {i} " * 40).encode("utf-8")[:256])
    blocks = {"l1_mmlu": [block, *others], "l2_code": [block]}
    # run_controls expects 2048 only through gzip, not through a length assert,
    # but control_gap repeats short items up to 512 bytes. Use full windows.
    window = (phrase * 200)[: lc.WINDOW_BYTES]
    other_windows = []
    for i in range(8):
        other_windows.append((f"unrelated topic {i} about geology and law. " * 80).encode("utf-8")[: lc.WINDOW_BYTES])
    code = (b"def add(a, b):\n    return a + b\n" * 100)[: lc.WINDOW_BYTES]
    controls = lc.run_controls({"l1_mmlu": [window, *other_windows], "l2_code": [code]})
    assert controls["ok"] is True
    assert controls["pos_max"] > 0.5
    assert controls["self_similarity_l1"] > 0.5
    assert controls["real_beats_shuffled"] is True
    assert controls["shuffled_similarity"] < controls["self_similarity_l1"]


def test_equal_length_copy_exceeds_shuffled_reference():
    block = (b"for (int i = 0; i < n; i++) sum += a[i];\n" * 80)[:512]
    gap = lc.shuffled_is_worse(block, seed=0)
    assert len(lc.shuffled_block(block, seed=0)) == len(block)
    assert gap["real"] > 0.5
    assert gap["real_beats_shuf"] is True
    assert gap["real"] > gap["shuf"]


def test_planted_mid_band_passes_and_flat_similarity_fails():
    rng = np.random.default_rng(7)
    n = 400
    cr = np.concatenate([
        rng.uniform(0.40, 0.49, 80),   # B1, low band
        rng.uniform(0.68, 0.79, 160),  # B4-B5
        rng.uniform(0.81, 0.95, 160),  # B6-B7
    ])
    buckets = pc.assign_p7_array(cr)
    scores = np.where(np.isin(buckets, [3, 4]), 0.20, 0.05)
    length = rng.integers(2048, 9000, size=n)
    window = np.full(n, lc.WINDOW_BYTES)
    frame = pd.DataFrame({
        "cr_lz4_win": cr,
        "full_byte_length": length,
        "window_bytes": window,
        "cr_gzip_win": cr,
        "s_mean_l1_mmlu": scores,
    })
    planted = lc.summarize_draw(frame, "cr_lz4_win", "l1_mmlu", "zipfit_mean", n_perm=300, n_boot=40)
    assert planted["pass_A"] is True
    assert planted["pass_B"] is True
    assert planted["goldilocks_seed"] is True
    assert planted["window_std"] == 0.0

    frame["s_mean_l1_mmlu"] = 0.05
    flat = lc.summarize_draw(frame, "cr_lz4_win", "l1_mmlu", "zipfit_mean", n_perm=300, n_boot=40)
    assert abs(flat["excess_mid"]) < 1e-3
    assert flat["pass_A"] is False
    assert flat["pass_B"] is False


def _row(corpus, suite, pass_a, pass_b, goldilocks=False, monotone=False, missing=False):
    return {
        "corpus": corpus,
        "suite": suite,
        "pass_A": pass_a,
        "pass_B": pass_b,
        "goldilocks": goldilocks,
        "monotone": monotone,
        "missing_seed": missing,
    }


def test_q2_call_labels_refutation_goldilocks_and_monotone():
    suites = lc.L1_SUITES
    corpora = lc.CORPORA
    refuted = [
        _row(c, s, False, False)
        for c in corpora for s in suites
    ]
    assert lc.q2_call(refuted, corpora, suites) == "still_refuted"

    # 5 of 9 pass A and B, without a goldilocks or monotone majority: partial.
    partial = []
    n_pass = 0
    for c in corpora:
        for s in suites:
            take = n_pass < 5
            partial.append(_row(c, s, take, take, goldilocks=False, monotone=False))
            n_pass += 1
    assert lc.q2_call(partial, corpora, suites) == "partial"

    gold = [
        _row(c, s, True, True, goldilocks=True, monotone=False)
        for c in corpora for s in suites
    ]
    assert lc.q2_call(gold, corpora, suites) == "rescued_goldilocks"

    mono = [
        _row(c, s, True, True, goldilocks=False, monotone=True)
        for c in corpora for s in suites
    ]
    assert lc.q2_call(mono, corpora, suites) == "literal_pass_but_monotone"

    literal = [
        _row(c, s, True, True, goldilocks=False, monotone=False)
        for c in corpora for s in suites
    ]
    assert lc.q2_call(literal, corpora, suites) == "literal_pass_not_goldilocks"

    missing = list(refuted)
    missing[0] = _row(missing[0]["corpus"], missing[0]["suite"], False, False, missing=True)
    assert lc.q2_call(missing, corpora, suites) == "incomplete"


def test_length_and_retarget_calls():
    rows = []
    for corpus in lc.CORPORA:
        for suite in lc.L2_SUITES:
            for seed in lc.CORPUS_SEEDS:
                rows.append({
                    "corpus": corpus,
                    "suite": suite,
                    "seed": seed,
                    "window_std": 0.0,
                    "spearman_length_score": 0.04,
                })
    assert lc.length_call(rows) == "length_decoupled"
    rows[0]["window_std"] = 3.0
    assert lc.length_call(rows) == "window_length_not_fixed"
    for row in rows:
        row["window_std"] = 0.0
        if row["corpus"] == "pile":
            row["spearman_length_score"] = -0.80
    assert lc.length_call(rows) == "length_still_confounded"

    assert lc.retarget_call([0.2, 0.4, 0.7]) == "retargets"
    assert lc.retarget_call([0.991, 0.997, 0.999]) == "still_tied"
    assert lc.retarget_call([0.85, 0.96]) == "partial_retarget"


def test_majority_requires_two_of_three_seeds():
    assert lc.majority_flag([True, True, False]) == "pass"
    assert lc.majority_flag([True, False, False]) == "fail"
    assert lc.majority_flag([True, True]) == "missing_seed"


def test_suite_registry_has_two_conditions_of_three():
    assert len(lc.L1_SUITES) == 3
    assert len(lc.L2_SUITES) == 3
    assert set(lc.L1_SUITES).isdisjoint(lc.L2_SUITES)
    assert lc.WINDOW_BYTES == 2048
    assert lc.N_BLOCKS == 32
    assert lc.PREDICTIONS["L1"]["q2_zipfit"] == "still_refuted"
    assert lc.PREDICTIONS["L2"]["q2_zipfit"] == "still_refuted"
    assert lc.PREDICTIONS["L2"]["retarget"] == "retargets"
    assert "college_biology" in lc.MMLU_STEM_BIO_SUBJECTS
    assert "professional_medicine" not in lc.MMLU_STEM_BIO_SUBJECTS


def test_pairwise_spearman_on_a_fixed_frame():
    n = 40
    frame = pd.DataFrame({
        "s_mean_l2_mmlu_stem_bio": np.linspace(0, 1, n),
        "s_mean_l2_gsm8k_solutions": np.linspace(0, 1, n),
        "s_mean_l2_code": np.linspace(1, 0, n),
    })
    pairs = lc.pairwise_spearman(frame, lc.L2_SUITES, "zipfit_mean")
    assert len(pairs) == 3
    by = {(p["suite_a"], p["suite_b"]): p["spearman"] for p in pairs}
    assert by[("l2_mmlu_stem_bio", "l2_gsm8k_solutions")] == pytest.approx(1.0)
    assert by[("l2_mmlu_stem_bio", "l2_code")] == pytest.approx(-1.0)
