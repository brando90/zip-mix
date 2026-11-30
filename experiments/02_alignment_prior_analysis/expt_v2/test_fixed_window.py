"""Deterministic CPU unit tests for Experiment 02 expt_v2 fixed 1,024-byte window control."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

EXPT_V2_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = EXPT_V2_DIR.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(EXPT_V2_DIR))

import prior_core as pc  # noqa: E402
import run_fixed_window as rfw  # noqa: E402


def _make_synthetic_corpus(n_docs: int = 30, prefix: str = "doc") -> pd.DataFrame:
    rows = []
    for i in range(n_docs):
        # Mix compressible and less-compressible bytes, all >= 1024 bytes
        unit = f"{prefix}-{i:04d}-alpha-beta-gamma-0123456789 " * 50
        rows.append({"doc_id": f"{prefix}_{i:05d}", "text": unit, "domain": f"dom_{i % 3}"})
    return pd.DataFrame(rows)


def test_disjoint_draws_and_exact_1024_slice():
    df = _make_synthetic_corpus(36)
    # Inject 3 short rows that must be filtered out
    df.loc[0, "text"] = "too short"
    df.loc[5, "text"] = "x" * 1023
    draws = rfw.sample_disjoint_draws(df, n_draws=3, n_per_draw=10, seed=123, window_bytes=1024)
    assert len(draws) == 3
    seen = set()
    for d in draws:
        assert len(d) == 10
        ids = set(d["doc_id"])
        assert not (ids & seen)
        seen.update(ids)
        for txt in d["text"]:
            assert len(txt.encode("utf-8")) >= 1024


def test_score_draw_rows_fixes_window_bytes_and_populates_dual_cr_axes():
    df = _make_synthetic_corpus(8)
    refs = {
        "mmlu": ["Question 1: What is the capital of France?\nA. Paris\nB. Lyon"],
        "gsm8k": ["Alice has 3 apples and buys 4 more."],
        "arc": ["Why does ice float on water?\nA. Lower density\nB. Higher mass"],
    }
    prepared = pc.prepare_suites(refs, level=pc.GZIP_LEVEL)
    scored, elapsed = rfw.score_draw_rows("fineweb_edu", 0, df, prepared, workers=1)
    assert elapsed >= 0.0
    assert len(scored) == 8
    assert np.all(scored["window_bytes"].to_numpy() == 1024)
    assert np.all(scored["full_byte_length"].to_numpy() >= 1024)
    assert "cr_lz4_win" in scored.columns
    assert "cr_lz4_full" in scored.columns
    for suite in pc.SUITES:
        assert f"s_mean_{suite}" in scored.columns
        assert f"s_max_{suite}" in scored.columns


def test_planted_mid_band_vs_flat_signal_decision_logic():
    rng = np.random.default_rng(7)
    n = 400
    cr = np.concatenate([
        rng.uniform(0.68, 0.78, 200),  # B4-B5
        rng.uniform(0.81, 0.94, 200),  # B6-B7
    ])
    buckets = pc.assign_p7_array(cr)
    lengths = rng.integers(1024, 8192, size=n)

    # Planted mid-band higher similarity -> A and B pass
    s_planted = np.where(np.isin(buckets, [3, 4]), 0.12, 0.03)
    res_planted = pc.summarize_scores(s_planted, buckets, lengths, cr, n_perm=300, n_boot=50)
    assert res_planted["pass_A"] is True
    assert res_planted["pass_B"] is True

    # Flat constant similarity -> excess ~ 0 and A & B fail
    s_flat = np.full(n, 0.05)
    res_flat = pc.summarize_scores(s_flat, buckets, lengths, cr, n_perm=300, n_boot=50)
    assert abs(res_flat["excess_mid"]) < 1e-3
    assert res_flat["pass_A"] is False
    assert res_flat["pass_B"] is False


def test_positive_control_passes():
    refs = {
        "mmlu": [
            {"text": "Question A: Which particle carries negative charge?\nA. Electron\nB. Proton"},
            {"text": "Question B: What is the derivative of sin(x)?\nA. cos(x)\nB. -cos(x)"},
            {"text": "Question C: Which organ filters blood?\nA. Kidney\nB. Heart"},
        ]
    }
    gap = rfw.run_positive_controls(refs)
    assert gap["pos_max"] > 0.5
    assert gap["max_beats_mean"] is True
    assert gap["copy_beats_noise"] is True
