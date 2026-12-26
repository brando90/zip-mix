#!/usr/bin/env python3
"""Unit tests for Experiment 22 (macro two-way bootstrap CI, int32 >65535 vocab safety)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

from analyze import bootstrap_macro_twoway_ci, paired_t_ci

E21_SCORE = Path(__file__).resolve().parents[1] / "21_stratified_collisionfree_125m_start_26Dec2026" / "score_target.py"
spec = importlib.util.spec_from_file_location("_e21_sc", E21_SCORE)
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def test_qwen_large_vocab_int32_scorers() -> None:
    rng = np.random.default_rng(123)
    vocab = 151936
    train = rng.integers(0, vocab, size=(40, 16), dtype=np.int32)
    train[:10] = rng.integers(140000, 140050, size=(10, 16), dtype=np.int32)
    dev = rng.integers(140000, 140050, size=(6, 16), dtype=np.int32)

    _, tf_max = st.compute_tfidf_max_and_centroid(train, dev, vocab_size=vocab, batch_size=20)
    dsir = st.compute_dsir_collisionfree(train, dev, vocab_size=vocab, bigram_buckets=4096, batch_size=20)
    assert tf_max[:10].mean() > tf_max[10:].mean() + 0.2
    assert dsir[:10].mean() > dsir[10:].mean() + 0.5


def test_macro_bootstrap_and_paired_t_ci() -> None:
    rng = np.random.default_rng(9)
    d1 = rng.normal(loc=2.0, scale=0.5, size=(3, 50))
    d2 = rng.normal(loc=1.0, scale=0.5, size=(3, 80))
    ci = bootstrap_macro_twoway_ci([d1, d2], n_draws=2000, rng_seed=0)
    assert ci[0] > 0.5 and ci[1] < 2.5
    per_seed = np.mean([d1.mean(axis=1), d2.mean(axis=1)], axis=0)
    t_ci = paired_t_ci(per_seed)
    assert t_ci[0] < per_seed.mean() < t_ci[1]
