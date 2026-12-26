#!/usr/bin/env python3
"""Unit tests for Experiment 21 (stratified ES parity, collision-free DSIR, vectorized TF-IDF)."""
from __future__ import annotations

import numpy as np
from score_target import compute_dsir_collisionfree, compute_tfidf_max_and_centroid
from train_exp21 import allocate_domain_counts, stratified_sample_without_replacement_es


def test_stratified_es_exact_domain_parity_and_no_repetition() -> None:
    rng = np.random.default_rng(0)
    domain = np.repeat(np.arange(10, dtype=np.int16), 500)
    dw = np.array([0.05, 0.05, 0.15, 0.05, 0.10, 0.20, 0.15, 0.05, 0.10, 0.10])
    s1 = rng.normal(size=len(domain)).astype(np.float32)
    s2 = rng.normal(size=len(domain)).astype(np.float32)

    idx_flat, d_flat = stratified_sample_without_replacement_es(domain, None, dw, total_k=1300, tilt_ratio=1.0, seed=42)
    idx_a, d_a = stratified_sample_without_replacement_es(domain, s1, dw, total_k=1300, tilt_ratio=4.0, seed=42)
    idx_b, d_b = stratified_sample_without_replacement_es(domain, s2, dw, total_k=1300, tilt_ratio=4.0, seed=42)

    assert len(np.unique(idx_flat)) == 1300
    assert len(np.unique(idx_a)) == 1300
    assert len(np.unique(idx_b)) == 1300
    assert d_flat["domain_counts_trained"] == d_a["domain_counts_trained"] == d_b["domain_counts_trained"]
    # Realized top/bottom decile tilt should be strongly > 1.8x at 26% sampling fraction
    assert d_a["realized_top_vs_bottom_decile_ratio"]["5"] > 1.8


def test_allocate_domain_counts_respects_caps() -> None:
    caps = np.array([100, 100, 100])
    dw = np.array([0.80, 0.10, 0.10])
    c = allocate_domain_counts(caps, dw, total_k=150)
    assert c.sum() == 150
    assert np.all(c <= caps)
    assert c[0] == 100


def test_vectorized_tfidf_matches_naive() -> None:
    rng = np.random.default_rng(7)
    vocab = 50
    train = rng.integers(0, vocab, size=(60, 16), dtype=np.uint16)
    dev = rng.integers(0, vocab, size=(8, 16), dtype=np.uint16)
    cent, mx = compute_tfidf_max_and_centroid(train, dev, vocab_size=vocab, batch_size=25)

    # Naive reference
    df = np.zeros(vocab)
    for row in train:
        df[np.unique(row)] += 1.0
    idf = np.log((1.0 + len(train)) / (1.0 + df)) + 1.0
    dev_mat = np.zeros((len(dev), vocab))
    for j, row in enumerate(dev):
        u, c = np.unique(row, return_counts=True)
        v = np.zeros(vocab)
        v[u] = c * idf[u]
        dev_mat[j] = v / np.linalg.norm(v)
    q_cent = np.bincount(dev.reshape(-1), minlength=vocab) * idf
    q_cent /= np.linalg.norm(q_cent)

    for i, row in enumerate(train):
        u, c = np.unique(row, return_counts=True)
        v = np.zeros(vocab)
        v[u] = c * idf[u]
        v /= np.linalg.norm(v)
        assert abs(cent[i] - float(v @ q_cent)) < 1e-5
        assert abs(mx[i] - float((dev_mat @ v).max())) < 1e-5


def test_collisionfree_dsir_prefers_target_tokens() -> None:
    rng = np.random.default_rng(11)
    vocab = 200
    train = rng.integers(0, 100, size=(200, 16), dtype=np.uint16)
    # Inject target-specific tokens [150..199] into first 20 rows and dev
    train[:20] = rng.integers(150, 200, size=(20, 16), dtype=np.uint16)
    dev = rng.integers(150, 200, size=(12, 16), dtype=np.uint16)
    sc = compute_dsir_collisionfree(train, dev, vocab_size=vocab, bigram_buckets=1024, batch_size=64)
    assert sc[:20].mean() > sc[20:].mean() + 0.5
