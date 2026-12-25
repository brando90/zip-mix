"""Unit tests for Experiment 18 mechanistic & theoretical identities."""
from __future__ import annotations

import numpy as np

from analyze_mechanistic import (
    bpe_tfidf_scores,
    compress_deflate,
    dsir_ngram_scores,
    mutual_info_bytes,
    one_minus_ncd,
    partial_spearman,
    verify_theorem1_pair,
)


def test_theorem1_exact_identity_random_and_structured():
    samples = [
        b"The quick brown fox jumps over the lazy dog. " * 10,
        b"def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n" * 6,
        b"Patients with acute myocardial infarction received aspirin and heparin therapy. " * 8,
        bytes(range(256)) * 2,
    ]
    for x in samples:
        cx = compress_deflate(x)
        for y in samples:
            cy = compress_deflate(y)
            cxy = compress_deflate(x + y)
            lhs, rhs, err = verify_theorem1_pair(cx, cy, cxy)
            assert err < 1e-12, f"Theorem 1 violated: {lhs} vs {rhs} (err={err})"
            assert np.isclose(mutual_info_bytes(cx, cy, cxy), cx + cy - cxy)


def test_huffman_only_has_zero_lz77_substring_benefit():
    # Repeating the exact same 64-byte string twice helps LZ77 much more than Huffman-only
    block = b"clinical randomized controlled trial placebo double blind study "
    c1_def = compress_deflate(block, huffman_only=False)
    c2_def = compress_deflate(block + block, huffman_only=False)
    c1_huf = compress_deflate(block, huffman_only=True)
    c2_huf = compress_deflate(block + block, huffman_only=True)
    ic_def = mutual_info_bytes(c1_def, c1_def, c2_def)
    ic_huf = mutual_info_bytes(c1_huf, c1_huf, c2_huf)
    assert ic_def > ic_huf


def test_bpe_tfidf_and_dsir_ranking():
    rng = np.random.default_rng(0)
    vocab = 100
    dev = np.tile(np.arange(1, 17, dtype=np.int64), (4, 1))
    train = np.vstack([
        np.arange(1, 17, dtype=np.int64),  # exact match
        np.arange(50, 66, dtype=np.int64),  # disjoint
        rng.integers(20, 99, size=(20, 16), dtype=np.int64),
    ])
    cent, mx = bpe_tfidf_scores(train, dev, vocab)
    dsir = dsir_ngram_scores(train, dev, n_buckets=256)
    assert cent[0] > cent[1]
    assert mx[0] > mx[1]
    assert dsir[0] > dsir[1]


def test_partial_spearman_detects_negative_denominator_effect():
    rng = np.random.default_rng(42)
    ic = rng.uniform(50.0, 150.0, size=500)
    cx = rng.uniform(200.0, 600.0, size=500)
    cy = 300.0
    ncd_sim = ic / np.maximum(cx, cy)
    r = partial_spearman(ncd_sim, cx, ic)
    assert r < -0.7
