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


def test_code_qa_decontam_catches_exact_and_13gram(tmp_path) -> None:
    from prepare_code_qa_split import find_contaminated_candidates
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    s_shared = "for i in range(10): print(i, x + y * 2, alpha, beta, gamma, delta, epsilon, zeta)\n" * 4
    s_clean = "while node is not None: balance tree height left right parent child value key item\n" * 4
    row_train = np.array(tok.encode(s_shared)[:64], dtype=np.uint16)
    row_other = np.array(tok.encode("import math\n" * 40)[:64], dtype=np.uint16)
    train_arr = np.stack([row_train, row_other], axis=0)
    p = tmp_path / "train_tokens.npy"
    np.save(p, train_arr)

    cand_exact = row_train.copy()
    cand_gram = np.array(tok.encode("prefix_change " + s_shared)[:64], dtype=np.uint16)
    cand_clean = np.array(tok.encode(s_clean)[:64], dtype=np.uint16)

    exact_hits, gram_hits = find_contaminated_candidates([cand_exact, cand_gram, cand_clean], p, workers=1)
    assert 0 in exact_hits
    assert 1 in gram_hits
    assert 2 not in exact_hits and 2 not in gram_hits


def test_code_qa_two_pass_blocks_cross_subdomain_dev_eval_overlap() -> None:
    from prepare_code_qa_split import select_globally_disjoint_dev_eval
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    shared = "shared thirteen word sequence alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
    cands = [
        np.array(tok.encode("github dev unique one two three four five six seven eight nine ten eleven twelve thirteen"), dtype=np.uint16),
        np.array(tok.encode("github eval contaminated " + shared), dtype=np.uint16),
        np.array(tok.encode("github eval clean red orange yellow green blue indigo violet cyan magenta lime teal olive"), dtype=np.uint16),
        np.array(tok.encode("stackexchange dev " + shared), dtype=np.uint16),
        np.array(tok.encode("stackexchange eval clean dog cat bird fish whale horse sheep goat cow pig duck swan"), dtype=np.uint16),
    ]
    doms = ["Github", "Github", "Github", "StackExchange", "StackExchange"]
    doc_ids = [1, 2, 3, 4, 5]
    dev_sel, eval_sel, dropped = select_globally_disjoint_dev_eval(
        cands, doms, doc_ids, set(), ["Github", "StackExchange"], 1, 1, lambda b: tok.decode(b.tolist())
    )
    assert dropped == 1
    assert np.array_equal(eval_sel["Github"][0], cands[2])
