#!/usr/bin/env python3
"""Unit tests for Experiment 21 (stratified ES parity, collision-free DSIR, vectorized TF-IDF)."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest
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


class _OfflineWordTokenizer:
    """Deterministic air-gapped fallback tokenizer when HuggingFace 'gpt2' cache is absent."""

    vocab_size = 50257

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {}
        self._i2w: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for tok in text.split():
            if tok not in self._w2i:
                idx = len(self._w2i) + 1
                self._w2i[tok] = idx
                self._i2w[idx] = tok
            ids.append(self._w2i[tok])
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._i2w.get(int(i), f"tok{int(i)}") for i in ids)


def _get_gpt2_or_offline_tok():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("gpt2", local_files_only=True), False
    except Exception:
        return _OfflineWordTokenizer(), True


def test_code_qa_decontam_catches_exact_and_13gram(tmp_path, monkeypatch) -> None:
    import prepare_code_qa_split as pmod

    tok, _ = _get_gpt2_or_offline_tok()
    monkeypatch.setattr(pmod.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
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

    exact_hits, gram_hits = pmod.find_contaminated_candidates([cand_exact, cand_gram, cand_clean], p, workers=1)
    assert 0 in exact_hits
    assert 1 in gram_hits
    assert 2 not in exact_hits and 2 not in gram_hits


def test_code_qa_two_pass_blocks_cross_subdomain_dev_eval_overlap() -> None:
    from prepare_code_qa_split import select_globally_disjoint_dev_eval

    tok, _ = _get_gpt2_or_offline_tok()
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


def test_code_broad_screen_preserves_source_and_masks_train_and_dev_hits(tmp_path):
    import prepare_code_qa_split as pmod

    class Tok:
        def decode(self, ids):
            return " ".join(str(i) for i in ids)

    dev = np.arange(14, dtype=np.uint16)[None, :]
    target = dev + 40
    broad = np.vstack((dev, dev + 1, dev + 50, dev + 70, dev + 90))
    domains = np.arange(len(broad))
    np.save(tmp_path / "train_tokens.npy", broad[2:4])
    np.save(tmp_path / "train_domain.npy", domains[2:4])
    np.savez(tmp_path / "code_qa_dev.npz", tokens=dev)
    np.savez(tmp_path / "code_qa_eval_target.npz", tokens=target)
    orig = tmp_path / "original.npz"
    np.savez(orig, tokens=broad, domain=domains)
    staged = tmp_path / "code_qa_eval_broad.npz"
    staged.symlink_to(orig)
    pmod.finish_split(tmp_path, dev, target, broad, domains, ({2}, {2, 3}), Tok(), {}, time.time())
    raw = tmp_path / "code_qa_eval_broad_unfiltered2048.npz"
    assert raw.read_bytes() == orig.read_bytes()
    with np.load(raw) as full, np.load(staged) as clean:
        np.testing.assert_array_equal(full["tokens"], broad)
        np.testing.assert_array_equal(clean["tokens"], broad[[4]])
        assert clean["domain"].tolist() == [4]
    man = json.loads((tmp_path / "code_qa_split_manifest.json").read_text())
    assert man["eval_broad_dev_overlap"] == 2
    assert man["eval_broad_excluded_indices"] == [0, 1, 2, 3]
    assert man["n_eval_broad_blocks"] == 1
    assert man["sha256"][staged.name] == pmod.sha256_file(staged)


def test_code_rejects_old_or_different_inputs(tmp_path):
    import prepare_code_qa_split as pmod

    frozen = pmod.RESULTS / "code_qa_split_manifest.json"
    (tmp_path / frozen.name).write_bytes(frozen.read_bytes())
    with pytest.raises(ValueError, match="strict Code split"):
        pmod.verify_code_pool(tmp_path, {})
    with pytest.raises(ValueError, match="frozen score"):
        pmod.verify_frozen_scores({})
    (tmp_path / "code_qa_dev.npz").write_bytes(b"not frozen")
    with pytest.raises(ValueError, match="frozen Code split"):
        pmod.reuse_frozen_code(tmp_path, 1, None, time.time())
