#!/usr/bin/env python3
"""Deterministic unit tests for Experiment 24 (decontamination predicates, Z_FIXED vs Z_HUFFMAN_ONLY,
partial Spearman + Holm-Bonferroni, gzip vs zlib wrapper identity, and exact zero-collision DSIR)."""
from __future__ import annotations

import gzip
import zlib
import numpy as np

from exp24_core import (
    agreement_metrics,
    bootstrap_and_perm_partial_spearman,
    build_strict_mcq_item_index,
    byte_js_divergence_bits,
    compute_dsir_50k_131k,
    compute_dsir_exact_zero_collision,
    compute_dsir_shared_10k,
    deflate_len,
    gzip_18b_len,
    holm_bonferroni,
    paired_diff_boot_and_signflip,
    scan_text_against_mcq_index,
)


def test_mcq_index_catches_short_questions_8grams_and_13grams() -> None:
    benches = {
        "medmcqa": [
            {"prompt": "Question: What is ATP?\nAnswer:", "choices": [" Energy", " Fat", " DNA", " RNA"]},
            {
                "prompt": "Question: Which cranial nerve supplies motor innervation to the lateral rectus muscle?\nAnswer:",
                "choices": [" Abducens", " Trochlear", " Oculomotor", " Facial"],
            },
        ],
        "pubmedqa": [
            {
                "prompt": (
                    "Abstract: Randomized clinical trials demonstrate significant reductions in systolic blood "
                    "pressure among elderly hypertensive cohorts.\nQuestion: Does treatment lower pressure?\nAnswer:"
                ),
                "choices": [" yes", " no", " maybe"],
            }
        ],
    }
    idx = build_strict_mcq_item_index(benches)
    # 1. Embedded short question ("What is ATP?" = 3 words < 8 words!) inside a 512-token prose chunk
    hits1 = scan_text_against_mcq_index("Biochemistry review note. Question: What is ATP? Answer: adenosine triphosphate.", idx)
    assert ("medmcqa", 0) in hits1
    # 2. 8-gram question+choices match across different formatting
    hits2 = scan_text_against_mcq_index("Study card: cranial nerve supplies motor innervation to the lateral rectus.", idx)
    assert ("medmcqa", 1) in hits2
    # 3. 13-gram abstract context leak
    hits3 = scan_text_against_mcq_index(
        "Prior meta-analysis: Randomized clinical trials demonstrate significant reductions in systolic blood pressure among elderly hypertensive cohorts.",
        idx,
    )
    assert ("pubmedqa", 0) in hits3
    # 4. Unrelated text has 0 hits
    assert len(scan_text_against_mcq_index("Quantum chromodynamics studies non-abelian gauge fields on a lattice.", idx)) == 0


def test_wrapper_identity_and_zfixed_static_huffman_zero_tree_overhead() -> None:
    rng = np.random.default_rng(42)
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz0123456789 \n", dtype=np.uint8)
    ic_fix, ic_huf, ic_u256 = [], [], []
    for _ in range(40):
        x = rng.choice(alphabet, size=440).tobytes()
        y = rng.choice(alphabet, size=440).tobytes()
        xu = rng.integers(0, 256, size=440, dtype=np.uint8).tobytes()
        yu = rng.integers(0, 256, size=440, dtype=np.uint8).tobytes()
        assert len(gzip.compress(x, compresslevel=6)) == gzip_18b_len(x) == deflate_len(x, wbits=15) + 12
        ic_fix.append(
            deflate_len(x, wbits=-15, strategy=zlib.Z_FIXED)
            + deflate_len(y, wbits=-15, strategy=zlib.Z_FIXED)
            - deflate_len(x + y, wbits=-15, strategy=zlib.Z_FIXED)
        )
        ic_u256.append(
            deflate_len(xu, wbits=-15, strategy=zlib.Z_FIXED)
            + deflate_len(yu, wbits=-15, strategy=zlib.Z_FIXED)
            - deflate_len(xu + yu, wbits=-15, strategy=zlib.Z_FIXED)
        )
        ic_huf.append(
            deflate_len(x, wbits=-15, strategy=zlib.Z_HUFFMAN_ONLY)
            + deflate_len(y, wbits=-15, strategy=zlib.Z_HUFFMAN_ONLY)
            - deflate_len(x + y, wbits=-15, strategy=zlib.Z_HUFFMAN_ONLY)
        )
    # 256-byte uniform triggers RFC-1951 stored blocks (BTYPE=00: exact 5-byte header+LEN+NLEN -> I_C == 5 B);
    # 38-char ASCII (<144) uses BTYPE=01 static Huffman (8 bits/byte, 0 dynamic tree header -> ~3.6 B vs >21 B dynamic tree)
    assert ic_u256 == [5] * 40
    assert abs(float(np.mean(ic_fix))) < 5.0
    assert float(np.mean(ic_huf)) - float(np.mean(ic_fix)) > 17.5
    assert byte_js_divergence_bits(b"aaaa", b"aaaa") == 0.0
    assert abs(byte_js_divergence_bits(b"aaaa", b"bbbb") - 1.0) < 1e-12


def test_partial_spearman_signflip_and_holm_bonferroni() -> None:
    rng = np.random.default_rng(99)
    ic = rng.uniform(10.0, 50.0, size=300)
    cx = rng.uniform(200.0, 400.0, size=300)
    sim = ic / np.maximum(cx, 260.0)
    res = bootstrap_and_perm_partial_spearman(sim, cx, ic, n_draws=500, rng_seed=99)
    assert res["estimate"] < -0.50 and res["ci95_boot"][1] < -0.40 and res["p_perm_twosided"] < 0.01

    dres = paired_diff_boot_and_signflip(np.full(50, 5.0) + rng.normal(0, 0.5, size=50), n_draws=500, rng_seed=99)
    assert dres["ci95_boot"][0] > 4.5 and dres["p_perm_twosided"] < 0.01

    adj = holm_bonferroni([0.04, 0.001, 0.20, 0.01])
    assert adj == [0.08, 0.004, 0.20, 0.03]

    ag = agreement_metrics(np.array([2.0, 4.0, 6.0]), np.array([1.0, 3.0, 5.0]))
    assert ag["pearson_r"] == 1.0 and ag["spearman_rho"] == 1.0 and ag["mae"] == 1.0 and ag["mean_bias_pred_minus_ref"] == 1.0


def test_exact_zero_collision_dsir_matches_collisionfree_when_buckets_exceed_v2() -> None:
    rng = np.random.default_rng(123)
    train = rng.integers(0, 64, size=(200, 32), dtype=np.uint16)
    dev = rng.integers(0, 64, size=(16, 32), dtype=np.uint16)
    exact_scores, meta = compute_dsir_exact_zero_collision(train, dev, vocab_size=64, alphas=(1.0, 0.01))
    assert meta["total_possible_bigrams_V2"] == 4096
    s_131k = compute_dsir_50k_131k(train, dev, vocab_size=64, bigram_buckets=65536, alpha=0.01)
    s_10k = compute_dsir_shared_10k(train, dev, n_buckets=128, alpha=1.0)
    assert len(s_10k) == 200
    # Ranking must be near-identical when hashed bucket table >> V^2
    from scipy.stats import spearmanr
    assert spearmanr(exact_scores[0.01], s_131k).statistic > 0.999
