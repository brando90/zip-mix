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


def test_clean_cohort_keeps_unrounded_per_seed_and_checks_identity(tmp_path, monkeypatch) -> None:
    import run_part_a_c2_scaleup as runner

    # Bypass the statistical procedures. This fixture checks input alignment and masking only.
    monkeypatch.setattr(runner.e21_analyze, "bootstrap_twoway_ci", lambda _: [0., 0.])
    monkeypatch.setattr(runner.e21_analyze, "paired_t_ci", lambda _: [0., 0.])
    seeds = [210, 211, 212, 213, 214]
    arms = runner.e21_analyze.ARMS
    gzip_arm = "doge_chunk_gzip_max_tilt4x"
    ref = {"seeds": seeds, "arm_summary": {}}
    deltas = np.arange(1, 6) * (2. ** -25)
    for arm in arms:
        values = deltas if arm == gzip_arm else np.zeros(5)
        ref["arm_summary"][arm] = {
            "target_nll_per_seed": (1 + values / 2).tolist(),
            "broad_nll_per_seed": (1 - values / 2).tolist(),
        }
        for seed, value in zip(seeds, values):
            cell = tmp_path / f"{arm}_seed{seed}"
            cell.mkdir()
            np.savez(cell / "heldout_nll.npz", target_nll=[1 + value, 1], broad_nll=[1, 1 - value])
    mask = np.array([True, False])
    result = runner.eval_exp21_clean_subset(tmp_path, mask, ~mask, seeds, reference=ref)
    u3 = result["contrasts"]["U3_gzip_vs_dsir"]
    assert u3["target_clean_per_seed"] == deltas.tolist()
    assert u3["broad_clean_per_seed"] == (-deltas).tolist()
    assert u3["target_all_per_seed"] == (deltas / 2).tolist()
    ref["arm_summary"][gzip_arm]["target_nll_per_seed"][1] += .001
    with np.testing.assert_raises_regex(ValueError, "frozen cohort"):
        runner.eval_exp21_clean_subset(tmp_path, mask, ~mask, seeds, reference=ref)
    with np.testing.assert_raises_regex(ValueError, "clean mask"):
        runner.eval_exp21_clean_subset(tmp_path, mask & ~mask, ~mask, seeds)


def test_audit_does_not_infer_coverage_from_frozen_partial_receipt() -> None:
    import json
    from pathlib import Path
    from run_part_a_c2_scaleup import audit_verdicts

    frozen = json.loads((Path(__file__).parent / "results/part_a_c2_scaleup.json").read_text())
    e22 = frozen["H24_A_exp22_fullpool_and_mcq_audit"]["clean_subset_reanalysis_clean_paired_exp22"]
    verdicts = audit_verdicts(frozen["H24_A_exp21_fullpool_audit"], e22)
    assert not verdicts["H24_A_all_4_registered_cohorts_evaluated"]
    assert not verdicts["H24_A_fullpool_decontam_clean_subset_invariance"]


def test_margin_option_preserves_zero_null_and_separates_threshold() -> None:
    # A constant fixture exactly on the boundary must have centered p = 1.
    data = np.full(30, 18.)
    original = paired_diff_boot_and_signflip(data, n_draws=99, rng_seed=1)
    with_margin = paired_diff_boot_and_signflip(data, n_draws=99, rng_seed=1, margin=18.)
    assert all(with_margin[k] == v for k, v in original.items())
    assert original["p_perm_twosided"] == 0.01
    assert with_margin["p_perm_twosided_vs_margin"] == 1.
    assert with_margin["p_perm_onesided_gt_margin"] == 1.


def test_holm_requires_original_families_and_handles_interleaved_labels() -> None:
    from run_part_b_c1_compact import adjust_mechanistic_tests

    ps = [
        (f"{family}:{t}:{test}", .001 if family == "B1" else .02)
        for t in ("pubmed", "legal_patent", "code_qa")
        for family, tests in (("B1", ["ic_star", "ic_max"]), ("B2", ["delta_tree", "delta_lz77_fixed"]))
        for test in tests
    ]
    joint, sub = adjust_mechanistic_tests(ps)
    assert joint["B1:pubmed:ic_star"] == .012
    assert sub["B1:pubmed:ic_star"] == .006
    assert joint["B2:code_qa:delta_tree"] == sub["B2:code_qa:delta_tree"] == .12
    for broken in (ps[:-1], ps[:-1] + ps[:1], ps[:-1] + [(ps[-1][0], float("nan"))]):
        with np.testing.assert_raises(ValueError):
            adjust_mechanistic_tests(broken)


def test_audit_gates_require_base_all_cohorts_and_unrounded_limits() -> None:
    import run_part_a_c2_scaleup as runner

    e21 = {}
    for target, key, _, _ in runner.COHORTS:
        e21.setdefault(target, {})[key] = {
            "max_abs_nll_shift": .001,
            "contrasts": {cid: {"target_clean_paired_t4_ci95": [-.1, 0.]} for cid, _, _ in runner.e21_analyze.CONTRASTS},
        }
    e22 = {"base_unmodified_clean": {"n": 1}, "max_abs_nll_shift": .001, "max_abs_macro_pp_shift": .30,
           "contrasts": {cid: {} for cid, _, _ in runner.e22_analyze.CONTRASTS}}
    assert all(runner.audit_verdicts(e21, e22).values())
    assert not any(runner.audit_verdicts(e21, {**e22, "base_unmodified_clean": None}).values())
    assert not any(runner.audit_verdicts({"legal_patent": e21["legal_patent"]}, e22).values())
    passed = "H24_A_fullpool_decontam_clean_subset_invariance"
    assert not runner.audit_verdicts(e21, {**e22, "max_abs_nll_shift": .0010000001})[passed]
    assert not runner.audit_verdicts(e21, {**e22, "max_abs_macro_pp_shift": .3000001})[passed]
    for target, key, _, _ in runner.COHORTS:
        ci = e21[target][key]["contrasts"]["U3_gzip_vs_dsir"]["target_clean_paired_t4_ci95"]
        ci[1] = -1e-10
        assert not runner.audit_verdicts(e21, e22)[passed]
        ci[1] = 0.
