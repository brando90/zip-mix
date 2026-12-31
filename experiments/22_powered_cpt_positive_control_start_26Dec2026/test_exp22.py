#!/usr/bin/env python3
"""Unit tests for Experiment 22 (macro two-way bootstrap CI, int32 >65535 vocab safety)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

# Several sibling experiments have their own analyze.py. Avoid cross-test imports.
spec = importlib.util.spec_from_file_location("_e22_analysis_test", Path(__file__).with_name("analyze.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)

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
    ci = analysis.bootstrap_macro_twoway_ci([d1, d2], n_draws=2000, rng_seed=0)
    assert ci[0] > 0.5 and ci[1] < 2.5
    per_seed = np.mean([d1.mean(axis=1), d2.mean(axis=1)], axis=0)
    t_ci = analysis.paired_t_ci(per_seed)
    assert t_ci[0] < per_seed.mean() < t_ci[1]


def test_partial_legacy_version_fields_cannot_verify_environment() -> None:
    ARMS, check_seed_metadata = analysis.ARMS, analysis.check_seed_metadata

    old = {"exact_qwen_tokens_trained": 59998208, "model_id": "test"}
    legacy = check_seed_metadata([old] * len(ARMS), 310)
    assert not legacy["logged_settings_match"]
    assert "transformers_version" in legacy["missing_fields"]
    current = dict(old, transformers_version="v1", torch_version="v2", nll_reduction_dtype="float32")
    assert check_seed_metadata([current] * len(ARMS), 311)["logged_settings_match"]
    assert not check_seed_metadata([current] + [old] * (len(ARMS) - 1), 311)["logged_settings_match"]
    assert not check_seed_metadata([current], 311)["logged_settings_match"]
    for key in current:
        with np.testing.assert_raises_regex(ValueError, key):
            check_seed_metadata([current, {**current, key: "different"}], 311)


def test_legacy_and_float32_nll_reductions() -> None:
    from types import SimpleNamespace
    import torch
    from train_exp22 import eval_nll_ids

    class ConstantLogits(torch.nn.Module):
        def forward(self, input_ids):
            return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 3), dtype=torch.bfloat16))

    tokens = np.array([[0, 1, 2], [0, 2, 1], [1, 1, 1]])
    model = ConstantLogits()
    current = eval_nll_ids(model, tokens, batch_size=2, device="cpu", reduction_dtype="float32")
    legacy = eval_nll_ids(model, tokens, batch_size=2, device="cpu")
    np.testing.assert_allclose(current, np.log(3), rtol=1e-7)
    np.testing.assert_array_equal(legacy, np.full(3, torch.tensor(np.log(3), dtype=torch.bfloat16).item()))
    assert not np.array_equal(current, legacy)


def test_legacy_receipt_hashes_and_missing_cells(tmp_path, monkeypatch) -> None:
    import hashlib
    import json
    import sys

    # Only one full arm. No paired contrasts, no bootstrap or statistical test.
    arm = analysis.ARMS[0]
    for seed in [310, 311, 312]:
        cell = tmp_path / f"{arm}_seed{seed}"
        cell.mkdir()
        np.savez(cell / "heldout_nll.npz", target_nll=[1., 3.], broad_nll=[2., 4.])
        np.savez(cell / "downstream_preds.npz", **{bn: [True, False] for bn in analysis.ALL_BENCHES})
        (cell / "metrics.json").write_text(json.dumps({
            "status": "complete", "arm": arm, "seed": seed, "model_id": "fixture",
            "exact_qwen_tokens_trained": 16, "elapsed_sec": 1, "target_nll_mean": 2., "broad_nll_mean": 3.,
            "downstream": {bn: 50. for bn in analysis.ALL_BENCHES},
        }))
    out = tmp_path / "test.json"
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--run-dir", str(tmp_path), "--out", str(out)])
    analysis.main()
    report = json.loads(out.read_text())
    assert report["completed_arms"] == [arm] and len(report["missing_cells"]) == 12
    assert not report["within_seed_checks"]["311"]["logged_settings_match"]
    provenance = report["per_cell_provenance"][cell.name]
    assert provenance["transformers_version_logged"] is None
    assert provenance["heldout_nll_sha256"] == hashlib.sha256((cell / "heldout_nll.npz").read_bytes()).hexdigest()
    np.savez(cell / "heldout_nll.npz", target_nll=[1., 2.], broad_nll=[2., 4.])
    with np.testing.assert_raises_regex(ValueError, "Incorrect target NLL"):
        analysis.main()
