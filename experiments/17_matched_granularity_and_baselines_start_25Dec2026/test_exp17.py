"""Unit tests for Experiment 17 matched-granularity scorers, trainer validation, and analysis."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from prepare_scores import compute_bpe_tfidf, compute_dsir, _deflate_len
from analyze import bootstrap_seed_ci, bootstrap_twoway_ci, exact_sign_p, holm_adjust


def test_bpe_tfidf_centroid_vs_max_distinguishes_bimodal_dev():
    vocab = 200
    # 30 dev blocks from sub-domain A (tokens 1..16), 4 from sub-domain B (tokens 100..115)
    dev_a = np.tile(np.arange(1, 17, dtype=np.int64), (30, 1))
    dev_b = np.tile(np.arange(100, 116, dtype=np.int64), (4, 1))
    dev = np.vstack([dev_a, dev_b])
    train = np.vstack([
        np.arange(1, 17, dtype=np.int64),      # sub-domain A chunk
        np.arange(100, 116, dtype=np.int64),   # sub-domain B chunk
        np.arange(150, 166, dtype=np.int64),   # unrelated chunk
    ])
    cent, mx = compute_bpe_tfidf(train, dev, vocab)
    # Centroid heavily favors A over B; max treats both A and B equally (~1.0)
    assert cent[0] > cent[1] * 2.0
    assert np.isclose(mx[0], mx[1], atol=1e-5)
    assert mx[1] > mx[2] + 0.5


def test_dsir_prefers_target_ngrams():
    rng = np.random.default_rng(7)
    dev = np.tile(np.arange(10, 26, dtype=np.int64), (8, 1))
    train = np.vstack([
        np.arange(10, 26, dtype=np.int64),
        rng.integers(50, 150, size=(30, 16), dtype=np.int64),
    ])
    scores = compute_dsir(train, dev, n_buckets=512)
    assert scores[0] > scores[1:].max()


def test_config_rejects_reused_seeds_and_validates_frozen():
    import train as exp17_train

    cfg_path = Path(__file__).parent / "config.json"
    raw = json.loads(cfg_path.read_text())
    cfg = exp17_train.Config(**raw)
    cfg.validate()

    bad = dict(raw)
    bad["seeds"] = [105, 106]
    with pytest.raises(ValueError, match="strictly fresh seeds"):
        exp17_train.Config(**bad).validate()


def test_analysis_bootstrap_and_holm():
    D = np.full((8, 50), -0.02, dtype=np.float64)
    D[:, ::2] -= 0.005
    D[:, 1::2] += 0.005
    ci_s = bootstrap_seed_ci(D.mean(axis=1), n_draws=2000)
    ci_tw = bootstrap_twoway_ci(D, n_draws=2000)
    assert ci_s[0] < 0 and ci_s[1] < 0
    assert ci_tw[0] < 0 and ci_tw[1] < 0
    assert np.isclose(exact_sign_p(D.mean(axis=1)), 2.0 / 256.0)
    assert holm_adjust([0.01, 0.04, 0.20]) == [0.03, 0.08, 0.20]
