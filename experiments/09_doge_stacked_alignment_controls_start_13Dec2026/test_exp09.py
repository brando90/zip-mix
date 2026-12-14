"""Deterministic CPU checks for Experiment 09 (no GPU, no data files)."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).parent


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, HERE / fn)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tr = _load("_exp09_train", "train.py")
an = _load("_exp09_analyze", "analyze.py")


def synth():
    rng = np.random.default_rng(7)
    return dict(tokens=rng.integers(0, 11, (24, 5), dtype=np.int32),
                domain=np.repeat([0, 1, 2], 8).astype(np.int32),
                bucket=np.tile([0, 0, 0, 0, 4, 4, 4, 4], 3).astype(np.int32),
                score=np.linspace(0.05, 0.99, 24, dtype=np.float32),
                mean_score=np.linspace(0.99, 0.05, 24, dtype=np.float32),
                cr=np.linspace(0.5, 0.95, 24, dtype=np.float32),
                dev_tokens=rng.integers(0, 11, (4, 5), dtype=np.int32))


def cfg(**kw):
    return tr.Config(vocab_size=11, seq_len=4, **kw)


def cell_mass(p, d):
    out = {}
    for dom, b in sorted(set(zip(d["domain"].tolist(), d["bucket"].tolist()))):
        out[(dom, b)] = p[(d["domain"] == dom) & (d["bucket"] == b)].sum()
    return out


W = [0.5, 0.3, 0.2]


@pytest.mark.parametrize("arm", ["doge_tilt4x", "doge_tilt4x_shuffled", "within_meanzip_tilt4x", "within_tfidf_tilt4x",
                                 "within_domain_conditional", "token_proportional", "zipmix_domain_bin"])
def test_normalized(arm):
    p = tr.sampling_probabilities(arm, synth(), cfg(), 26, domain_weights=W)
    assert np.isclose(p.sum(), 1.0) and (p >= 0).all() and np.isfinite(p).all()


def test_doge_tilt_preserves_doge_domain_mass_and_ratio1_equals_doge():
    d = synth()
    p = tr.sampling_probabilities("doge_tilt4x", d, cfg(), 26, domain_weights=W)
    for k, w in enumerate(W):
        assert np.isclose(p[d["domain"] == k].sum(), w)
    masses = tr.doge_cell_masses(d["domain"].astype(np.int64), d["bucket"].astype(np.int64), d["score"].astype(np.float64), W)
    flat = tr._tilted(d["domain"].astype(np.int64), d["bucket"].astype(np.int64), d["score"].astype(np.float64), masses, 1.0)
    doge = tr.grouped_probabilities(d["domain"], W)
    assert np.allclose(flat, doge, atol=1e-15)


def test_shuffled_keeps_cell_masses_and_neff():
    d = synth()
    a = tr.sampling_probabilities("doge_tilt4x", d, cfg(), 26, domain_weights=W)
    b = tr.sampling_probabilities("doge_tilt4x_shuffled", d, cfg(), 26, domain_weights=W)
    ma, mb = cell_mass(a, d), cell_mass(b, d)
    assert all(np.isclose(ma[k], mb[k], atol=1e-15) for k in ma)
    assert np.isclose(1 / np.square(a).sum(), 1 / np.square(b).sum())
    assert not np.allclose(a, b)


def test_alt_scores_keep_population_cell_masses():
    d = synth()
    base = tr.sampling_probabilities("within_domain_conditional", d, cfg(), 26)
    for arm in ("within_meanzip_tilt4x", "within_tfidf_tilt4x"):
        p = tr.sampling_probabilities(arm, d, cfg(), 26)
        mb, mp = cell_mass(base, d), cell_mass(p, d)
        assert all(np.isclose(mb[k], mp[k], atol=1e-15) for k in mb)
    assert not np.allclose(base, tr.sampling_probabilities("within_meanzip_tilt4x", d, cfg(), 26))


def test_tfidf_identical_chunk_scores_one():
    dev = np.array([[1, 2, 3, 3]], dtype=np.int32)
    train = np.array([[1, 2, 3, 3], [5, 6, 7, 8], [1, 1, 1, 1]], dtype=np.int32)
    s = tr.tfidf_scores(train, dev, 11)
    assert np.isclose(s[0], 1.0) and np.isclose(s[1], 0.0) and 0 < s[2] < 1


def test_config_rules():
    raw = json.loads((HERE / "config.json").read_text())
    c = tr.Config(**raw)
    c.validate()
    assert c.seeds == list(range(26, 42)) and len(c.arms) == 9
    with pytest.raises(ValueError, match="fresh seeds"):
        tr.Config(**{**raw, "seeds": [25, 26]}).validate()
    bad = [a for a in raw["arms"] if a != "doge"] + ["doge"]
    with pytest.raises(ValueError, match="doge arm earlier"):
        tr.Config(**{**raw, "arms": bad}).validate()


def test_analysis_on_synthetic_cells(tmp_path):
    arms = json.loads((HERE / "config.json").read_text())["arms"]
    rng = np.random.default_rng(1)
    for seed in range(26, 34):
        for arm in arms:
            d = tmp_path / f"{arm}_seed{seed}"
            d.mkdir()
            shift = {"doge_tilt4x": -0.03}.get(arm, 0.0)
            m = {s: {"nll": 5.0 + shift + 0.001 * rng.standard_normal()} for s in an.SPLITS}
            (d / "metrics.json").write_text(json.dumps({"status": "complete", "arm": arm, "seed": seed, "metrics": m,
                                                         "total_stage_wall_seconds": 1.0, "total_training_flops_proxy": 1.0}))
    out = an.analyze([tmp_path])
    assert out["n_cells"] == 8 * len(arms)
    assert out["gate"]["P1_doge_tilt_beats_doge"] and out["gate"]["P2_ranking_matters"]
    assert out["primary"][0]["neg"] == 8

