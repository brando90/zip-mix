"""Deterministic CPU checks of mathematical invariants, gates, and CLI execution for Experiment 08."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import importlib.util

def _sibling(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, Path(__file__).parent / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

_tr = _sibling("_exp08_train_mod", "train.py")
_an = _sibling("_exp08_analyze_mod", "analyze.py")
Config = _tr.Config
EXP08_ARMS = _tr.EXP08_ARMS
sampling_probabilities = _tr.sampling_probabilities
analyze = _an.analyze


def synthetic_data():
    rng = np.random.default_rng(23)
    return dict(
        tokens=rng.integers(0, 11, (24, 5), dtype=np.int32),
        domain=np.repeat([0, 1, 2], 8).astype(np.int32),
        bucket=np.tile([0, 0, 0, 0, 4, 4, 4, 4], 3).astype(np.int32),
        score=np.linspace(0.05, 0.99, 24, dtype=np.float32),
        mean_score=np.linspace(0.99, 0.05, 24, dtype=np.float32),
        cr=np.linspace(0.50, 0.95, 24, dtype=np.float32),
    )


def test_exp08_frozen_config_uses_fresh_seeds_18_to_25():
    raw = json.loads((Path(__file__).parent / "config.json").read_text())
    cfg = Config(**raw)
    cfg.validate()
    assert cfg.seeds == list(range(18, 26))
    assert set(cfg.seeds).isdisjoint(set(range(0, 18)))
    assert len(cfg.arms) == 12
    assert len(cfg.arms) * len(cfg.seeds) == 96
    for forbidden_seed in (0, 5, 6, 17):
        with pytest.raises(ValueError, match="fresh seeds"):
            Config(**{**raw, "seeds": [forbidden_seed, 18]}).validate()


@pytest.mark.parametrize("arm", [a for a in EXP08_ARMS if a not in ("doremi", "doge")])
def test_all_exp08_static_arms_normalize(arm):
    p = sampling_probabilities(arm, synthetic_data(), Config(vocab_size=11, seq_len=4), 18)
    assert np.isclose(p.sum(), 1.0, atol=1e-12)
    assert (p >= 0.0).all()
    assert np.isfinite(p).all()


def test_tilt_doses_preserve_exact_joint_cell_masses_and_monotonic_concentration():
    data = synthetic_data()
    cfg = Config(vocab_size=11, seq_len=4)
    neffs = []
    for arm, max_ratio in [
        ("token_proportional", 1.0),
        ("tilt_2x", 2.0),
        ("within_domain_conditional", 4.0),
        ("tilt_8x", 8.0),
        ("tilt_16x", 16.0),
    ]:
        p = sampling_probabilities(arm, data, cfg, 18)
        neffs.append(1.0 / float(p @ p))
        for d in np.unique(data["domain"]):
            for b in np.unique(data["bucket"]):
                m = (data["domain"] == d) & (data["bucket"] == b)
                if m.any():
                    assert np.isclose(p[m].sum(), m.mean(), atol=1e-12)
                    assert p[m].max() / p[m].min() <= max_ratio + 1e-12
    # Strictly decreasing effective sample size as tilt K grows 1 -> 2 -> 4 -> 8 -> 16
    assert all(neffs[i] > neffs[i + 1] for i in range(len(neffs) - 1))

    # Shuffled 4x control matches exact joint cell masses AND exact N_eff of within_domain_conditional
    p_wdc = sampling_probabilities("within_domain_conditional", data, cfg, 18)
    p_shuf18 = sampling_probabilities("tilt_4x_shuffled", data, cfg, 18)
    p_shuf19 = sampling_probabilities("tilt_4x_shuffled", data, cfg, 19)
    assert np.isclose(1.0 / (p_wdc @ p_wdc), 1.0 / (p_shuf18 @ p_shuf18), atol=1e-12)
    assert not np.allclose(p_wdc, p_shuf18)
    assert not np.allclose(p_shuf18, p_shuf19)


def test_frontier_mixing_weights_and_combined_cell_masses():
    data = synthetic_data()
    cfg = Config(vocab_size=11, seq_len=4)
    p0 = sampling_probabilities("token_proportional", data, cfg, 18)
    p25 = sampling_probabilities("mix_db_025", data, cfg, 18)
    p50 = sampling_probabilities("mix_db_050", data, cfg, 18)
    p75 = sampling_probabilities("mix_db_075", data, cfg, 18)
    p100 = sampling_probabilities("zipmix_domain_bin", data, cfg, 18)
    assert np.allclose(p25, 0.75 * p0 + 0.25 * p100, atol=1e-12)
    assert np.allclose(p50, 0.50 * p0 + 0.50 * p100, atol=1e-12)
    assert np.allclose(p75, 0.25 * p0 + 0.75 * p100, atol=1e-12)

    p50_tilt = sampling_probabilities("mix_db_050_tilt4x", data, cfg, 18)
    for d in np.unique(data["domain"]):
        for b in np.unique(data["bucket"]):
            m = (data["domain"] == d) & (data["bucket"] == b)
            if m.any():
                assert np.isclose(p50_tilt[m].sum(), p50[m].sum(), atol=1e-12)
                assert not np.allclose(p50_tilt[m], p50[m])


def test_end_to_end_exp08_cli_and_frontier_plot_grids(tmp_path):
    data_dir, output_dir = tmp_path / "data", tmp_path / "results"
    data_dir.mkdir()
    data = synthetic_data()
    np.savez(data_dir / "train.npz", **data)
    rng = np.random.default_rng(71)
    np.savez(data_dir / "dev.npz", tokens=rng.integers(0, 11, (4, 5), dtype=np.int32), domain=np.zeros(4, dtype=np.int32))
    np.savez(
        data_dir / "eval.npz",
        target_tokens=rng.integers(0, 11, (4, 5), dtype=np.int32),
        target_domain=np.array([0, 0, 2, 2], dtype=np.int32),
        broad_tokens=rng.integers(0, 11, (4, 5), dtype=np.int32),
        broad_domain=np.array([0, 0, 2, 2], dtype=np.int32),
    )
    np.savez(
        data_dir / "eval_window2.npz",
        target_tokens=rng.integers(0, 11, (3, 5), dtype=np.int32),
        target_domain=np.array([0, 2, 2], dtype=np.int32),
        broad_tokens=rng.integers(0, 11, (3, 5), dtype=np.int32),
        broad_domain=np.array([0, 1, 2], dtype=np.int32),
    )
    raw = json.loads((Path(__file__).parent / "config.json").read_text())
    cfg = Config(**{
        **raw,
        "seeds": [18, 19],
        "vocab_size": 11,
        "seq_len": 4,
        "d_model": 8,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 16,
        "batch_size": 2,
        "final_steps": 1,
        "proxy_steps": 1,
        "reference_steps": 1,
        "proxy_per_domain_batch": 1,
        "dev_batch_size": 2,
        "warmup_steps": 0,
        "checkpoint_every": 1,
        "eval_batch_size": 2,
        "device": "cpu",
        "precision": "fp32",
        "num_threads": 1,
        "log_every": 1,
    })
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(asdict(cfg)))
    script_dir = Path(__file__).parent
    res = subprocess.run(
        [sys.executable, str(script_dir / "train.py"), "--data-dir", str(data_dir), "--output-dir", str(output_dir), "--config", str(config_path)],
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    summary = analyze(output_dir)
    assert summary["full_clean_matrix"]
    assert summary["expected_cells"] == 24
    assert summary["primary_contrast_name"] == "within_domain_conditional minus tilt_4x_shuffled"
    assert summary["primary_gate"]["verdict"] in ("SUPPORTED", "NOT_ESTABLISHED", "NOT_SUPPORTED")
    assert "p_value_holm_m6" in summary["variant_minus_doge"]["target"]["mix_db_050_tilt4x"]
    assert "p_value_holm_m6" in summary["variant_minus_doge"]["broad"]["mix_db_050_tilt4x"]
    assert (output_dir / "exp08_dose_and_frontier.png").exists()
    assert summary["plot"]["axes_grid_checked"] == [True, True]
