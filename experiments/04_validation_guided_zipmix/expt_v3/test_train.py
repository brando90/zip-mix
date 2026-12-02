"""Deterministic CPU checks for Experiment 04 expt_v3 confirmatory replication and gate logic."""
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

_tr = _sibling("_v3_train_mod", "train.py")
_an = _sibling("_v3_analyze_mod", "analyze.py")
Config = _tr.Config
sampling_probabilities = _tr.sampling_probabilities
BOOTSTRAP_DRAWS = _an.BOOTSTRAP_DRAWS
analyze = _an.analyze
evaluate_confirmatory_gate = _an.evaluate_confirmatory_gate
paired_summary = _an.paired_summary
seed_bootstrap_ci = _an.seed_bootstrap_ci
sign_flip_pvalue = _an.sign_flip_pvalue


def synthetic_data():
    rng = np.random.default_rng(17)
    return dict(
        tokens=rng.integers(0, 11, (16, 5), dtype=np.int32),
        domain=np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int32),
        bucket=np.array([0, 0, 0, 4, 4, 4, 1, 1, 1, 1, 4, 4, 4, 2, 2, 2], dtype=np.int32),
        score=np.linspace(0.05, 0.95, 16, dtype=np.float32),
        mean_score=np.linspace(0.95, 0.05, 16, dtype=np.float32),
        cr=np.linspace(0.50, 0.95, 16, dtype=np.float32),
    )


def test_frozen_config_uses_only_fresh_seeds_6_to_17():
    cfg_path = Path(__file__).parent / "config.json"
    raw = json.loads(cfg_path.read_text())
    cfg = Config(**raw)
    cfg.validate()
    assert cfg.seeds == list(range(6, 18))
    assert set(cfg.seeds).isdisjoint({0, 1, 2, 3, 4, 5})
    assert cfg.arms == [
        "token_proportional",
        "within_domain_conditional",
        "domain_matched_zipmix",
        "zipmix_domain_bin",
    ]
    assert cfg.device == "cuda"
    assert cfg.precision == "bf16"
    assert cfg.final_steps * cfg.batch_size * cfg.seq_len == 8388608
    for forbidden_seed in range(0, 6):
        with pytest.raises(ValueError, match="fresh seeds"):
            Config(**{**raw, "seeds": [forbidden_seed, 6]}).validate()


def test_20k_seed_bootstrap_and_signflip_determinism():
    assert BOOTSTRAP_DRAWS == 20000
    cand = {s: 5.150 + 0.001 * (s - 6) for s in range(6, 18)}
    base = {s: 5.182 + 0.001 * (s - 6) for s in range(6, 18)}
    r1 = paired_summary(cand, base, list(range(6, 18)))
    r2 = paired_summary(cand, base, list(range(6, 18)))
    assert r1 == r2
    assert r1["n"] == 12
    assert r1["bootstrap_draws"] == 20000
    assert r1["resampling_unit"] == "training_seed"
    assert r1["p_value_sign_test"] == pytest.approx(2 * (0.5 ** 12))
    assert r1["p_value_signflip_exact"] == pytest.approx(2 / 4096)
    assert r1["ci95_boot20k"][1] < 0.0


def test_three_way_confirmatory_gate_and_denominator_enforcement():
    seeds = list(range(6, 18))
    # 1. Incomplete denominator -> NOT_ESTABLISHED even if all 11/12 strongly negative
    cand_inc = {s: 5.10 for s in range(6, 17)}
    base_inc = {s: 5.20 for s in range(6, 18)}
    broad_c = {s: 4.92 for s in range(6, 18)}
    broad_b = {s: 4.92 for s in range(6, 18)}
    g_inc = evaluate_confirmatory_gate(
        paired_summary(cand_inc, base_inc, seeds),
        paired_summary(broad_c, broad_b, seeds),
        12,
    )
    assert g_inc["verdict"] == "NOT_ESTABLISHED"
    assert not g_inc["complete_denominator"]

    # 2. Clean 12/12 strong win without broad regression -> SUPPORTED
    cand_win = {s: 5.170 for s in seeds}
    base_win = {s: 5.202 + (0.001 if s % 2 else 0.0) for s in seeds}
    g_win = evaluate_confirmatory_gate(
        paired_summary(cand_win, base_win, seeds),
        paired_summary(broad_c, broad_b, seeds),
        12,
        full_matrix_complete=True,
    )
    assert g_win["verdict"] == "SUPPORTED"

    # 2b. Clean 12/12 primary win, but reference arm incomplete -> NOT_ESTABLISHED (blocks SUPPORTED)
    g_partial = evaluate_confirmatory_gate(
        paired_summary(cand_win, base_win, seeds),
        paired_summary(broad_c, broad_b, seeds),
        12,
        full_matrix_complete=False,
    )
    assert g_partial["verdict"] == "NOT_ESTABLISHED"

    # 3. Positive (wrong-sign) target diff -> NOT_SUPPORTED
    g_rev = evaluate_confirmatory_gate(
        paired_summary(base_win, cand_win, seeds),
        paired_summary(broad_c, broad_b, seeds),
        12,
    )
    assert g_rev["verdict"] == "NOT_SUPPORTED"

    # 4. Borderline small negative (-0.012 with noisy seeds overlapping -0.015) -> NOT_ESTABLISHED
    rng = np.random.default_rng(99)
    noise = rng.normal(-0.012, 0.018, size=12)
    cand_mid = {s: 5.20 + float(noise[i]) for i, s in enumerate(seeds)}
    base_mid = {s: 5.20 for s in seeds}
    g_mid = evaluate_confirmatory_gate(
        paired_summary(cand_mid, base_mid, seeds),
        paired_summary(broad_c, broad_b, seeds),
        12,
    )
    assert g_mid["verdict"] in ("NOT_ESTABLISHED", "NOT_SUPPORTED")
    assert g_mid["verdict"] != "SUPPORTED"


def test_end_to_end_cli_and_plot_grid(tmp_path):
    data_dir, output_dir = tmp_path / "data", tmp_path / "results"
    data_dir.mkdir()
    data = synthetic_data()
    np.savez(data_dir / "train.npz", **data)
    rng = np.random.default_rng(37)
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
    cfg = Config(
        arms=["token_proportional", "within_domain_conditional", "domain_matched_zipmix", "zipmix_domain_bin"],
        seeds=[6, 7, 8],
        vocab_size=11,
        seq_len=4,
        d_model=8,
        n_layers=1,
        n_heads=2,
        d_ff=16,
        batch_size=2,
        final_steps=1,
        proxy_steps=1,
        reference_steps=1,
        proxy_per_domain_batch=1,
        dev_batch_size=2,
        warmup_steps=0,
        checkpoint_every=1,
        eval_batch_size=2,
        device="cpu",
        precision="fp32",
        num_threads=1,
        log_every=1,
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(asdict(cfg)))
    script_dir = Path(__file__).parent
    cmd = [
        sys.executable,
        str(script_dir / "train.py"),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--config",
        str(config_path),
    ]
    res = subprocess.run(cmd, text=True, capture_output=True)
    assert res.returncode == 0, res.stdout + res.stderr
    summary = analyze(output_dir)
    assert summary["full_clean_matrix"]
    assert summary["expected_cells"] == 12
    frozen = json.loads((output_dir / "frozen_config.json").read_text())
    assert "train_source_sha256" in frozen and "parent_v2_train_sha256" in frozen
    assert frozen["train_source_sha256"] != frozen["parent_v2_train_sha256"]
    assert (output_dir / "paired_replication.png").exists()
    assert summary["plot"]["axes_grid_checked"] == [True, True]
