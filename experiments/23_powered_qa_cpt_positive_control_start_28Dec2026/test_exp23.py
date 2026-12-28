#!/usr/bin/env python3
"""Unit tests for Experiment 23 (global decontamination, short questions, template-invariance,
exact 50/50 sub-domain quotas, eval_broad path, and zero repetition)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from prepare_qa_pool import build_benchmark_decontam_index, is_contaminated
from train_exp23 import ARMS, build_arm_schedule


def test_benchmark_decontam_blocks_exact_short_and_template_variant() -> None:
    benches = {
        "medmcqa": [
            {
                "prompt": "Question: Which enzyme catalyzes the rate limiting step of glycolysis in mammalian liver cells?\nAnswer:",
                "choices": [" Hexokinase", " Phosphofructokinase-1", " Pyruvate kinase", " Aldolase"],
                "label": 1,
            },
            {
                "prompt": "Question: What is ATP?\nAnswer:",
                "choices": [" Adenosine triphosphate", " Amino acid", " Lipid", " Sugar"],
                "label": 0,
            },
            {
                "prompt": "Question: Which nerve innervates the diaphragm?\nAnswer:",
                "choices": [" Phrenic nerve", " Vagus nerve", " Radial nerve", " Ulnar nerve"],
                "label": 0,
            },
        ]
    }
    exact_norm, grams = build_benchmark_decontam_index(benches)
    # 1. Long exact question
    assert is_contaminated(
        "Which enzyme catalyzes the rate limiting step of glycolysis in mammalian liver cells?",
        "Question: Which enzyme catalyzes the rate limiting step of glycolysis in mammalian liver cells?",
        exact_norm,
        grams,
    )
    # 2. Short exact question ("What is ATP?" < 15 chars!)
    assert is_contaminated(
        "What is ATP?",
        "Question: What is ATP?\nOptions: (A) Adenosine triphosphate (B) Amino acid (C) Lipid (D) Sugar\nAnswer: Adenosine triphosphate",
        exact_norm,
        grams,
    )
    # 3. Template-variant near-duplicate with "Options: (A)..." breaking contiguity
    assert is_contaminated(
        "Which nerve innervates the human diaphragm?",
        "Question: Which nerve innervates the human diaphragm?\nOptions: (A) Phrenic nerve (B) Vagus nerve (C) Radial nerve (D) Ulnar nerve",
        exact_norm,
        grams,
        choices_text="Phrenic nerve Vagus nerve Radial nerve Ulnar nerve",
    )
    # 4. Clean unrelated question
    assert not is_contaminated(
        "What is the atomic mass of carbon-12?",
        "Question: What is the atomic mass of carbon-12?\nAnswer: 12 Da",
        exact_norm,
        grams,
    )


def test_schedule_exact_parity_quota_check_and_zero_repetition() -> None:
    rng = np.random.default_rng(7)
    subdom = np.concatenate([np.zeros(400, dtype=np.int16), np.ones(400, dtype=np.int16)])
    scores = {
        "chunk_gzip_max": rng.normal(size=800).astype(np.float32),
        "chunk_tfidf_centroid": rng.normal(size=800).astype(np.float32),
        "chunk_dsir": rng.normal(size=800).astype(np.float32),
    }
    diags = {}
    for arm in ARMS:
        src, idx, d = build_arm_schedule(arm, subdom, n_broad_pool=1000, scores_dict=scores, n_train_chunks=200, seed=320)
        assert len(src) == 200 and len(idx) == 200
        assert len(np.unique(idx[src == 1])) == int((src == 1).sum())
        assert len(np.unique(idx[src == 0])) == int((src == 0).sum())
        diags[arm] = d

    assert diags["tokprop_5pct"]["bioqa_chunks"] == 10
    for arm in ARMS[1:]:
        assert diags[arm]["bioqa_chunks"] == 100
        assert diags[arm]["subdom_counts_trained"] == {"0": 50, "1": 50}

    # Undersized sub-domain must raise ValueError instead of silently rebalancing
    tiny_subdom = np.concatenate([np.zeros(20, dtype=np.int16), np.ones(400, dtype=np.int16)])
    tiny_scores = {k: v[:420] for k, v in scores.items()}
    with pytest.raises(ValueError, match="exact 50/50 quota"):
        build_arm_schedule("bioqa_50_flat", tiny_subdom, n_broad_pool=1000, scores_dict=tiny_scores, n_train_chunks=200, seed=320)


def test_train_exp23_loads_eval_broad_from_broad_pool_dir() -> None:
    src = (Path(__file__).resolve().parent / "train_exp23.py").read_text()
    assert 'args.broad_pool_dir / "eval_broad.npy"' in src
    assert 'args.qa_pool_dir / "eval_broad.npy"' not in src
    assert "model.train()" in src
