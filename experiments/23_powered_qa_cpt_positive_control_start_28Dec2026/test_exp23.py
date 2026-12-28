#!/usr/bin/env python3
"""Unit tests for Experiment 23 (decontamination, 50/50 subdom parity, zero repetition)."""
from __future__ import annotations

import numpy as np
from prepare_qa_pool import build_benchmark_decontam_index, is_contaminated
from train_exp23 import ARMS, build_arm_schedule


def test_benchmark_decontam_blocks_exact_and_13gram() -> None:
    benches = {
        "medmcqa": [
            {
                "prompt": "Question: Which enzyme catalyzes the rate limiting step of glycolysis in mammalian liver cells?\nAnswer:",
                "choices": [" Hexokinase", " Phosphofructokinase-1", " Pyruvate kinase", " Aldolase"],
                "label": 1,
            }
        ]
    }
    exact_norm, grams = build_benchmark_decontam_index(benches)
    assert is_contaminated(
        "Which enzyme catalyzes the rate limiting step of glycolysis in mammalian liver cells?",
        "Question: Which enzyme catalyzes the rate limiting step of glycolysis in mammalian liver cells?",
        exact_norm,
        grams,
    )
    assert is_contaminated(
        "Different question header",
        "Some prefix Which enzyme catalyzes the rate limiting step of glycolysis in mammalian liver cells Answer Phosphofructokinase-1",
        exact_norm,
        grams,
    )
    assert not is_contaminated(
        "What is the atomic mass of carbon-12?",
        "Question: What is the atomic mass of carbon-12?\nAnswer: 12 Da",
        exact_norm,
        grams,
    )


def test_schedule_exact_parity_and_zero_repetition() -> None:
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
        assert diags[arm]["subdom_counts_trained"] == diags["bioqa_50_flat"]["subdom_counts_trained"]
