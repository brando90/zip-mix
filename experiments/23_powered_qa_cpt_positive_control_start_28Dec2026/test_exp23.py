#!/usr/bin/env python3
"""Unit tests for Experiment 23 (global decontamination, short questions, template-invariance,
exact 50/50 sub-domain quotas, eval_broad path, and zero repetition)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import prepare_qa_pool as prep
from prepare_qa_pool import (
    build_benchmark_decontam_index, build_short_question_index,
    is_chunk_text_contaminated, is_contaminated,
)
from train_exp23 import ARMS, build_arm_schedule, is_complete, verified_indices, verify_inputs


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
    # 5. Broad-pool chunk counterexamples (Round-5 QA P1-2): short question & 9-word question embedded in prose
    sq_idx = build_short_question_index(exact_norm)
    assert is_chunk_text_contaminated(
        "Unrelated general prose paragraph discussing cellular respiration. What is ATP? Further notes follow.",
        exact_norm,
        grams,
        sq_idx,
    )
    benches_9w = {
        "mmlu_biomedical": [
            {
                "prompt": "Question: Which specific cranial nerve innervates the human lateral rectus?\nAnswer:",
                "choices": [" Abducens", " Vagus", " Facial", " Optic"],
                "label": 0,
            }
        ]
    }
    en9, gr9 = build_benchmark_decontam_index(benches_9w)
    assert is_chunk_text_contaminated(
        "Random Wikipedia note: Which specific cranial nerve innervates the human lateral rectus in vertebrates.",
        en9,
        gr9,
        build_short_question_index(en9),
    )
    assert not is_chunk_text_contaminated(
        "Completely unrelated astronomy article about supermassive black holes and galaxy clusters.",
        en9,
        gr9,
        build_short_question_index(en9),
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


def test_packed_pool_excludes_benchmark_holdout_and_training_hits() -> None:
    words = "a b c d e f g h i j k l m"
    texts = [
        "This is clean", "Notes: what IS ATP? Read.",
        "another scene opens as a boy walks slowly towards town",
        words, "prefix " + words, "independent text", "retained evaluation", "dev",
    ]
    benches = {
        "medmcqa": [{"prompt": "Question: What is ATP?\nAnswer:", "choices": ["One"]}],
        "hellaswag": [{"prompt": "a scene opens as a boy walks slowly towards home", "choices": ["Two"]}],
    }
    exact, grams = build_benchmark_decontam_index(benches)
    assert is_contaminated("Which?", texts[1], exact, grams)
    assert is_chunk_text_contaminated(texts[2], exact, grams)
    rows = np.arange(len(texts), dtype=np.int32).reshape(-1, 1)
    args = (
        {"qa": rows[[1, 3, 7]], "broad": rows[[0, 1, 2, 5]]},
        rows[[1, 2, 4, 5, 6, 7]], lambda row: texts[row[0]], exact, grams, rows[[7]],
    )
    serial = prep.audit_packed_pools(*args, workers=1)
    parallel = prep.audit_packed_pools(*args, workers=2)
    for clean, evaluation, audit in (serial, parallel):
        assert clean["qa"].tolist() == [1]
        assert clean["broad"].tolist() == [0, 3]
        assert evaluation.tolist() == [4]
        assert audit["eval_broad_dropped_benchmark_or_holdout"] == 3
        assert audit["eval_broad_dropped_train"] == 2
        assert audit["broad"] == {"scanned": 4, "retained": 2, "dropped": 2}
    assert serial[2] == parallel[2]
    with pytest.raises(ValueError, match="empty"):
        prep.audit_packed_pools({"qa": rows[[1]]}, *args[1:])


def test_disjoint_holdouts_reject_packed_overlap_before_freezing() -> None:
    class Tok:
        eos_token_id = 0

        def encode(self, text, **kwargs):
            return [int(text)]

        def decode(self, ids):
            return " ".join(str(i) for i in ids)

    blocks, next_doc, _ = prep.pack_disjoint_slice(
        ["1", "2", "3", "4"], 0, Tok(), 4, 1, reject_block=lambda text: "1 0 2" in text
    )
    assert blocks.tolist() == [[3, 0, 4, 0]]
    assert next_doc == 4
    with pytest.raises(ValueError, match="clean blocks"):
        prep.pack_disjoint_slice(["1", "2"], 0, Tok(), 4, 1, reject_block=lambda _: True)


def test_audit_requires_all_benchmark_counts_and_order(monkeypatch) -> None:
    with pytest.raises(ValueError, match="all five"):
        prep.benchmark_digest({"medmcqa": []})
    monkeypatch.setattr(prep, "BENCHMARK_COUNTS", {"example": 2})
    assert prep.benchmark_digest({"example": [1, 2]}) != prep.benchmark_digest({"example": [2, 1]})


@pytest.mark.parametrize("indices", [[0, 0], [-1, 1], [0, 4], [1, 0], [], [[0, 1]], [1.0]])
def test_rejects_invalid_clean_indices(tmp_path, indices):
    path = tmp_path / "mask.npy"
    np.save(path, np.asarray(indices))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="indices"):
        verified_indices(path, 4, len(indices), sha)


def test_requires_manifest_and_detects_stale_input_or_result(tmp_path):
    qa, broad = tmp_path / "qa", tmp_path / "broad"
    qa.mkdir()
    broad.mkdir()
    man = qa / "qa_pool_manifest.json"
    with pytest.raises(FileNotFoundError):
        verify_inputs(qa, broad, "model")
    man.write_text(json.dumps({"verified_global_decontam": True}))
    with pytest.raises(ValueError, match="strict packed-pool audit"):
        verify_inputs(qa, broad, "model")
    for directory, names in ((qa, prep.QA_INPUTS), (broad, prep.BROAD_INPUTS)):
        for name in names:
            (directory / name).write_bytes(name.encode())
    manifest = {
        "audit_version": prep.AUDIT_VERSION, "model_id": "model", "seq_len": 512,
        "n_dev_blocks": 64, "n_eval_target_blocks": 1024, "n_eval_benchmark_items_indexed": 5261,
        "broad_pool_audit": {"predicate": "strict_13gram_8gram_and_short_question",
                             "total_broad_chunks": 198721, "total_eval_broad_blocks": 1913},
        "input_sha256": prep.input_digests(qa, broad),
    }
    man.write_text(json.dumps(manifest))
    _, digest = verify_inputs(qa, broad, "model")
    for directory, names in ((qa, prep.QA_INPUTS), (broad, prep.BROAD_INPUTS)):
        for name in names:
            path = directory / name
            path.write_bytes(b"changed")
            with pytest.raises(ValueError, match="SHA-256"):
                verify_inputs(qa, broad, "model")
            path.write_bytes(name.encode())
    (qa / "metrics.json").write_text(json.dumps({"status": "complete"}))
    with pytest.raises(ValueError, match="different pool"):
        is_complete(qa, digest)


def test_mask_digest_and_missing_mask(tmp_path):
    path = tmp_path / "clean_eval_broad_indices.npy"
    with pytest.raises(FileNotFoundError):
        verified_indices(path, 4, 2, "absent")
    np.save(path, np.array([0, 3], dtype=np.int64))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert verified_indices(path, 4, 2, sha).tolist() == [0, 3]
    with pytest.raises(ValueError, match="SHA-256"):
        verified_indices(path, 4, 2, "stale")
