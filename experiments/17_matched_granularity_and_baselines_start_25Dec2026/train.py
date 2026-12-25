#!/usr/bin/env python3
"""Experiment 17 trainer: matched-granularity, matched-aggregation factorial + modern baselines.

All DoGE-stacked arms reuse the same seed's DoGE domain weights and apply a 4x within-cell
rank tilt using precomputed chunk-level scores (from prepare_scores.py) over the exact same
128-token chunks and 64 development blocks.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time
import traceback

import numpy as np
import torch

E13_DIR = Path(__file__).resolve().parents[1] / "13_pubmed_doge_tfidf_fill_in_start_14Dec2026"


def _load_e13():
    name = "_exp13_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, E13_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e13 = _load_e13()
e8 = e13.e8
v2_train = e13.v2_train
V2_DIR = e13.V2_DIR
E8_DIR = e13.E8_DIR
BaseConfig = v2_train.Config
_domain_bin_cells = v2_train._domain_bin_cells
_tilted = e8._tilted_cell_probabilities
doge_cell_masses = e13.doge_cell_masses
atomic_json = v2_train.atomic_json
evaluate = v2_train.evaluate
failure_kind = v2_train.failure_kind
grouped_probabilities = v2_train.grouped_probabilities
load_training_data = v2_train.load_training_data
normalize = v2_train.normalize
sha256 = v2_train.sha256
train_stage = v2_train.train_stage
utc_now = v2_train.utc_now

SCORE_ARM_MAP = {
    "doge_doc_gzip_max": "doc_gzip_max",
    "doge_chunk_gzip_max": "chunk_gzip_max",
    "doge_chunk_gzip_mean": "chunk_gzip_mean",
    "doge_chunk_zstd_max": "chunk_zstd_max",
    "doge_chunk_mi_gzip_max": "chunk_mi_gzip_max",
    "doge_chunk_tfidf_centroid": "chunk_tfidf_centroid",
    "doge_chunk_tfidf_max": "chunk_tfidf_max",
    "doge_chunk_dsir": "chunk_dsir",
    "doge_chunk_dense_centroid": "chunk_dense_centroid",
}
EXP17_ARMS = ("doge",) + tuple(SCORE_ARM_MAP.keys())
MIN_SEED = 106


class Config(BaseConfig):
    def validate(self):
        orig = v2_train.ARMS
        try:
            v2_train.ARMS = EXP17_ARMS
            super().validate()
        finally:
            v2_train.ARMS = orig
        forbidden = sorted(s for s in self.seeds if s < MIN_SEED)
        if forbidden:
            raise ValueError(f"Exp 17 must use strictly fresh seeds (>= {MIN_SEED}); found {forbidden}")
        arms = list(self.arms)
        for a in SCORE_ARM_MAP:
            if a in arms and ("doge" not in arms or arms.index("doge") > arms.index(a)):
                raise ValueError(f"{a} requires 'doge' earlier in arm order (reuses proxy weights)")


def sampling_probabilities(arm: str, data: dict, scores_dict: dict[str, np.ndarray], domain_weights=None):
    domain = np.asarray(data["domain"], dtype=np.int64)
    bucket = np.asarray(data["bucket"], dtype=np.int64)
    dummy_score = np.zeros(len(domain), dtype=np.float64)
    if arm in SCORE_ARM_MAP:
        if domain_weights is None:
            raise ValueError(f"{arm} needs DoGE domain weights")
        key = SCORE_ARM_MAP[arm]
        if key not in scores_dict:
            raise KeyError(f"Missing score key {key!r} for arm {arm!r}")
        arr = np.asarray(scores_dict[key], dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in score {key!r} for arm {arm!r}")
        masses = doge_cell_masses(domain, bucket, dummy_score, domain_weights)
        return _tilted(domain, bucket, arr, masses, 4.0)
    raise ValueError(f"Unexpected arm {arm!r} for sampling_probabilities")


def run_cell(arm, seed, cfg, train, dev, eval_path, directory, fingerprint, scores_dict, eval_window2_path=None):
    started = time.monotonic()
    stages = {}
    extra = {}
    if arm == "doge":
        proxy, stages["proxy"] = train_stage(cfg, train, dev, directory, "proxy", seed, fingerprint, reference=None, method="doge")
        probabilities = grouped_probabilities(train["domain"], stages["proxy"]["average_domain_weights"])
        del proxy
        if torch.device(cfg.device).type == "cuda":
            torch.cuda.empty_cache()
    elif arm in SCORE_ARM_MAP:
        src = directory.parent / f"doge_seed{seed}" / "metrics.json"
        doge = json.loads(src.read_text())
        if doge.get("status") != "complete" or doge.get("fingerprint") != fingerprint:
            raise ValueError("doge cell for this seed is missing or from another fingerprint")
        weights = doge["stages"]["proxy"]["average_domain_weights"]
        extra = {
            "doge_proxy_source": str(src),
            "doge_proxy_wall_seconds_shared": doge["stages"]["proxy"]["wall_seconds"],
            "doge_proxy_flops_shared": doge["stages"]["proxy"]["flops_proxy"],
            "doge_domain_weights": weights,
            "score_key": SCORE_ARM_MAP[arm],
        }
        probabilities = sampling_probabilities(arm, train, scores_dict, domain_weights=weights)
    else:
        raise ValueError(f"Unsupported arm: {arm}")

    atomic_json(directory / "mixture.json", {
        "arm": arm, "seed": seed,
        "nonzero_chunks": int((probabilities > 0).sum()),
        "effective_chunks": float(1.0 / np.square(probabilities).sum()),
        "domain_mass": {str(k): float(probabilities[train["domain"] == k].sum()) for k in np.unique(train["domain"])},
        "bucket_mass": {str(k): float(probabilities[train["bucket"] == k].sum()) for k in np.unique(train["bucket"])},
        **extra,
    })
    model, stages["final"] = train_stage(cfg, train, dev, directory, "final", seed, fingerprint, probabilities=probabilities)
    metrics = evaluate(model, eval_path, directory, cfg, eval_window2_path=eval_window2_path)
    result = {
        "status": "complete", "arm": arm, "seed": seed, "fingerprint": fingerprint,
        "stages": stages, "metrics": metrics, "completed_at": utc_now(),
        "invocation_wall_seconds": time.monotonic() - started,
        "total_stage_wall_seconds": sum(s["wall_seconds"] for s in stages.values()) + extra.get("doge_proxy_wall_seconds_shared", 0.0),
        "total_training_flops_proxy": sum(s["flops_proxy"] for s in stages.values()) + extra.get("doge_proxy_flops_shared", 0),
        "heldout_nll_sha256": sha256(directory / "heldout_nll.npz"),
    }
    atomic_json(directory / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--scores-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    cfg = Config(**json.loads(args.config.read_text()))
    cfg.validate()
    torch.set_num_threads(cfg.num_threads)
    if torch.device(cfg.device).type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested CUDA is unavailable")
        if cfg.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 unsupported")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    with np.load(args.scores_npz, allow_pickle=False) as sf:
        scores_dict = {k: sf[k] for k in sf.files}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / ".writer.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        required_files = ["train.npz", "dev.npz", "eval.npz"]
        eval_w2 = args.data_dir / "eval_window2.npz"
        if eval_w2.exists():
            required_files.append("eval_window2.npz")
        inputs = {name: sha256(args.data_dir / name) for name in required_files}
        inputs["scores_npz"] = sha256(args.scores_npz)
        identity = {
            "config": asdict(cfg),
            "data_sha256": inputs,
            "train_source_sha256": sha256(Path(__file__)),
            "parent_v2_train_sha256": sha256(V2_DIR / "train.py"),
        }
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        frozen_path = args.output_dir / "frozen_config.json"
        if frozen_path.exists():
            if json.loads(frozen_path.read_text())["fingerprint"] != fingerprint:
                raise RuntimeError("output directory belongs to a different frozen configuration")
        else:
            atomic_json(frozen_path, {
                "fingerprint": fingerprint, "created_at": utc_now(),
                "host": platform.node(), "torch": torch.__version__, **identity,
            })

        train = load_training_data(args.data_dir / "train.npz")
        with np.load(args.data_dir / "dev.npz", allow_pickle=False) as d:
            dev = torch.tensor(d["tokens"], dtype=torch.long)
        eval_path = args.data_dir / "eval.npz"
        eval_w2_arg = eval_w2 if eval_w2.exists() else None

        manifest_path = args.output_dir / "manifest.json"
        cells_list = [{"arm": arm, "seed": seed} for seed in cfg.seeds for arm in cfg.arms]
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
            "fingerprint": fingerprint, "created_at": utc_now(), "cells": {},
        }

        def record(cell_key, entry):
            manifest["cells"][cell_key] = entry
            manifest["updated_at"] = utc_now()
            atomic_json(manifest_path, manifest)

        for item in cells_list:
            arm, seed = item["arm"], item["seed"]
            key = f"{arm}_seed{seed}"
            cell_dir = args.output_dir / key
            cell_dir.mkdir(parents=True, exist_ok=True)
            mpath = cell_dir / "metrics.json"
            if mpath.exists():
                existing = json.loads(mpath.read_text())
                if existing.get("status") == "complete" and existing.get("fingerprint") == fingerprint:
                    record(key, {"status": "complete", "arm": arm, "seed": seed, "metrics_path": str(mpath)})
                    continue
            if manifest["cells"].get(key, {}).get("status") == "failed" and not args.retry_failed:
                continue
            try:
                res = run_cell(arm, seed, cfg, train, dev, eval_path, cell_dir, fingerprint, scores_dict, eval_window2_path=eval_w2_arg)
                record(key, {
                    "status": "complete", "arm": arm, "seed": seed,
                    "target_nll": res["metrics"].get("eval_window2_target_nll", res["metrics"]["target_nll"]),
                    "broad_nll": res["metrics"].get("eval_window2_broad_nll", res["metrics"]["broad_nll"]),
                    "wall_seconds": res["invocation_wall_seconds"],
                })
                print(f"[Exp17] {key}: target={res['metrics'].get('eval_window2_target_nll'):.5f} broad={res['metrics'].get('eval_window2_broad_nll'):.5f} ({res['invocation_wall_seconds']:.1f}s)", flush=True)
            except Exception as exc:
                err = {"status": "failed", "arm": arm, "seed": seed, "error": str(exc), "kind": failure_kind(exc), "traceback": traceback.format_exc()}
                atomic_json(cell_dir / "error.json", err)
                record(key, {"status": "failed", "arm": arm, "seed": seed, "error": str(exc)})
                print(f"[Exp17] FAILED {key}: {exc}", flush=True)


if __name__ == "__main__":
    main()
