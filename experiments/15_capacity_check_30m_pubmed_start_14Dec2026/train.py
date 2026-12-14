#!/usr/bin/env python3
"""Experiment 13 trainer (Experiment 11 trainer + doge_tilt2x, fresh seeds >= 54, PubMed expt_v2 data). Experiment 11 description:
Experiment 11 trainer (Experiment 09 trainer + doge_tfidf_tilt4x, fresh seeds >= 42, run on retargeted data):
Experiment 09 description follows.
 does validation-guided compression alignment add anything on top of the
strongest compact learned mixture (DoGE), and is compression special versus a cheap TF-IDF alignment?

New arms (everything else, including model, optimizer, evaluation and DoGE, is imported unchanged from
expt_v2/train.py through the Experiment 08 trainer):

- doge_tilt4x:            DoGE domain weights, spread over (domain, compression-bin) cells by chunk count,
                          then the same 4x within-cell rank tilt on the Zip-Mix (max 1-NCD) score.
- doge_tilt4x_shuffled:   same cell masses, scores permuted inside each cell (alignment-free control).
- within_meanzip_tilt4x:  population cell masses + 4x tilt on the ZIP-FIT (mean 1-NCD) score.
- within_tfidf_tilt4x:    population cell masses + 4x tilt on TF-IDF cosine to the development centroid
                          (a non-compression alignment baseline computed from the same 64 dev blocks).

doge_tilt arms reuse the DoGE proxy weights of the same seed's doge cell (same output dir), so the
comparison doge_tilt4x vs doge isolates the within-domain tilt; the proxy cost is charged to both.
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

E8_DIR = Path(__file__).resolve().parents[1] / "08_tilt_dose_and_frontier_zipmix_start_01Dec2026"


def _load_e8():
    name = "_exp08_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, E8_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e8 = _load_e8()
v2_train = e8.v2_train
V2_DIR = e8.V2_DIR
BaseConfig = v2_train.Config
_domain_bin_cells = v2_train._domain_bin_cells
_tilted = e8._tilted_cell_probabilities
atomic_json = v2_train.atomic_json
evaluate = v2_train.evaluate
failure_kind = v2_train.failure_kind
grouped_probabilities = v2_train.grouped_probabilities
load_training_data = v2_train.load_training_data
normalize = v2_train.normalize
sha256 = v2_train.sha256
train_stage = v2_train.train_stage
utc_now = v2_train.utc_now

NEW_ARMS = ("doge_tilt4x", "doge_tilt4x_shuffled", "within_meanzip_tilt4x", "within_tfidf_tilt4x", "doge_tfidf_tilt4x", "doge_tilt2x")
DOGE_STACKED = ("doge_tilt4x", "doge_tilt4x_shuffled", "doge_tfidf_tilt4x", "doge_tilt2x")
EXP11_ARMS = tuple(list(e8.EXP08_ARMS) + list(NEW_ARMS))
MIN_SEED = 54


class Config(BaseConfig):
    def validate(self):
        orig = v2_train.ARMS
        try:
            v2_train.ARMS = EXP11_ARMS
            super().validate()
        finally:
            v2_train.ARMS = orig
        forbidden = sorted(s for s in self.seeds if s < MIN_SEED)
        if forbidden:
            raise ValueError(f"Exp 13 must use strictly fresh seeds (>= {MIN_SEED}); found {forbidden}")
        arms = list(self.arms)
        for a in DOGE_STACKED:
            if a in arms and ("doge" not in arms or arms.index("doge") > arms.index(a)):
                raise ValueError(f"{a} needs the doge arm earlier in the arm order (it reuses its proxy weights)")


def tfidf_scores(train_tokens: np.ndarray, dev_tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    """Cosine between each chunk's TF-IDF vector and the TF-IDF centroid of the development blocks.
    IDF is computed on the training pool (document = chunk). Deterministic, model-free, no compression."""
    n = len(train_tokens)
    df = np.zeros(vocab_size, dtype=np.float64)
    for row in train_tokens:
        df[np.unique(row)] += 1.0
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    dev_tf = np.bincount(dev_tokens.reshape(-1), minlength=vocab_size).astype(np.float64)
    q = dev_tf * idf
    q /= np.linalg.norm(q)
    out = np.empty(n, dtype=np.float64)
    for i, row in enumerate(train_tokens):
        ids, cnt = np.unique(row, return_counts=True)
        w = cnt * idf[ids]
        out[i] = float((w * q[ids]).sum() / np.linalg.norm(w))
    return out


_TFIDF_CACHE: dict = {}
DEV_TOKENS = None


def _tfidf_for(data: dict, cfg) -> np.ndarray:
    key = (id(data["tokens"]), len(data["tokens"]))
    if key not in _TFIDF_CACHE:
        dev_tokens = data.get("dev_tokens", DEV_TOKENS)
        if dev_tokens is None:
            raise ValueError("within_tfidf_tilt4x needs the development blocks (DEV_TOKENS or data['dev_tokens'])")
        _TFIDF_CACHE[key] = tfidf_scores(np.asarray(data["tokens"]), np.asarray(dev_tokens), cfg.vocab_size)
    return _TFIDF_CACHE[key]


def doge_cell_masses(domain, bucket, score, domain_weights):
    """Cell mass = DoGE weight of the domain x the cell's chunk share inside that domain."""
    cells, masks, counts, _ = _domain_bin_cells(domain, bucket, score)
    ids = np.unique(domain)
    w = normalize(np.asarray(domain_weights, dtype=np.float64))
    if len(w) != len(ids):
        raise ValueError("domain weights must match the sorted observed domains")
    dom_total = {int(d): float((domain == d).sum()) for d in ids}
    wmap = {int(d): float(x) for d, x in zip(ids, w)}
    masses = np.array([wmap[c[0]] * counts[i] / dom_total[c[0]] for i, c in enumerate(cells)], dtype=np.float64)
    return normalize(masses)


def sampling_probabilities(arm: str, data: dict, cfg, seed: int, domain_weights=None):
    domain = np.asarray(data["domain"], dtype=np.int64)
    bucket = np.asarray(data["bucket"], dtype=np.int64)
    score = np.maximum(np.asarray(data["score"], dtype=np.float64), 0.0)
    if arm in DOGE_STACKED:
        if domain_weights is None:
            raise ValueError(f"{arm} needs DoGE domain weights")
        masses = doge_cell_masses(domain, bucket, score, domain_weights)
        if arm == "doge_tfidf_tilt4x":
            return _tilted(domain, bucket, _tfidf_for(data, cfg), masses, 4.0)
        if arm == "doge_tilt2x":
            return _tilted(domain, bucket, score, masses, 2.0)
        shuffle = seed + cfg.sampling_seed_offset + 397 if arm.endswith("shuffled") else None
        return _tilted(domain, bucket, score, masses, 4.0, shuffle_seed=shuffle)
    if arm in ("within_meanzip_tilt4x", "within_tfidf_tilt4x"):
        _, _, counts, _ = _domain_bin_cells(domain, bucket, score)
        pop = normalize(counts)
        if arm == "within_meanzip_tilt4x":
            alt = np.maximum(np.asarray(data["mean_score"], dtype=np.float64), 0.0)
        else:
            alt = _tfidf_for(data, cfg)
        # cells are defined by (domain, bucket) only, so passing the alternative score keeps the same masses
        return _tilted(domain, bucket, alt, pop, 4.0)
    return e8.sampling_probabilities(arm, data, cfg, seed)


def run_cell(arm, seed, cfg, train, dev, eval_path, directory, fingerprint, eval_window2_path=None):
    started = time.monotonic()
    stages = {}
    extra = {}
    if arm in ("doremi", "doge"):
        reference = None
        if arm == "doremi":
            reference, stages["reference"] = train_stage(
                cfg, train, dev, directory, "reference", seed, fingerprint,
                probabilities=e8.sampling_probabilities("token_proportional", train, cfg, seed),
            )
        proxy, stages["proxy"] = train_stage(cfg, train, dev, directory, "proxy", seed, fingerprint,
                                             reference=reference, method=arm)
        probabilities = grouped_probabilities(train["domain"], stages["proxy"]["average_domain_weights"])
        del proxy, reference
        if torch.device(cfg.device).type == "cuda":
            torch.cuda.empty_cache()
    elif arm in DOGE_STACKED:
        src = directory.parent / f"doge_seed{seed}" / "metrics.json"
        doge = json.loads(src.read_text())
        if doge.get("status") != "complete" or doge.get("fingerprint") != fingerprint:
            raise ValueError("doge cell for this seed is missing or from another fingerprint")
        weights = doge["stages"]["proxy"]["average_domain_weights"]
        extra = {"doge_proxy_source": str(src), "doge_proxy_wall_seconds_shared": doge["stages"]["proxy"]["wall_seconds"],
                 "doge_proxy_flops_shared": doge["stages"]["proxy"]["flops_proxy"], "doge_domain_weights": weights}
        probabilities = sampling_probabilities(arm, train, cfg, seed, domain_weights=weights)
    else:
        probabilities = sampling_probabilities(arm, train, cfg, seed)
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    cfg = Config(**json.loads(args.config.read_text()))
    cfg.validate()
    torch.set_num_threads(cfg.num_threads)
    if torch.device(cfg.device).type == "cuda":
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the explicitly allocated GPU")
        if not torch.cuda.is_available():
            raise RuntimeError("requested CUDA is unavailable")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("this harness requires exactly one visible allocated GPU")
        if cfg.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 unsupported; freeze a separate fp32 configuration")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / ".writer.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        required_files = ["train.npz", "dev.npz", "eval.npz"]
        eval_w2 = args.data_dir / "eval_window2.npz"
        if eval_w2.exists():
            required_files.append("eval_window2.npz")
        inputs = {name: sha256(args.data_dir / name) for name in required_files}
        data_manifest = args.data_dir / "manifest.json"
        if data_manifest.exists():
            frozen_files = json.loads(data_manifest.read_text()).get("files", {})
            if any(frozen_files.get(name, digest) != digest for name, digest in inputs.items()):
                raise ValueError("data files differ from the frozen preparation manifest")
        identity = {
            "config": asdict(cfg),
            "data_sha256": inputs,
            "train_source_sha256": sha256(Path(__file__)),
            "parent_v2_train_sha256": sha256(V2_DIR / "train.py"),
            "parent_exp08_train_sha256": sha256(E8_DIR / "train.py"),
            "data_manifest_sha256": sha256(args.data_dir / "manifest.json"),
        }
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        frozen_path = args.output_dir / "frozen_config.json"
        if frozen_path.exists():
            if json.loads(frozen_path.read_text())["fingerprint"] != fingerprint:
                raise ValueError("configuration/data/source changed; use a new prospective output directory")
        else:
            atomic_json(frozen_path, {
                **identity,
                "fingerprint": fingerprint,
                "frozen_at": utc_now(),
                "runtime": {
                    "torch": torch.__version__,
                    "numpy": np.__version__,
                    "python": platform.python_version(),
                    "cuda": torch.version.cuda,
                    "device": (
                        torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() and torch.device(cfg.device).type == "cuda"
                        else ("mps" if torch.device(cfg.device).type == "mps" else "cpu")
                    ),
                },
            })
        train, dev = load_training_data(args.data_dir, cfg)
        global DEV_TOKENS
        DEV_TOKENS = dev["tokens"]
        manifest_path = args.output_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
        else:
            manifest = {
                "fingerprint": fingerprint,
                "expected_cells": len(cfg.arms) * len(cfg.seeds),
                "cells": [
                    {"arm": arm, "seed": seed, "status": "pending", "recoveries": 0}
                    for seed in cfg.seeds for arm in cfg.arms
                ],
            }
            if os.environ.get("ZIPMIX_RUN_ID"):
                manifest["run_id"] = os.environ["ZIPMIX_RUN_ID"]
        if manifest["fingerprint"] != fingerprint:
            raise ValueError("manifest identity mismatch")
        atomic_json(manifest_path, manifest)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
        for cell in manifest["cells"]:
            directory = args.output_dir / f"{cell['arm']}_seed{cell['seed']}"
            if cell["status"] == "complete":
                result = json.loads((directory / "metrics.json").read_text())
                if result["fingerprint"] != fingerprint or result["heldout_nll_sha256"] != sha256(directory / "heldout_nll.npz"):
                    raise ValueError("complete cell artifact identity failed")
                continue
            if cell["status"] in ("failed", "interrupted", "running"):
                if (
                    not args.retry_failed
                    or cell["recoveries"] >= cfg.max_recoveries
                    or cell.get("failure_kind") == "numerical"
                ):
                    continue
                cell.setdefault("recovery_history", []).append({
                    "prior_status": cell["status"],
                    "prior_error": cell.get("error"),
                    "resumed_at": utc_now(),
                    "recovery": cell["recoveries"] + 1,
                })
                cell["recoveries"] += 1
            cell.update(status="running", started_at=utc_now())
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(manifest_path, manifest)
            try:
                run_cell(
                    cell["arm"], cell["seed"], cfg, train, dev,
                    args.data_dir / "eval.npz", directory, fingerprint,
                    eval_window2_path=eval_w2 if eval_w2.exists() else None,
                )
                cell.update(status="complete", completed_at=utc_now(), metrics_file=str(directory / "metrics.json"))
            except (Exception, KeyboardInterrupt) as error:
                kind = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                failure = {
                    "status": kind,
                    "failure_kind": failure_kind(error),
                    "at": utc_now(),
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
                cell.update(status=kind, failure_kind=failure["failure_kind"], error=str(error), failed_at=utc_now())
                atomic_json(directory / f"failure_{cell['recoveries']}.json", failure)
                print(json.dumps({"cell": directory.name, **failure}), flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if isinstance(error, KeyboardInterrupt):
                    atomic_json(manifest_path, manifest)
                    raise
            finally:
                manifest["updated_at"] = utc_now()
                atomic_json(manifest_path, manifest)
        counts = {
            status: sum(c["status"] == status for c in manifest["cells"])
            for status in ("pending", "running", "complete", "failed", "interrupted")
        }
        manifest["counts"] = counts
        manifest["cells_with_recovery"] = sum(c["recoveries"] > 0 for c in manifest["cells"])
        manifest["full_matrix_complete"] = counts["complete"] == manifest["expected_cells"]
        manifest["full_clean_matrix"] = manifest["full_matrix_complete"] and manifest["cells_with_recovery"] == 0
        atomic_json(manifest_path, manifest)
        print(json.dumps({"expected": manifest["expected_cells"], **counts}), flush=True)
        return 0 if manifest["full_matrix_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
