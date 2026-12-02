#!/usr/bin/env python3
"""Experiment 08 trainer: extends expt_v2/train.py with rank-tilt doses (2x, 8x, 16x, 4x_shuffled)
and convex frontier mixtures between zipmix_domain_bin and token_proportional.

All architecture, optimizer, checkpointing, evaluation, and DoGE code is imported directly from expt_v2/train.py.
No evaluation array is read until a run's final model is fully trained.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time
import traceback

import numpy as np
from scipy.stats import rankdata
import torch

import importlib.util

V2_DIR = Path(__file__).resolve().parents[1] / "04_validation_guided_zipmix" / "expt_v2"


def _load_v2_train():
    name = "_exp04_v2_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, V2_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v2_train = _load_v2_train()
CausalLM = v2_train.CausalLM
BaseConfig = v2_train.Config
_domain_bin_cells = v2_train._domain_bin_cells
atomic_json = v2_train.atomic_json
evaluate = v2_train.evaluate
failure_kind = v2_train.failure_kind
grouped_probabilities = v2_train.grouped_probabilities
load_training_data = v2_train.load_training_data
normalize = v2_train.normalize
sha256 = v2_train.sha256
train_stage = v2_train.train_stage
utc_now = v2_train.utc_now

EXP08_ARMS = tuple(list(v2_train.ARMS) + [
    "tilt_2x",
    "tilt_8x",
    "tilt_16x",
    "tilt_4x_shuffled",
    "mix_db_025",
    "mix_db_050",
    "mix_db_075",
    "mix_db_050_tilt4x",
])

TILT_RATIOS = {
    "tilt_2x": 2.0,
    "within_domain_conditional": 4.0,
    "tilt_8x": 8.0,
    "tilt_16x": 16.0,
}

MIX_LAMBDAS = {
    "mix_db_025": 0.25,
    "mix_db_050": 0.50,
    "mix_db_075": 0.75,
}


class Config(BaseConfig):
    def validate(self):
        orig_arms = v2_train.ARMS
        try:
            v2_train.ARMS = EXP08_ARMS
            super().validate()
        finally:
            v2_train.ARMS = orig_arms
        forbidden = sorted(s for s in self.seeds if s < 18)
        if forbidden:
            raise ValueError(
                f"Exp 08 must use strictly fresh seeds (>= 18, disjoint from 0..5 and 6..17); found {forbidden}"
            )


def _tilted_cell_probabilities(domain, bucket, score, cell_masses, ratio: float, shuffle_seed: int | None = None):
    _, masks, _, _ = _domain_bin_cells(domain, bucket, score)
    p = np.zeros(len(domain), dtype=np.float64)
    for idx_g, (mask, mass) in enumerate(zip(masks, cell_masses)):
        sc = score[mask].copy()
        if shuffle_seed is not None:
            sc = np.random.default_rng(shuffle_seed + idx_g).permutation(sc)
        if ratio == 1.0 or len(np.unique(sc)) <= 1:
            w_in = np.ones(len(sc), dtype=np.float64)
        else:
            r = rankdata(sc, method="average")
            z_in = (r - 0.5) / len(sc) - 0.5
            w_in = np.exp(np.log(ratio) * z_in)
        p[mask] = mass * w_in / w_in.sum()
    return normalize(p)


def sampling_probabilities(arm: str, data: dict, cfg: Config, seed: int):
    if arm in v2_train.ARMS and arm not in ("doremi", "doge"):
        return v2_train.sampling_probabilities(arm, data, cfg, seed)
    domain = np.asarray(data["domain"], dtype=np.int64)
    bucket = np.asarray(data["bucket"], dtype=np.int64)
    score = np.maximum(np.asarray(data["score"], dtype=np.float64), 0.0)
    _, _, counts, z = _domain_bin_cells(domain, bucket, score)
    pop_masses = normalize(counts)

    if arm in TILT_RATIOS:
        return _tilted_cell_probabilities(domain, bucket, score, pop_masses, TILT_RATIOS[arm])
    if arm == "tilt_4x_shuffled":
        return _tilted_cell_probabilities(
            domain, bucket, score, pop_masses, 4.0,
            shuffle_seed=seed + cfg.sampling_seed_offset + 297,
        )
    if arm in MIX_LAMBDAS:
        lam = MIX_LAMBDAS[arm]
        p_tok = v2_train.sampling_probabilities("token_proportional", data, cfg, seed)
        p_db = v2_train.sampling_probabilities("zipmix_domain_bin", data, cfg, seed)
        return normalize((1.0 - lam) * p_tok + lam * p_db)
    if arm == "mix_db_050_tilt4x":
        db_masses = normalize(counts * np.exp(z))
        mixed_masses = normalize(0.50 * pop_masses + 0.50 * db_masses)
        return _tilted_cell_probabilities(domain, bucket, score, mixed_masses, 4.0)
    raise ValueError(f"{arm} requires a learned mixture or is unknown")


def run_cell(arm, seed, cfg, train, dev, eval_path, directory, fingerprint, eval_window2_path=None):
    started = time.monotonic()
    stages = {}
    if arm in ("doremi", "doge"):
        reference = None
        if arm == "doremi":
            reference, stages["reference"] = train_stage(
                cfg, train, dev, directory, "reference", seed, fingerprint,
                probabilities=sampling_probabilities("token_proportional", train, cfg, seed),
            )
        proxy, stages["proxy"] = train_stage(
            cfg, train, dev, directory, "proxy", seed, fingerprint,
            reference=reference, method=arm,
        )
        probabilities = grouped_probabilities(train["domain"], stages["proxy"]["average_domain_weights"])
        del proxy, reference
        if torch.device(cfg.device).type == "cuda":
            torch.cuda.empty_cache()
    else:
        probabilities = sampling_probabilities(arm, train, cfg, seed)
    atomic_json(directory / "mixture.json", {
        "arm": arm,
        "seed": seed,
        "nonzero_chunks": int((probabilities > 0).sum()),
        "effective_chunks": float(1.0 / np.square(probabilities).sum()),
        "domain_mass": {str(k): float(probabilities[train["domain"] == k].sum()) for k in np.unique(train["domain"])},
        "bucket_mass": {str(k): float(probabilities[train["bucket"] == k].sum()) for k in np.unique(train["bucket"])},
    })
    model, stages["final"] = train_stage(cfg, train, dev, directory, "final", seed, fingerprint, probabilities=probabilities)
    metrics = evaluate(model, eval_path, directory, cfg, eval_window2_path=eval_window2_path)
    result = {
        "status": "complete",
        "arm": arm,
        "seed": seed,
        "fingerprint": fingerprint,
        "stages": stages,
        "metrics": metrics,
        "completed_at": utc_now(),
        "invocation_wall_seconds": time.monotonic() - started,
        "total_stage_wall_seconds": sum(s["wall_seconds"] for s in stages.values()),
        "total_training_flops_proxy": sum(s["flops_proxy"] for s in stages.values()),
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
