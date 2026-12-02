#!/usr/bin/env python3
"""Confirmatory 12-seed replication (expt_v3) importing the frozen expt_v2 trainer by exact path."""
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
import traceback

import numpy as np
import torch

V2_TRAIN_PATH = Path(__file__).resolve().parents[1] / "expt_v2" / "train.py"


def _load_v2_train():
    name = "_exp04_v2_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, V2_TRAIN_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_v2 = _load_v2_train()

ARMS = _v2.ARMS
Block = _v2.Block
CausalLM = _v2.CausalLM
BaseConfig = _v2.Config
atomic_json = _v2.atomic_json
atomic_write = _v2.atomic_write
autocast_context = _v2.autocast_context
causal_token_nll = _v2.causal_token_nll
clipped_excess = _v2.clipped_excess
doge_update = _v2.doge_update
evaluate = _v2.evaluate
exponentiated_update = _v2.exponentiated_update
failure_kind = _v2.failure_kind
grouped_probabilities = _v2.grouped_probabilities
load_pt = _v2.load_pt
load_training_data = _v2.load_training_data
lr_for_step = _v2.lr_for_step
normalize = _v2.normalize
run_cell = _v2.run_cell
sampling_probabilities = _v2.sampling_probabilities
sha256 = _v2.sha256
train_stage = _v2.train_stage
utc_now = _v2.utc_now


class Config(BaseConfig):
    """Confirmatory v3 configuration; rejects prior exploratory seeds 0..5."""

    def validate(self):
        super().validate()
        forbidden = sorted(set(self.seeds) & {0, 1, 2, 3, 4, 5})
        if forbidden:
            raise ValueError(
                f"expt_v3 confirmatory runs must use strictly fresh seeds (>= 6); found prior seeds {forbidden}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--retry-failed", action="store_true", help="Use only the frozen max_recoveries allowance")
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
            "parent_v2_train_sha256": sha256(V2_TRAIN_PATH),
        }
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        frozen_path = args.output_dir / "frozen_config.json"
        if frozen_path.exists():
            if json.loads(frozen_path.read_text())["fingerprint"] != fingerprint:
                raise ValueError("configuration/data/source changed; use a new prospective output directory")
        else:
            atomic_json(
                frozen_path,
                {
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
                },
            )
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
                    for seed in cfg.seeds
                    for arm in cfg.arms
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
                cell.setdefault("recovery_history", []).append(
                    {
                        "prior_status": cell["status"],
                        "prior_error": cell.get("error"),
                        "resumed_at": utc_now(),
                        "recovery": cell["recoveries"] + 1,
                    }
                )
                cell["recoveries"] += 1
            cell.update(status="running", started_at=utc_now())
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(manifest_path, manifest)
            try:
                run_cell(
                    cell["arm"],
                    cell["seed"],
                    cfg,
                    train,
                    dev,
                    args.data_dir / "eval.npz",
                    directory,
                    fingerprint,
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
