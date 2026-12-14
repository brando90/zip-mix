#!/usr/bin/env python3
"""Experiment 11 data: retarget the frozen Experiment 04 v2 setup to a new target, holding everything else fixed.

Same Pile cache (pile_texts.parquet, sha256 9c7f882d...), same identity split, same decontaminated training
pool, same tokenizer and the same 128-token training blocks as expt_v2/data. Only the target changes:
  - score / mean_score: Zip-Mix max and ZIP-FIT mean of 1-NCD (gzip level 6, 1,024-byte prefixes) against the
    first 64 development documents of the NEW target domains (expt_v1/prepare.py alignment(), unchanged);
  - dev.npz: the new target's development documents (first 129 tokens);
  - eval.npz / eval_window2.npz: the same held-out test documents, re-partitioned into target (new target
    domains) and broad (all other domains), tokens [0:129] and [129:258] as in v1/v2.
A built-in check rescoring 300 training documents against the ORIGINAL PubMed target must reproduce the
frozen expt_v2 scores exactly, so the pipeline is the published one.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

V1 = Path(__file__).resolve().parents[1] / "04_validation_guided_zipmix" / "expt_v1" / "prepare.py"
spec = importlib.util.spec_from_file_location("_v1prep", V1)
v1 = importlib.util.module_from_spec(spec)
sys.modules["_v1prep"] = v1  # lets worker processes pickle v1.alignment
spec.loader.exec_module(v1)
PUBMED = ["PubMed Abstracts", "PubMed Central"]


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score_docs(texts, targets, workers):
    with ProcessPoolExecutor(workers, initializer=v1.init_scoring, initargs=(targets,)) as pool:
        return list(pool.map(v1.alignment, (t.encode() for t in texts), chunksize=32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-data", type=Path, required=True)
    ap.add_argument("--source-parquet", type=Path, required=True)
    ap.add_argument("--targets", required=True, help="comma-separated Pile domain names")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if (a.output / "manifest.json").exists():
        raise SystemExit("frozen data exists")
    a.output.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    target = [t.strip() for t in a.targets.split(",")]
    base_manifest = json.loads((a.base_data / "manifest.json").read_text())
    domain_id = base_manifest["domains"]
    assert all(t in domain_id for t in target), target
    frame = pd.read_parquet(a.source_parquet)
    train, dev, test, _ = v1.split_rows(frame)
    by_id = {r["id"]: r["text"] for r in train + dev + test}
    split_manifest = json.loads((a.base_data / "split_manifest.json").read_text())
    assert [x["id"] for x in split_manifest["dev"]] == [r["id"] for r in dev]
    assert [x["id"] for x in split_manifest["test"]] == [r["id"] for r in test]
    base = dict(np.load(a.base_data / "train.npz"))
    doc_ids = base["doc_id"]
    uniq = list(dict.fromkeys(doc_ids.tolist()))

    # Pipeline check: original PubMed target reproduces the frozen scores exactly.
    pm_targets = [r["text"].encode()[:1024] for r in dev if r["domain"] in set(PUBMED)][:64]
    check_ids = uniq[:300]
    pm = dict(zip(check_ids, score_docs([by_id[i] for i in check_ids], pm_targets, a.workers)))
    first = {}
    for k, d in enumerate(doc_ids.tolist()):
        first.setdefault(d, k)
    max_diff = float(max(abs(float(base["score"][first[i]]) - np.float32(pm[i][0])) for i in check_ids))
    max_diff_mean = float(max(abs(float(base["mean_score"][first[i]]) - np.float32(pm[i][1])) for i in check_ids))
    if max_diff > 0 or max_diff_mean > 0:
        raise RuntimeError(f"PubMed rescoring does not reproduce frozen scores: {max_diff} {max_diff_mean}")

    targets = [r["text"].encode()[:1024] for r in dev if r["domain"] in set(target)][:64]
    sc = dict(zip(uniq, score_docs([by_id[i] for i in uniq], targets, a.workers)))
    new = dict(base)
    new["score"] = np.array([sc[d][0] for d in doc_ids.tolist()], dtype=np.float32)
    new["mean_score"] = np.array([sc[d][1] for d in doc_ids.tolist()], dtype=np.float32)
    np.savez_compressed(a.output / "train.npz", **new)

    tok = Tokenizer.from_file(str(a.base_data / "tokenizer.json"))
    shutil.copyfile(a.base_data / "tokenizer.json", a.output / "tokenizer.json")
    shutil.copyfile(a.base_data / "split_manifest.json", a.output / "split_manifest.json")

    def win(rows, lo, hi, need):
        out = []
        for r in rows:
            if r["domain"] not in domain_id:
                continue
            ids = tok.encode(r["text"]).ids
            if len(ids) >= need:
                out.append((ids[lo:hi], domain_id[r["domain"]]))
        return out

    tset = set(target)
    dev_rows = win([r for r in dev if r["domain"] in tset], 0, 129, 130)
    np.savez_compressed(a.output / "dev.npz", tokens=np.array([r[0] for r in dev_rows], dtype=np.int32),
                        domain=np.array([r[1] for r in dev_rows], dtype=np.int32))
    for fname, lo, hi, need in (("eval.npz", 0, 129, 130), ("eval_window2.npz", 129, 258, 258)):
        tr = win([r for r in test if r["domain"] in tset], lo, hi, need)
        br = win([r for r in test if r["domain"] not in tset], lo, hi, need)
        np.savez_compressed(a.output / fname,
                            target_tokens=np.array([r[0] for r in tr], dtype=np.int32),
                            target_domain=np.array([r[1] for r in tr], dtype=np.int32),
                            broad_tokens=np.array([r[0] for r in br], dtype=np.int32),
                            broad_domain=np.array([r[1] for r in br], dtype=np.int32))
    sizes = {f: {k: list(v.shape) for k, v in np.load(a.output / f).items()} for f in ("dev.npz", "eval.npz", "eval_window2.npz")}
    manifest = {"target_domains": target, "domains": domain_id, "base_data_files": base_manifest["files"],
                "source_sha256": sha_file(a.source_parquet), "pubmed_rescore_check": {"docs": len(check_ids), "max_abs_diff_score": max_diff, "max_abs_diff_mean_score": max_diff_mean},
                "train_tokens_identical_to_base": True, "n_target_dev_docs": len(targets), "sizes": sizes,
                "score_definition": "expt_v1 prepare.alignment: max / mean of 1-NCD, gzip level 6, 1,024-byte prefixes, vs the new target's dev docs",
                "seconds": time.time() - t0}
    manifest["files"] = {f.name: sha_file(f) for f in sorted(a.output.iterdir()) if f.is_file() and f.name != "manifest.json"}
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("target_domains", "pubmed_rescore_check", "sizes", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
