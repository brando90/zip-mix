#!/usr/bin/env python3
"""Phase 3: ZIP-FIT mean similarity and Zip-Mix maximum similarity.

Streams a fixed-seed prefix of each corpus, computes LZ4 compression ratio
(CR) and gzip normalized compression distance (NCD) against three alignment
references, and writes one CSV per corpus and seed.

The alignment references are not a model test split. They are the reference
V that the similarity is computed against. No model is trained.

Usage:
  python 02_compute_ncd.py --corpora fineweb_edu,dclm,pile --seeds 42,123,456 --n 5000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import lz4.frame
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prior_core as pc

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(EXP_DIR, "results")
CACHE = os.path.join(EXP_DIR, "data_cache")
MIN_BYTES = 512

# Kept aligned with scripts/01_compute_cr.py. name=None means the dataset has one config.
CORPORA = {
    "fineweb_edu": {"path": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train"},
    "dclm": {"path": "mlfoundations/dclm-baseline-1.0", "name": None, "split": "train"},
    "pile": {"path": "monology/pile-uncopyrighted", "name": None, "split": "train"},
}

_PREPARED = None


def _init_worker(prepared):
    global _PREPARED
    _PREPARED = prepared


def _score_chunk(raws):
    return [pc.score_one(raw, _PREPARED) for raw in raws]


def lz4_cr(raw: bytes) -> float:
    return len(lz4.frame.compress(raw)) / len(raw)


def domain_of(example: dict, corpus: str) -> str:
    if corpus != "pile":
        return corpus
    meta = example.get("meta") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            meta = {}
    if isinstance(meta, dict):
        return str(meta.get("pile_set_name", "unknown"))
    return "unknown"


def text_prefix(text: str, n: int = 160) -> str:
    return " ".join(text.split())[:n]


def mmlu_text(example: dict) -> str:
    letters = "ABCDEFGHIJ"
    lines = [str(example["question"]).strip()]
    for i, choice in enumerate(example["choices"]):
        lines.append(f"{letters[i]}. {choice}")
    return "\n".join(lines)


def gsm8k_text(example: dict) -> str:
    # Question only. The worked solution is not part of the reference.
    return str(example["question"]).strip()


def arc_text(example: dict) -> str:
    letters = example["choices"]["label"]
    texts = example["choices"]["text"]
    lines = [str(example["question"]).strip()]
    for letter, choice in zip(letters, texts):
        lines.append(f"{letter}. {choice}")
    return "\n".join(lines)


def load_references(n_items: int, seed: int) -> dict:
    """Build the three alignment references. Same draw for every corpus seed."""
    from datasets import load_dataset

    mmlu = load_dataset("cais/mmlu", "all", split="validation")
    by_subject = {}
    for i, example in enumerate(mmlu):
        by_subject.setdefault(example["subject"], []).append(i)
    subjects = sorted(by_subject)
    groups = [by_subject[s] for s in subjects]
    mmlu_order = pc.stratified_indices(groups, n_items, seed)
    mmlu_items = []
    for rank, idx in enumerate(mmlu_order.tolist()):
        example = mmlu[int(idx)]
        text = mmlu_text(example)
        mmlu_items.append({
            "suite": "mmlu",
            "order": rank,
            "source_index": int(idx),
            "source_id": f"{example['subject']}::{int(idx)}",
            "subject": example["subject"],
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "answer_excluded": True,
        })

    gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_order = pc.random_order(len(gsm), n_items, seed)
    gsm_items = []
    for rank, idx in enumerate(gsm_order.tolist()):
        example = gsm[int(idx)]
        text = gsm8k_text(example)
        gsm_items.append({
            "suite": "gsm8k",
            "order": rank,
            "source_index": int(idx),
            "source_id": f"train::{int(idx)}",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "answer_excluded": True,
        })

    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_order = pc.random_order(len(arc), n_items, seed)
    arc_items = []
    for rank, idx in enumerate(arc_order.tolist()):
        example = arc[int(idx)]
        text = arc_text(example)
        arc_items.append({
            "suite": "arc",
            "order": rank,
            "source_index": int(idx),
            "source_id": str(example["id"]),
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "answer_excluded": True,
        })
    return {"mmlu": mmlu_items, "gsm8k": gsm_items, "arc": arc_items}


def stream_documents(corpus: str, n: int, seed: int, buffer: int, max_seen: int):
    from datasets import load_dataset

    cfg = CORPORA[corpus]
    if cfg["name"]:
        ds = load_dataset(cfg["path"], cfg["name"], split=cfg["split"], streaming=True)
    else:
        ds = load_dataset(cfg["path"], split=cfg["split"], streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=buffer)
    rows = []
    seen = short = 0
    t_cr = 0.0
    for example in ds:
        seen += 1
        text = example.get("text") or ""
        raw = text.encode("utf-8")
        if len(raw) < MIN_BYTES:
            short += 1
        else:
            t1 = time.perf_counter()
            cr = lz4_cr(raw)
            t_cr += time.perf_counter() - t1
            doc_id = f"{corpus}_seed{seed}_{len(rows):06d}"
            rows.append({
                "doc_id": doc_id,
                "corpus": corpus,
                "seed": seed,
                "domain": domain_of(example, corpus),
                "byte_length": len(raw),
                "cr_lz4": cr,
                "text_prefix": text_prefix(text),
                "raw": raw,
            })
            if len(rows) % 1000 == 0:
                print(f"[{corpus} seed={seed}] kept={len(rows)} seen={seen}", flush=True)
        if len(rows) >= n or seen >= max_seen:
            break
    return rows, {"n_seen": seen, "n_short_dropped": short, "lz4_seconds": t_cr}


def score_rows(rows, prepared, workers: int):
    raws = [row["raw"] for row in rows]
    chunks = [raws[i:i + 250] for i in range(0, len(raws), 250)]
    t0 = time.perf_counter()
    scored = []
    if workers <= 1 or len(chunks) == 1:
        _init_worker(prepared)
        for chunk in chunks:
            scored.extend(_score_chunk(chunk))
    else:
        with Pool(processes=workers, initializer=_init_worker, initargs=(prepared,)) as pool:
            for part in pool.imap(_score_chunk, chunks):
                scored.extend(part)
                print(f"  scored {len(scored)}/{len(raws)}", flush=True)
    elapsed = time.perf_counter() - t0
    if len(scored) != len(rows):
        raise RuntimeError(f"scored {len(scored)} rows, expected {len(rows)}")
    return scored, elapsed


def package_versions() -> dict:
    import importlib.metadata as md
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "scipy", "datasets", "lz4", "pyarrow"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "missing"
    return out


def write_reference_manifest(refs: dict, seed: int, n_items: int):
    os.makedirs(RESULTS, exist_ok=True)
    payload = {
        "reference_seed": seed,
        "n_items_requested": n_items,
        "answer_excluded": True,
        "note": (
            "These strings are the alignment reference V. "
            "They are not a held-out model test and were not used to train a model."
        ),
        "sources": {
            "mmlu": "cais/mmlu all validation; question plus choices; answer index excluded; stratified by subject",
            "gsm8k": "openai/gsm8k main train; question only; worked solution excluded; random order",
            "arc": "allenai/ai2_arc ARC-Challenge validation; question plus choices; answerKey excluded; random order",
        },
        "suites": refs,
    }
    path = os.path.join(RESULTS, f"val_suite_manifest_seed{seed}.json")
    with open(path, "w") as handle:
        json.dump(payload, handle)
    print(f"wrote {path}", flush=True)
    return path


def run_controls(refs: dict) -> dict:
    mmlu = refs["mmlu"]
    gap = pc.control_gap(
        mmlu[0]["text"].encode("utf-8"),
        [mmlu[i]["text"].encode("utf-8") for i in range(1, min(8, len(mmlu)))],
    )
    print("positive control", json.dumps(gap), flush=True)
    if not (gap["max_beats_mean"] and gap["copy_beats_noise"] and gap["pos_max"] > 0.5):
        raise SystemExit("positive control failed; refusing to score the corpus")
    return gap


def one_corpus(corpus, seed, n, buffer, max_seen, workers, prepared, level):
    out_csv = os.path.join(RESULTS, f"ncd_pilot_{corpus}_seed{seed}.csv")
    out_meta = os.path.join(RESULTS, f"ncd_pilot_{corpus}_seed{seed}_meta.json")
    if os.path.exists(out_csv) and os.path.exists(out_meta):
        print(f"skip existing {out_csv}", flush=True)
        return out_csv
    t0 = time.time()
    rows, stream_meta = stream_documents(corpus, n, seed, buffer, max_seen)
    if len(rows) < n:
        raise RuntimeError(f"{corpus} seed {seed} kept {len(rows)} documents, wanted {n}")
    scored, score_seconds = score_rows(rows, prepared, workers)
    records = []
    for row, sc in zip(rows, scored):
        rec = {k: v for k, v in row.items() if k != "raw"}
        rec.update(sc)
        records.append(rec)
    frame = pd.DataFrame(records)
    frame.to_csv(out_csv, index=False)
    failed_marker = os.path.join(RESULTS, f"ncd_pilot_{corpus}_seed{seed}_FAILED.json")
    if os.path.exists(failed_marker):
        os.remove(failed_marker)
    # Local text cache is gitignored. It is not required to regenerate the tables.
    try:
        os.makedirs(CACHE, exist_ok=True)
        pd.DataFrame({
            "doc_id": [r["doc_id"] for r in rows],
            "text": [r["raw"].decode("utf-8", errors="replace") for r in rows],
        }).to_parquet(os.path.join(CACHE, f"{corpus}_seed{seed}_texts.parquet"), index=False)
    except Exception as exc:  # cache is convenience, not the record
        print(f"text cache skipped: {exc}", flush=True)
    meta = {
        "corpus": corpus,
        "hf": CORPORA[corpus],
        "seed": seed,
        "n_kept": len(records),
        "min_bytes": MIN_BYTES,
        "shuffle_buffer": buffer,
        "max_seen": max_seen,
        "gzip_level": level,
        "workers": workers,
        "sampling": "HF streaming IterableDataset.shuffle(seed, buffer_size) then the first N documents with at least 512 bytes",
        "wall_seconds": time.time() - t0,
        "score_seconds": score_seconds,
        "versions": package_versions(),
        "output": os.path.basename(out_csv),
    }
    meta.update(stream_meta)
    with open(out_meta, "w") as handle:
        json.dump(meta, handle, indent=2)
    print(json.dumps(meta, indent=2), flush=True)
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="fineweb_edu,dclm,pile")
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--val-n", type=int, default=200)
    ap.add_argument("--reference-seed", type=int, default=42)
    ap.add_argument("--buffer", type=int, default=10000)
    ap.add_argument("--max-seen", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gzip-level", type=int, default=pc.GZIP_LEVEL)
    args = ap.parse_args()
    if args.gzip_level != pc.GZIP_LEVEL:
        raise SystemExit("gzip level is locked at 9 in PROTOCOL.md")

    os.makedirs(RESULTS, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    t0 = time.time()
    print("loading alignment references", flush=True)
    refs = load_references(args.val_n, args.reference_seed)
    for name, items in refs.items():
        if len(items) != args.val_n:
            raise SystemExit(f"{name} produced {len(items)} items, wanted {args.val_n}")
    manifest = write_reference_manifest(refs, args.reference_seed, args.val_n)
    controls = run_controls(refs)
    prepared = pc.prepare_suites({name: [item["text"] for item in items] for name, items in refs.items()}, args.gzip_level)

    failures = []
    written = []
    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for corpus in corpora:
        if corpus not in CORPORA:
            failures.append({"corpus": corpus, "error": "unknown corpus"})
            continue
        for seed in seeds:
            try:
                written.append(one_corpus(
                    corpus, seed, args.n, args.buffer, args.max_seen, args.workers, prepared, args.gzip_level,
                ))
            except Exception as exc:
                err = {"corpus": corpus, "seed": seed, "error": str(exc), "trace": traceback.format_exc()}
                failures.append(err)
                path = os.path.join(RESULTS, f"ncd_pilot_{corpus}_seed{seed}_FAILED.json")
                with open(path, "w") as handle:
                    json.dump(err, handle, indent=2)
                print(f"FAILED {corpus} seed {seed}: {exc}", flush=True)

    summary = {
        "wall_seconds": time.time() - t0,
        "written": written,
        "failures": [{k: v for k, v in f.items() if k != "trace"} for f in failures],
        "reference_manifest": os.path.basename(manifest),
        "controls": controls,
        "n": args.n,
        "seeds": seeds,
        "corpora": corpora,
        "val_n": args.val_n,
        "reference_seed": args.reference_seed,
        "versions": package_versions(),
        "command": " ".join(sys.argv),
    }
    with open(os.path.join(RESULTS, "ncd_pilot_run_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
