#!/usr/bin/env python3
"""Controlled single-threaded OS CPU timing microbenchmark (closes Round-3 QA P0-3).

Measures true single-process OS CPU seconds (resource.getrusage RUSAGE_SELF utime+stime)
AND wall-clock seconds with OMP/OPENBLAS/MKL/NUMEXPR pinned to 1 thread, separating:
  1. Token-ID -> UTF-8 byte decoding overhead (reported separately, excluded from pure scoring)
  2. Collision-free DSIR (exact unigrams + 131,072 separate bigrams)
  3. Sparse BPE TF-IDF (max + centroid cosine)
  4. Naive per-pair gzip NCD (compress(xb + yb) from scratch across 64 dev blocks)
  5. State-cached gzip NCD via zlib.compressobj.copy() (compress xb once, copy state x64 for yb;
     asserts max_abs_diff == 0.0 against naive gzip NCD!)

Supports both Exp 17/18 128-token chunks (default local data) and Exp 21 512-token GPT-2 chunks
(--exp21-pool-dir on Sherlock).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import resource
import sys
import time
import zlib

import numpy as np

REPO = Path(__file__).resolve().parents[2]
E21_DIR = REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026"


def _load_score_target():
    name = "_exp21_score_target_bench"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, E21_DIR / "score_target.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def cpu_sec() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return float(r.ru_utime + r.ru_stime)


def _deflate_len(data: bytes) -> int:
    c = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=15, strategy=zlib.Z_DEFAULT_STRATEGY)
    return len(c.compress(data) + c.flush())


def score_gzip_naive(chunk_bytes: list[bytes], dev_bytes: list[bytes]) -> np.ndarray:
    dev_clen = [_deflate_len(y) for y in dev_bytes]
    out = np.empty(len(chunk_bytes), dtype=np.float32)
    for i, xb in enumerate(chunk_bytes):
        cx = _deflate_len(xb)
        best = -1e9
        for yb, cy in zip(dev_bytes, dev_clen):
            cxy = _deflate_len(xb + yb)
            sim = (cx + cy - cxy) / max(cx, cy)
            if sim > best:
                best = sim
        out[i] = best
    return out


def score_gzip_state_cached(chunk_bytes: list[bytes], dev_bytes: list[bytes]) -> np.ndarray:
    """Optimized gzip NCD: compress xb once per chunk, then copy zlib state across 64 dev blocks."""
    dev_clen = [_deflate_len(y) for y in dev_bytes]
    out = np.empty(len(chunk_bytes), dtype=np.float32)
    for i, xb in enumerate(chunk_bytes):
        base = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=15, strategy=zlib.Z_DEFAULT_STRATEGY)
        prefix_out = base.compress(xb)
        prefix_len = len(prefix_out)
        # Exact C(xb) via copy + flush
        c_only = base.copy()
        cx = prefix_len + len(c_only.flush())
        best = -1e9
        for yb, cy in zip(dev_bytes, dev_clen):
            c_xy = base.copy()
            cxy = prefix_len + len(c_xy.compress(yb) + c_xy.flush())
            sim = (cx + cy - cxy) / max(cx, cy)
            if sim > best:
                best = sim
        out[i] = best
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp21-pool-dir", type=Path, default=None)
    ap.add_argument("--target", type=str, default="pubmed")
    ap.add_argument("--n-chunks", type=int, default=2000)
    ap.add_argument("--n-chunks-lexical", type=int, default=10000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    st = _load_score_target()
    rng = np.random.default_rng(20261228)

    if args.exp21_pool_dir is not None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        vocab_size = int(tok.vocab_size)
        all_train = np.load(args.exp21_pool_dir / "train_tokens.npy", mmap_mode="r")
        with np.load(args.exp21_pool_dir / f"{args.target}_dev.npz", allow_pickle=False) as d:
            dev_tokens = np.array(d["tokens"], dtype=np.uint16)
        idx = rng.choice(len(all_train), size=args.n_chunks_lexical, replace=False)
        lex_tokens = np.array(all_train[idx], dtype=np.uint16)
        decode_fn = lambda row: tok.decode(row.tolist()).encode("utf-8", errors="ignore")
        regime = f"exp21_512tok_{args.target}"
    else:
        from tokenizers import Tokenizer
        ddir = REPO / "experiments/04_validation_guided_zipmix/expt_v2/data"
        tok = Tokenizer.from_file(str(ddir / "tokenizer.json"))
        vocab_size = int(tok.get_vocab_size())
        with np.load(ddir / "train.npz", allow_pickle=False) as d:
            all_train = d["tokens"]
        with np.load(ddir / "dev.npz", allow_pickle=False) as d:
            dev_tokens = np.array(d["tokens"], dtype=np.uint16)
        idx = rng.choice(len(all_train), size=min(args.n_chunks_lexical, len(all_train)), replace=False)
        lex_tokens = np.array(all_train[idx], dtype=np.uint16)
        decode_fn = lambda row: tok.decode(row.tolist()).encode("utf-8", errors="ignore")
        regime = "exp17_128tok_pubmed"

    n_lex = len(lex_tokens)
    n_gz = min(args.n_chunks, n_lex)
    gz_tokens = lex_tokens[:n_gz]
    dev_bytes = [decode_fn(r) for r in dev_tokens]

    # 1. Decode timing (separate)
    c0, w0 = cpu_sec(), time.perf_counter()
    gz_bytes = [decode_fn(r) for r in gz_tokens]
    dec_cpu, dec_wall = cpu_sec() - c0, time.perf_counter() - w0

    # 2. DSIR collision-free (on n_lex chunks, normalized per 10k chunks)
    c0, w0 = cpu_sec(), time.perf_counter()
    _ = st.compute_dsir_collisionfree(lex_tokens, dev_tokens, vocab_size=vocab_size, bigram_buckets=131072, batch_size=n_lex)
    ds_cpu, ds_wall = cpu_sec() - c0, time.perf_counter() - w0

    # 3. TF-IDF max + centroid (on n_lex chunks, normalized per 10k chunks)
    c0, w0 = cpu_sec(), time.perf_counter()
    _, _ = st.compute_tfidf_max_and_centroid(lex_tokens, dev_tokens, vocab_size=vocab_size, batch_size=n_lex)
    tf_cpu, tf_wall = cpu_sec() - c0, time.perf_counter() - w0

    # 4. Naive gzip NCD (pure compression, decode excluded!)
    c0, w0 = cpu_sec(), time.perf_counter()
    sc_naive = score_gzip_naive(gz_bytes, dev_bytes)
    gz_naive_cpu, gz_naive_wall = cpu_sec() - c0, time.perf_counter() - w0

    # 5. State-cached gzip NCD via zlib.compressobj.copy() (pure compression, decode excluded!)
    c0, w0 = cpu_sec(), time.perf_counter()
    sc_cached = score_gzip_state_cached(gz_bytes, dev_bytes)
    gz_cached_cpu, gz_cached_wall = cpu_sec() - c0, time.perf_counter() - w0

    max_diff = float(np.max(np.abs(sc_naive - sc_cached)))
    assert max_diff < 1e-6, f"State-cached gzip diverged from naive: max_diff={max_diff}"

    # Normalize to OS CPU seconds per 10,000 chunks
    scale_lex = 10000.0 / n_lex
    scale_gz = 10000.0 / n_gz
    ds_10k = ds_cpu * scale_lex
    tf_10k = tf_cpu * scale_lex
    dec_10k = dec_cpu * scale_gz
    gzn_10k = gz_naive_cpu * scale_gz
    gzc_10k = gz_cached_cpu * scale_gz

    out = {
        "regime": regime,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "omp_num_threads": 1,
        "vocab_size": vocab_size,
        "seq_len": int(lex_tokens.shape[1]),
        "n_dev_blocks": int(len(dev_tokens)),
        "n_chunks_lexical": int(n_lex),
        "n_chunks_gzip": int(n_gz),
        "mean_chunk_bytes": round(float(np.mean([len(b) for b in gz_bytes])), 1),
        "state_cached_vs_naive_max_abs_diff": max_diff,
        "raw_os_cpu_sec": {
            "decode_only": round(dec_cpu, 4),
            "dsir_collisionfree": round(ds_cpu, 4),
            "tfidf_max_and_cent": round(tf_cpu, 4),
            "gzip_naive_pure": round(gz_naive_cpu, 4),
            "gzip_state_cached_pure": round(gz_cached_cpu, 4),
        },
        "raw_wall_sec": {
            "decode_only": round(dec_wall, 4),
            "dsir_collisionfree": round(ds_wall, 4),
            "tfidf_max_and_cent": round(tf_wall, 4),
            "gzip_naive_pure": round(gz_naive_wall, 4),
            "gzip_state_cached_pure": round(gz_cached_wall, 4),
        },
        "os_cpu_sec_per_10k_chunks": {
            "decode_only": round(dec_10k, 3),
            "dsir_collisionfree": round(ds_10k, 3),
            "tfidf_max_and_cent": round(tf_10k, 3),
            "gzip_naive_pure": round(gzn_10k, 3),
            "gzip_state_cached_pure": round(gzc_10k, 3),
        },
        "pure_cpu_ratios_excluding_decode": {
            "gzip_naive_over_dsir": round(gzn_10k / max(ds_10k, 1e-9), 1),
            "gzip_state_cached_over_dsir": round(gzc_10k / max(ds_10k, 1e-9), 1),
            "gzip_naive_over_tfidf": round(gzn_10k / max(tf_10k, 1e-9), 1),
            "gzip_state_cached_over_tfidf": round(gzc_10k / max(tf_10k, 1e-9), 1),
            "state_cache_speedup_vs_naive": round(gzn_10k / max(gzc_10k, 1e-9), 2),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
