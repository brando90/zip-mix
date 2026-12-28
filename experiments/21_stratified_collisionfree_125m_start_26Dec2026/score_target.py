#!/usr/bin/env python3
"""Score all 1.5M chunks for one target (pubmed or legal_patent) with exact timing receipts:
  - chunk_tfidf_max & chunk_tfidf_centroid (vectorized batched sparse cosine)
  - chunk_dsir (collision-free: exact 50,257 unigrams + separate 131,072 bigram buckets)
  - chunk_gzip_max (32-process ProcessPoolExecutor)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import zlib

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from transformers import AutoTokenizer

_DEV_BYTES: list[bytes] = []
_DEV_CLEN: list[int] = []


def _deflate_len(data: bytes) -> int:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=15, strategy=zlib.Z_DEFAULT_STRATEGY)
    return len(comp.compress(data) + comp.flush())


def _init_gzip_worker(dev_bytes: list[bytes]) -> None:
    global _DEV_BYTES, _DEV_CLEN
    _DEV_BYTES = dev_bytes
    _DEV_CLEN = [_deflate_len(v) for v in dev_bytes]


def _score_gzip_batch(batch_bytes: list[bytes]) -> np.ndarray:
    out = np.empty(len(batch_bytes), dtype=np.float32)
    for i, xb in enumerate(batch_bytes):
        cx = _deflate_len(xb)
        best = -1e9
        for yb, cy in zip(_DEV_BYTES, _DEV_CLEN):
            cxy = _deflate_len(xb + yb)
            sim = (cx + cy - cxy) / max(cx, cy)
            if sim > best:
                best = sim
        out[i] = best
    return out


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compute_tfidf_max_and_centroid(
    train_tokens: np.ndarray, dev_tokens: np.ndarray, vocab_size: int, batch_size: int = 50000
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batched sparse BPE TF-IDF computing BOTH centroid and max-over-dev cosine."""
    n, seq_len = train_tokens.shape
    df = np.zeros(vocab_size, dtype=np.float64)
    # Batched document-frequency calculation via CSR binary indicator
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        blk = np.asarray(train_tokens[start:end], dtype=np.int32)
        b = end - start
        rows = np.repeat(np.arange(b, dtype=np.int32), seq_len)
        cols = blk.reshape(-1)
        mat = csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(b, vocab_size))
        mat.sum_duplicates()
        mat.data[:] = 1.0
        df += np.asarray(mat.sum(axis=0)).reshape(-1)
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0

    # Dev centroid vector (V,) and dev block matrix (D, V)
    dev_tf = np.bincount(dev_tokens.reshape(-1), minlength=vocab_size).astype(np.float64)
    q_cent = dev_tf * idf
    q_cent /= max(np.linalg.norm(q_cent), 1e-12)

    d_n, d_seq = dev_tokens.shape
    d_rows = np.repeat(np.arange(d_n, dtype=np.int32), d_seq)
    d_cols = np.asarray(dev_tokens, dtype=np.int32).reshape(-1)
    X_dev = csr_matrix((np.ones(len(d_cols), dtype=np.float64), (d_rows, d_cols)), shape=(d_n, vocab_size))
    X_dev.sum_duplicates()
    X_dev = X_dev.multiply(idf)
    d_norms = np.sqrt(np.asarray(X_dev.multiply(X_dev).sum(axis=1)).reshape(-1))
    X_dev = X_dev.multiply(1.0 / np.maximum(d_norms, 1e-12)[:, None]).tocsr()
    X_dev_T = X_dev.T.tocsr()

    cent_out = np.empty(n, dtype=np.float32)
    max_out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        blk = np.asarray(train_tokens[start:end], dtype=np.int32)
        b = end - start
        rows = np.repeat(np.arange(b, dtype=np.int32), seq_len)
        cols = blk.reshape(-1)
        X = csr_matrix((np.ones(len(cols), dtype=np.float64), (rows, cols)), shape=(b, vocab_size))
        X.sum_duplicates()
        X = X.multiply(idf)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).reshape(-1))
        X = X.multiply(1.0 / np.maximum(norms, 1e-12)[:, None]).tocsr()
        cent_out[start:end] = (X @ q_cent).astype(np.float32)
        sim = (X @ X_dev_T).toarray()
        max_out[start:end] = sim.max(axis=1).astype(np.float32)
    return cent_out, max_out


def compute_dsir_collisionfree(
    train_tokens: np.ndarray,
    dev_tokens: np.ndarray,
    vocab_size: int,
    bigram_buckets: int = 131072,
    batch_size: int = 50000,
    alpha: float = 0.01,
) -> np.ndarray:
    """Collision-free DSIR: exact vocab_size unigram counts + separate bigram_buckets bigram table."""
    n = len(train_tokens)
    mask = np.uint64(bigram_buckets - 1)
    assert (bigram_buckets & (bigram_buckets - 1)) == 0, "bigram_buckets must be power of 2"

    pool_uni = np.full(vocab_size, alpha, dtype=np.float64)
    pool_bi = np.full(bigram_buckets, alpha, dtype=np.float64)
    for start in range(0, n, batch_size):
        blk = np.asarray(train_tokens[start : min(n, start + batch_size)], dtype=np.uint64)
        pool_uni += np.bincount(blk.reshape(-1), minlength=vocab_size)
        bi = ((blk[:, :-1] * np.uint64(1315423911) + blk[:, 1:]) & mask).reshape(-1)
        pool_bi += np.bincount(bi, minlength=bigram_buckets)

    dev_u = np.asarray(dev_tokens, dtype=np.uint64)
    dev_uni = np.full(vocab_size, alpha, dtype=np.float64) + np.bincount(dev_u.reshape(-1), minlength=vocab_size)
    dev_bi_idx = ((dev_u[:, :-1] * np.uint64(1315423911) + dev_u[:, 1:]) & mask).reshape(-1)
    dev_bi = np.full(bigram_buckets, alpha, dtype=np.float64) + np.bincount(dev_bi_idx, minlength=bigram_buckets)

    lr_uni = np.log(dev_uni / dev_uni.sum()) - np.log(pool_uni / pool_uni.sum())
    lr_bi = np.log(dev_bi / dev_bi.sum()) - np.log(pool_bi / pool_bi.sum())

    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        blk = np.asarray(train_tokens[start:end], dtype=np.uint64)
        bi = (blk[:, :-1] * np.uint64(1315423911) + blk[:, 1:]) & mask
        u_sum = lr_uni[blk].sum(axis=1)
        b_sum = lr_bi[bi].sum(axis=1)
        out[start:end] = ((u_sum + b_sum) / (blk.shape[1] + bi.shape[1])).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", type=Path, required=True)
    ap.add_argument("--target", choices=["pubmed", "legal_patent", "code_qa"], required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    ap.add_argument("--bigram-buckets", type=int, default=131072)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("gpt2")
    vocab_size = tok.vocab_size
    assert vocab_size == 50257

    train_tokens = np.load(args.pool_dir / "train_tokens.npy", mmap_mode="r")
    with np.load(args.pool_dir / f"{args.target}_dev.npz", allow_pickle=False) as d:
        dev_tokens = d["tokens"]
    n = len(train_tokens)
    print(f"[Exp21 score {args.target}] Scoring {n:,} chunks with workers={args.workers}...", flush=True)

    t_tf = time.time()
    tfidf_cent, tfidf_max = compute_tfidf_max_and_centroid(train_tokens, dev_tokens, vocab_size)
    tf_wall = time.time() - t_tf
    print(f"  TF-IDF (max+cent) done in {tf_wall:.2f}s wall", flush=True)

    t_ds = time.time()
    dsir = compute_dsir_collisionfree(train_tokens, dev_tokens, vocab_size, bigram_buckets=args.bigram_buckets)
    ds_wall = time.time() - t_ds
    print(f"  DSIR (50,257 uni + {args.bigram_buckets:,} bi) done in {ds_wall:.2f}s wall", flush=True)

    t_gz = time.time()
    dev_bytes = [tok.decode(row.tolist()).encode("utf-8", errors="ignore") for row in dev_tokens]
    gzip_max = np.empty(n, dtype=np.float32)
    chunk_sz = 20000
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_gzip_worker, initargs=(dev_bytes,)) as ex:
        for start in range(0, n, chunk_sz):
            end = min(n, start + chunk_sz)
            sub_bytes = [tok.decode(train_tokens[i].tolist()).encode("utf-8", errors="ignore") for i in range(start, end)]
            sub_batches = [sub_bytes[j : j + 500] for j in range(0, len(sub_bytes), 500)]
            gzip_max[start:end] = np.concatenate(list(ex.map(_score_gzip_batch, sub_batches)))
            if (start // chunk_sz) % 10 == 0:
                print(f"  gzip scored {end:,}/{n:,} ({time.time()-t_gz:.1f}s)", flush=True)
    gz_wall = time.time() - t_gz
    gz_core_s = gz_wall * args.workers
    print(f"  gzip max done in {gz_wall:.2f}s wall ({gz_core_s:.1f} core-s on {args.workers} cores)", flush=True)

    scores = {
        "chunk_gzip_max": gzip_max,
        "chunk_tfidf_max": tfidf_max,
        "chunk_tfidf_centroid": tfidf_cent,
        "chunk_dsir": dsir,
    }
    np.savez_compressed(args.pool_dir / f"{args.target}_scores.npz", **scores)

    # Subsample 100k for fast exact-enough Spearman summary
    rng = np.random.default_rng(42)
    s_idx = rng.choice(n, size=min(100000, n), replace=False)
    manifest = {
        "target": args.target,
        "n_chunks": int(n),
        "n_dev_blocks": int(len(dev_tokens)),
        "vocab_size": int(vocab_size),
        "dsir_unigram_buckets": int(vocab_size),
        "dsir_bigram_buckets": int(args.bigram_buckets),
        "workers_gzip": int(args.workers),
        "timing_sec": {
            "tfidf_max_and_cent_wall_sec": round(tf_wall, 2),
            "dsir_wall_sec": round(ds_wall, 2),
            "gzip_max_wall_sec": round(gz_wall, 2),
            "gzip_max_core_sec": round(gz_core_s, 1),
            "gzip_over_tfidf_core_ratio": round(gz_core_s / max(tf_wall, 1e-6), 1),
            "gzip_over_dsir_core_ratio": round(gz_core_s / max(ds_wall, 1e-6), 1),
            "total_wall_sec": round(time.time() - t0, 2),
        },
        "sha256": {k: sha256_array(v) for k, v in scores.items()},
        "spearman_100k": {
            "gzip_vs_tfidf_max": round(float(spearmanr(gzip_max[s_idx], tfidf_max[s_idx]).statistic), 4),
            "gzip_vs_tfidf_cent": round(float(spearmanr(gzip_max[s_idx], tfidf_cent[s_idx]).statistic), 4),
            "gzip_vs_dsir": round(float(spearmanr(gzip_max[s_idx], dsir[s_idx]).statistic), 4),
            "tfidf_max_vs_dsir": round(float(spearmanr(tfidf_max[s_idx], dsir[s_idx]).statistic), 4),
        },
    }
    (args.pool_dir / f"{args.target}_score_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Exp21 score {args.target}] Done! timing={manifest['timing_sec']}", flush=True)


if __name__ == "__main__":
    main()
