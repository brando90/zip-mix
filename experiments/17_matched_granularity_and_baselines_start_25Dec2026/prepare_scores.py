#!/usr/bin/env python3
"""Precompute all matched 128-token chunk scores for Experiment 17.

Every scorer consumes the exact same 128-token chunks (tokens or UTF-8 decoded text)
and the exact same 64 128-token development blocks.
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
from tokenizers import Tokenizer

try:
    import zstandard as zstd
except Exception:
    zstd = None

_LIBZSTD = None
if zstd is None:
    import ctypes
    for _cand in ("/opt/homebrew/lib/libzstd.dylib", "/usr/local/lib/libzstd.dylib", "libzstd.so.1"):
        try:
            _lib = ctypes.CDLL(_cand)
            _lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            _lib.ZSTD_compressBound.restype = ctypes.c_size_t
            _lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            _lib.ZSTD_compress.restype = ctypes.c_size_t
            _LIBZSTD = _lib
            break
        except Exception:
            pass


_DEV_BYTES: list[bytes] = []
_DEV_GZIP_LEN: list[int] = []
_DEV_ZSTD_LEN: list[int] = []


def _deflate_len(data: bytes) -> int:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=15, strategy=zlib.Z_DEFAULT_STRATEGY)
    return len(comp.compress(data) + comp.flush())


def _zstd_len(data: bytes) -> int:
    if zstd is not None:
        return len(zstd.ZstdCompressor(level=3).compress(data))
    if _LIBZSTD is not None:
        import ctypes
        cap = _LIBZSTD.ZSTD_compressBound(len(data))
        dst = ctypes.create_string_buffer(cap)
        return int(_LIBZSTD.ZSTD_compress(dst, cap, data, len(data), 3))
    raise RuntimeError("No zstd backend available")


def _init_worker(dev_bytes: list[bytes], use_zstd: bool) -> None:
    global _DEV_BYTES, _DEV_GZIP_LEN, _DEV_ZSTD_LEN
    _DEV_BYTES = dev_bytes
    _DEV_GZIP_LEN = [_deflate_len(v) for v in dev_bytes]
    if use_zstd and (zstd is not None or _LIBZSTD is not None):
        _DEV_ZSTD_LEN = [_zstd_len(v) for v in dev_bytes]
    else:
        _DEV_ZSTD_LEN = []


def _score_batch_compression(batch_bytes: list[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(batch_bytes)
    gzip_max = np.empty(n, dtype=np.float32)
    gzip_mean = np.empty(n, dtype=np.float32)
    mi_max = np.empty(n, dtype=np.float32)
    has_zstd = len(_DEV_ZSTD_LEN) > 0
    zstd_max = np.empty(n, dtype=np.float32) if has_zstd else np.full(n, np.nan, dtype=np.float32)
    zcomp = zstd.ZstdCompressor(level=3) if (has_zstd and zstd is not None) else None

    for i, xb in enumerate(batch_bytes):
        cx = _deflate_len(xb)
        best_ncd = -1e9
        sum_ncd = 0.0
        best_mi = -1e9
        for yb, cy in zip(_DEV_BYTES, _DEV_GZIP_LEN):
            cxy = _deflate_len(xb + yb)
            ic = cx + cy - cxy
            sim = ic / max(cx, cy)
            if sim > best_ncd:
                best_ncd = sim
            sum_ncd += sim
            if ic > best_mi:
                best_mi = ic
        gzip_max[i] = best_ncd
        gzip_mean[i] = sum_ncd / len(_DEV_BYTES)
        mi_max[i] = best_mi

        if has_zstd:
            cxz = len(zcomp.compress(xb)) if zcomp is not None else _zstd_len(xb)
            best_z = -1e9
            for yb, cyz in zip(_DEV_BYTES, _DEV_ZSTD_LEN):
                cxyz = len(zcomp.compress(xb + yb)) if zcomp is not None else _zstd_len(xb + yb)
                simz = (cxz + cyz - cxyz) / max(cxz, cyz)
                if simz > best_z:
                    best_z = simz
            zstd_max[i] = best_z

    return gzip_max, gzip_mean, mi_max, zstd_max


def compute_bpe_tfidf(train_tokens: np.ndarray, dev_tokens: np.ndarray, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(train_tokens)
    df = np.zeros(vocab_size, dtype=np.float64)
    for row in train_tokens:
        df[np.unique(row)] += 1.0
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0

    rows, cols, vals = [], [], []
    for i, row in enumerate(train_tokens):
        uniq, cnt = np.unique(row, return_counts=True)
        w = cnt.astype(np.float64) * idf[uniq]
        norm = np.linalg.norm(w)
        if norm > 0:
            w /= norm
        rows.extend([i] * len(uniq))
        cols.extend(uniq.tolist())
        vals.extend(w.tolist())
    X_train = csr_matrix((vals, (rows, cols)), shape=(n, vocab_size), dtype=np.float64)

    dev_tf = np.bincount(dev_tokens.reshape(-1), minlength=vocab_size).astype(np.float64)
    q_cent = dev_tf * idf
    q_cent /= max(np.linalg.norm(q_cent), 1e-12)
    centroid_scores = np.asarray(X_train @ q_cent).reshape(-1).astype(np.float32)

    d_rows, d_cols, d_vals = [], [], []
    for j, row in enumerate(dev_tokens):
        uniq, cnt = np.unique(row, return_counts=True)
        w = cnt.astype(np.float64) * idf[uniq]
        norm = np.linalg.norm(w)
        if norm > 0:
            w /= norm
        d_rows.extend([j] * len(uniq))
        d_cols.extend(uniq.tolist())
        d_vals.extend(w.tolist())
    X_dev = csr_matrix((d_vals, (d_rows, d_cols)), shape=(len(dev_tokens), vocab_size), dtype=np.float64)
    max_scores = (X_train @ X_dev.T).toarray().max(axis=1).astype(np.float32)
    return centroid_scores, max_scores


def compute_dsir(train_tokens: np.ndarray, dev_tokens: np.ndarray, n_buckets: int = 10000) -> np.ndarray:
    """DSIR hashed 1+2-gram log-importance weight (Xie et al., 2023)."""
    def hash_ngrams(row: np.ndarray) -> np.ndarray:
        u = row.astype(np.uint64) % n_buckets
        b = ((row[:-1].astype(np.uint64) * np.uint64(1315423911) + row[1:].astype(np.uint64)) % n_buckets)
        return np.concatenate([u, b])

    pool_counts = np.ones(n_buckets, dtype=np.float64)
    for row in train_tokens:
        np.add.at(pool_counts, hash_ngrams(row), 1.0)
    dev_counts = np.ones(n_buckets, dtype=np.float64)
    for row in dev_tokens:
        np.add.at(dev_counts, hash_ngrams(row), 1.0)

    log_ratio = np.log(dev_counts / dev_counts.sum()) - np.log(pool_counts / pool_counts.sum())
    out = np.empty(len(train_tokens), dtype=np.float32)
    for i, row in enumerate(train_tokens):
        out[i] = float(log_ratio[hash_ngrams(row)].mean())
    return out


def compute_dense_scores(train_texts: list[str], dev_texts: list[str], model_name: str, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = SentenceTransformer(model_name, device=device)
    dev_emb = model.encode(dev_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    centroid = dev_emb.mean(axis=0)
    centroid /= max(np.linalg.norm(centroid), 1e-12)
    train_emb = model.encode(train_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    cent_scores = (train_emb @ centroid).astype(np.float32)
    max_scores = (train_emb @ dev_emb.T).max(axis=1).astype(np.float32)
    return cent_scores, max_scores


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dense-model", type=str, default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    ap.add_argument("--skip-dense", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    tok = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tok.get_vocab_size()
    with np.load(args.data_dir / "train.npz", allow_pickle=False) as d:
        train_tokens = d["tokens"]
        doc_gzip_max = d["score"].astype(np.float32)
    with np.load(args.data_dir / "dev.npz", allow_pickle=False) as d:
        dev_tokens = d["tokens"]

    n = len(train_tokens)
    print(f"[Exp17 score] n={n}, dev={len(dev_tokens)}, workers={args.workers}", flush=True)

    tfidf_cent, tfidf_max = compute_bpe_tfidf(train_tokens, dev_tokens, vocab_size)
    dsir = compute_dsir(train_tokens, dev_tokens)
    print(f"  lexical (TF-IDF + DSIR) done in {time.time() - t0:.1f}s", flush=True)

    dev_texts = [tok.decode(row.tolist()) for row in dev_tokens]
    train_texts = [tok.decode(row.tolist()) for row in train_tokens]
    dev_bytes = [t.encode("utf-8", errors="ignore") for t in dev_texts]
    train_bytes = [t.encode("utf-8", errors="ignore") for t in train_texts]

    use_zstd = (zstd is not None) or (_LIBZSTD is not None)
    batch_sz = 2000
    batches = [train_bytes[i : i + batch_sz] for i in range(0, n, batch_sz)]
    gmax_l, gmean_l, mimax_l, zmax_l = [], [], [], []
    t_c = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(dev_bytes, use_zstd)) as ex:
        for gm, gmn, mm, zm in ex.map(_score_batch_compression, batches):
            gmax_l.append(gm)
            gmean_l.append(gmn)
            mimax_l.append(mm)
            zmax_l.append(zm)
    chunk_gzip_max = np.concatenate(gmax_l)
    chunk_gzip_mean = np.concatenate(gmean_l)
    chunk_mi_gzip_max = np.concatenate(mimax_l)
    chunk_zstd_max = np.concatenate(zmax_l)
    print(f"  compression (gzip + mi + zstd={use_zstd}) done in {time.time() - t_c:.1f}s", flush=True)

    dense_cent = np.full(n, np.nan, dtype=np.float32)
    dense_max = np.full(n, np.nan, dtype=np.float32)
    dense_used = None
    if not args.skip_dense:
        t_d = time.time()
        try:
            dense_cent, dense_max = compute_dense_scores(train_texts, dev_texts, args.dense_model)
            dense_used = args.dense_model
            print(f"  dense ({args.dense_model}) done in {time.time() - t_d:.1f}s", flush=True)
        except Exception as exc:
            print(f"  WARN dense model failed ({exc}); trying sentence-transformers/all-MiniLM-L6-v2", flush=True)
            try:
                dense_cent, dense_max = compute_dense_scores(train_texts, dev_texts, "sentence-transformers/all-MiniLM-L6-v2")
                dense_used = "sentence-transformers/all-MiniLM-L6-v2"
                print(f"  dense fallback done in {time.time() - t_d:.1f}s", flush=True)
            except Exception as exc2:
                print(f"  WARN dense fallback failed ({exc2}); leaving NaN", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "doc_gzip_max": doc_gzip_max,
        "chunk_gzip_max": chunk_gzip_max,
        "chunk_gzip_mean": chunk_gzip_mean,
        "chunk_zstd_max": chunk_zstd_max,
        "chunk_mi_gzip_max": chunk_mi_gzip_max,
        "chunk_tfidf_centroid": tfidf_cent,
        "chunk_tfidf_max": tfidf_max,
        "chunk_dsir": dsir,
        "chunk_dense_centroid": dense_cent,
        "chunk_dense_max": dense_max,
    }
    np.savez_compressed(args.out, **arrays)

    # Save compact metadata & pairwise Spearman summary
    valid_keys = [k for k, v in arrays.items() if np.isfinite(v).all()]
    rho = {k1: {k2: round(float(spearmanr(arrays[k1], arrays[k2]).statistic), 4) for k2 in valid_keys} for k1 in valid_keys}
    meta = {
        "n_chunks": int(n),
        "n_dev_blocks": int(len(dev_tokens)),
        "use_zstd": bool(use_zstd),
        "dense_model": dense_used,
        "elapsed_sec": round(time.time() - t0, 2),
        "sha256": {k: sha256_array(v) for k, v in arrays.items()},
        "spearman": rho,
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[Exp17 score] Saved {args.out} and {meta_path} ({meta['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
