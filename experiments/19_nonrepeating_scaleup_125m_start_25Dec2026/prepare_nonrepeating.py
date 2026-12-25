#!/usr/bin/env python3
"""Prepare fresh, decontaminated, non-repeating 512-token pool from monology/pile-uncopyrighted.

Outputs into --out-dir (kept on Sherlock /scratch, never committed to git):
- train_tokens.npy (N, 512) uint16
- train_domain.npy (N,) int16
- train_scores.npz (chunk_gzip_max, chunk_tfidf_centroid, chunk_dsir) float32
- dev.npz (64, 512) uint16
- eval_target.npz (1024, 512) uint16 + domain
- eval_broad.npz (2048, 512) uint16 + domain
- manifest.json (counts, hashes, decontamination receipt, timing)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time
import zlib

from datasets import load_dataset
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from transformers import AutoTokenizer

DOMAINS = [
    "ArXiv",
    "DM Mathematics",
    "FreeLaw",
    "Github",
    "Pile-CC",
    "PubMed Abstracts",
    "PubMed Central",
    "StackExchange",
    "USPTO Backgrounds",
    "Wikipedia (en)",
]
TARGET_DOMAINS = {"PubMed Abstracts", "PubMed Central"}
DOMAIN_TO_ID = {d: i for i, d in enumerate(DOMAINS)}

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


def extract_13grams(text: str) -> set[bytes]:
    words = re.findall(r"\w+", text.casefold())
    if len(words) < 13:
        return set()
    return {hashlib.blake2b(" ".join(words[i : i + 13]).encode(), digest_size=8).digest() for i in range(len(words) - 12)}


def compute_tfidf_centroid(train_tokens: np.ndarray, dev_tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    n = len(train_tokens)
    df = np.zeros(vocab_size, dtype=np.float64)
    # Chunked unique-per-row counting
    for i in range(n):
        df[np.unique(train_tokens[i])] += 1.0
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    dev_tf = np.bincount(dev_tokens.reshape(-1), minlength=vocab_size).astype(np.float64)
    q = dev_tf * idf
    q /= max(np.linalg.norm(q), 1e-12)

    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        uniq, cnt = np.unique(train_tokens[i], return_counts=True)
        w = cnt.astype(np.float64) * idf[uniq]
        norm = np.linalg.norm(w)
        out[i] = float(np.dot(w, q[uniq]) / norm) if norm > 0 else 0.0
    return out


def compute_dsir(train_tokens: np.ndarray, dev_tokens: np.ndarray, n_buckets: int = 10000) -> np.ndarray:
    def hash_ngrams(row: np.ndarray) -> np.ndarray:
        u = row.astype(np.uint64) % n_buckets
        b = ((row[:-1].astype(np.uint64) * np.uint64(1315423911) + row[1:].astype(np.uint64)) % n_buckets)
        return np.concatenate([u, b])

    pool_counts = np.ones(n_buckets, dtype=np.float64)
    for i in range(len(train_tokens)):
        np.add.at(pool_counts, hash_ngrams(train_tokens[i]), 1.0)
    dev_counts = np.ones(n_buckets, dtype=np.float64)
    for i in range(len(dev_tokens)):
        np.add.at(dev_counts, hash_ngrams(dev_tokens[i]), 1.0)

    log_ratio = np.log(dev_counts / dev_counts.sum()) - np.log(pool_counts / pool_counts.sum())
    out = np.empty(len(train_tokens), dtype=np.float32)
    for i in range(len(train_tokens)):
        out[i] = float(log_ratio[hash_ngrams(train_tokens[i])].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--chunks-per-domain", type=int, default=60000)
    ap.add_argument("--dev-target-blocks", type=int, default=64)
    ap.add_argument("--eval-target-blocks", type=int, default=1024)
    ap.add_argument("--eval-broad-blocks", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    vocab_size = tok.vocab_size
    eos_id = tok.eos_token_id
    assert vocab_size == 50257

    # Quotas: collect dev + eval FIRST from distinct documents, then train (with 13-gram decontamination!)
    dev_per_tgt = args.dev_target_blocks // len(TARGET_DOMAINS)  # 32 each
    eval_per_tgt = args.eval_target_blocks // len(TARGET_DOMAINS)  # 512 each
    broad_domains = [d for d in DOMAINS if d not in TARGET_DOMAINS]
    eval_per_broad = args.eval_broad_blocks // len(broad_domains)  # 256 each

    dev_chunks, dev_doms, dev_texts = [], [], []
    eval_tgt_chunks, eval_tgt_doms, eval_tgt_texts = [], [], []
    eval_brd_chunks, eval_brd_doms, eval_brd_texts = [], [], []
    eval_dev_grams: set[bytes] = set()
    seen_doc_hashes: set[bytes] = set()

    dev_counts = defaultdict(int)
    eval_counts = defaultdict(int)
    train_counts = defaultdict(int)
    train_chunks_list: list[np.ndarray] = []
    train_dom_list: list[int] = []
    # Per-domain token packing buffers so short documents (e.g., PubMed Abstracts < 512 tokens) are packed cleanly
    eval_buf: dict[str, list[int]] = defaultdict(list)
    train_buf: dict[str, list[int]] = defaultdict(list)
    decontam_dropped = 0
    dedup_dropped = 0

    def eval_dev_done() -> bool:
        t_ok = all(dev_counts[d] >= dev_per_tgt and eval_counts[d] >= eval_per_tgt for d in TARGET_DOMAINS)
        b_ok = all(eval_counts[d] >= eval_per_broad for d in broad_domains)
        return t_ok and b_ok

    def all_done() -> bool:
        return eval_dev_done() and all(train_counts[d] >= args.chunks_per_domain for d in DOMAINS)

    print(f"[Exp19 prep] Streaming monology/pile-uncopyrighted (target={args.chunks_per_domain}/dom, seq={args.seq_len})...", flush=True)
    ds = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
    docs_seen = 0
    eval_frozen = False

    for ex in ds:
        docs_seen += 1
        meta = ex.get("meta") or {}
        dom = meta.get("pile_set_name", "")
        if dom not in DOMAIN_TO_ID:
            continue
        if eval_frozen and train_counts[dom] >= args.chunks_per_domain:
            continue

        text = ex.get("text", "")
        if len(text) < 200:
            continue
        h = hashlib.blake2b(text[:2048].encode("utf-8", errors="ignore"), digest_size=12).digest()
        if h in seen_doc_hashes:
            dedup_dropped += 1
            continue
        seen_doc_hashes.add(h)

        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            continue
        dom_id = DOMAIN_TO_ID[dom]

        # Phase 1: fill dev & eval (packing short docs within same domain when needed)
        if not eval_frozen:
            need_dev = dom in TARGET_DOMAINS and dev_counts[dom] < dev_per_tgt
            need_eval_t = dom in TARGET_DOMAINS and eval_counts[dom] < eval_per_tgt
            need_eval_b = dom in broad_domains and eval_counts[dom] < eval_per_broad
            if need_dev or need_eval_t or need_eval_b:
                buf = eval_buf[dom]
                buf.extend(ids[: args.seq_len * 2])
                buf.append(eos_id)
                emitted = 0
                while len(buf) >= args.seq_len and emitted < 2:
                    blk = np.array(buf[: args.seq_len], dtype=np.uint16)
                    del buf[: args.seq_len]
                    emitted += 1
                    txt_blk = tok.decode(blk.tolist())
                    eval_dev_grams.update(extract_13grams(txt_blk))
                    if dom in TARGET_DOMAINS and dev_counts[dom] < dev_per_tgt:
                        dev_chunks.append(blk)
                        dev_doms.append(dom_id)
                        dev_texts.append(txt_blk)
                        dev_counts[dom] += 1
                    elif dom in TARGET_DOMAINS and eval_counts[dom] < eval_per_tgt:
                        eval_tgt_chunks.append(blk)
                        eval_tgt_doms.append(dom_id)
                        eval_tgt_texts.append(txt_blk)
                        eval_counts[dom] += 1
                    elif dom in broad_domains and eval_counts[dom] < eval_per_broad:
                        eval_brd_chunks.append(blk)
                        eval_brd_doms.append(dom_id)
                        eval_brd_texts.append(txt_blk)
                        eval_counts[dom] += 1
                if eval_dev_done():
                    eval_frozen = True
                    eval_buf.clear()
                    print(f"  [phase1] dev+eval frozen at doc {docs_seen} ({time.time()-t0:.1f}s), {len(eval_dev_grams)} 13-grams indexed", flush=True)
                continue

        # Phase 2: fill train pool (pack consecutive docs within domain, cap 8 chunks/doc, 13-gram decontaminate)
        if train_counts[dom] < args.chunks_per_domain:
            if eval_dev_grams and (extract_13grams(text[:16384]) & eval_dev_grams):
                decontam_dropped += 1
                continue
            buf = train_buf[dom]
            buf.extend(ids[: args.seq_len * 8])
            buf.append(eos_id)
            while len(buf) >= args.seq_len and train_counts[dom] < args.chunks_per_domain:
                blk = np.array(buf[: args.seq_len], dtype=np.uint16)
                del buf[: args.seq_len]
                train_chunks_list.append(blk)
                train_dom_list.append(dom_id)
                train_counts[dom] += 1

        if docs_seen % 50000 == 0:
            tot = sum(train_counts.values())
            min_d = min(DOMAINS, key=lambda d: train_counts[d])
            print(f"  docs={docs_seen} train_chunks={tot} ({time.time()-t0:.1f}s) min={min_d}:{train_counts[min_d]}", flush=True)
        if all_done():
            break

    train_tokens = np.stack(train_chunks_list, axis=0)
    train_domain = np.array(train_dom_list, dtype=np.int16)
    dev_arr = np.stack(dev_chunks, axis=0)
    eval_tgt_arr = np.stack(eval_tgt_chunks, axis=0)
    eval_brd_arr = np.stack(eval_brd_chunks, axis=0)

    print(f"[Exp19 prep] Collected train={train_tokens.shape}, dev={dev_arr.shape}, eval_tgt={eval_tgt_arr.shape}, eval_brd={eval_brd_arr.shape} in {time.time()-t0:.1f}s", flush=True)

    np.save(args.out_dir / "train_tokens.npy", train_tokens)
    np.save(args.out_dir / "train_domain.npy", train_domain)
    np.savez_compressed(args.out_dir / "dev.npz", tokens=dev_arr, domain=np.array(dev_doms, dtype=np.int16))
    np.savez_compressed(args.out_dir / "eval_target.npz", tokens=eval_tgt_arr, domain=np.array(eval_tgt_doms, dtype=np.int16))
    np.savez_compressed(args.out_dir / "eval_broad.npz", tokens=eval_brd_arr, domain=np.array(eval_brd_doms, dtype=np.int16))

    # Score matched 512-token chunks: TF-IDF centroid, DSIR, and gzip 1-NCD max
    t_s = time.time()
    tfidf_cent = compute_tfidf_centroid(train_tokens, dev_arr, vocab_size)
    print(f"  TF-IDF centroid done in {time.time()-t_s:.1f}s", flush=True)
    t_d = time.time()
    dsir = compute_dsir(train_tokens, dev_arr)
    print(f"  DSIR done in {time.time()-t_d:.1f}s", flush=True)

    t_g = time.time()
    dev_bytes = [t.encode("utf-8", errors="ignore") for t in dev_texts]
    # Decode in batches to keep memory low
    n = len(train_tokens)
    gzip_max = np.empty(n, dtype=np.float32)
    chunk_sz = 10000
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_gzip_worker, initargs=(dev_bytes,)) as ex:
        for start in range(0, n, chunk_sz):
            end = min(n, start + chunk_sz)
            sub_bytes = [tok.decode(train_tokens[i].tolist()).encode("utf-8", errors="ignore") for i in range(start, end)]
            sub_batches = [sub_bytes[j : j + 500] for j in range(0, len(sub_bytes), 500)]
            gzip_max[start:end] = np.concatenate(list(ex.map(_score_gzip_batch, sub_batches)))
            if (start // chunk_sz) % 10 == 0:
                print(f"  gzip scored {end}/{n} ({time.time()-t_g:.1f}s)", flush=True)
    print(f"  gzip max done in {time.time()-t_g:.1f}s", flush=True)

    np.savez_compressed(
        args.out_dir / "train_scores.npz",
        chunk_gzip_max=gzip_max,
        chunk_tfidf_centroid=tfidf_cent,
        chunk_dsir=dsir,
    )

    manifest = {
        "dataset": "monology/pile-uncopyrighted",
        "tokenizer": "gpt2",
        "vocab_size": vocab_size,
        "seq_len": args.seq_len,
        "domains": DOMAIN_TO_ID,
        "target_domains": sorted(TARGET_DOMAINS),
        "n_train_chunks": int(n),
        "n_train_tokens": int(n * args.seq_len),
        "n_dev_blocks": int(len(dev_arr)),
        "n_eval_target_blocks": int(len(eval_tgt_arr)),
        "n_eval_broad_blocks": int(len(eval_brd_arr)),
        "docs_seen": int(docs_seen),
        "dedup_dropped": int(dedup_dropped),
        "decontam_13gram_dropped": int(decontam_dropped),
        "train_counts_by_domain": {d: int(train_counts[d]) for d in DOMAINS},
        "spearman_scores": {
            "gzip_vs_tfidf": round(float(spearmanr(gzip_max, tfidf_cent).statistic), 4),
            "gzip_vs_dsir": round(float(spearmanr(gzip_max, dsir).statistic), 4),
            "tfidf_vs_dsir": round(float(spearmanr(tfidf_cent, dsir).statistic), 4),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Exp19 prep] Done in {manifest['elapsed_sec']}s | spearman={manifest['spearman_scores']}", flush=True)


if __name__ == "__main__":
    main()
