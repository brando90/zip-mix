#!/usr/bin/env python3
"""Re-pack Exp 21's decontaminated pool into native Qwen2.5 512-token chunks and score PubMed chunks.

Outputs into --out-dir (on Sherlock /scratch):
  - pubmed_tokens.npy (N_pm, 512) int32
  - pubmed_subdom.npy (N_pm,) int16  (0=PubMed Abstracts, 1=PubMed Central)
  - broad_tokens.npy  (N_brd, 512) int32  (capped to 200,000 chunks, 25k/broad domain)
  - dev_tokens.npy    (64, 512) int32
  - eval_target.npy   (1024, 512) int32
  - eval_broad.npy    (2048, 512) int32
  - pubmed_scores.npz (chunk_gzip_max, chunk_tfidf_max, chunk_dsir) float32
  - qwen_pool_manifest.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

E21_DIR = Path(__file__).resolve().parents[1] / "21_stratified_collisionfree_125m_start_26Dec2026"


def _load_score_target():
    name = "_exp21_score_target"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, E21_DIR / "score_target.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


st = _load_score_target()


def repack_to_qwen(
    gpt2_rows: np.ndarray, gpt2_tok, qwen_tok, seq_len: int = 512, max_chunks: int | None = None
) -> np.ndarray:
    """Decode GPT-2 rows and pack into exact seq_len native Qwen2.5 token chunks (int32)."""
    eos = qwen_tok.eos_token_id
    buf: list[int] = []
    out: list[list[int]] = []
    batch = 2000
    for start in range(0, len(gpt2_rows), batch):
        end = min(len(gpt2_rows), start + batch)
        texts = [gpt2_tok.decode(gpt2_rows[i].tolist()) for i in range(start, end)]
        enc = qwen_tok(texts, add_special_tokens=False)["input_ids"]
        for ids in enc:
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= seq_len:
                out.append(buf[:seq_len])
                del buf[:seq_len]
                if max_chunks is not None and len(out) >= max_chunks:
                    return np.asarray(out, dtype=np.int32)
    return np.asarray(out, dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp21-pool-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    qwen_vocab = len(qwen_tok)

    pool_man = json.loads((args.exp21_pool_dir / "pool_manifest.json").read_text())
    dom_map = pool_man["domains"]
    pm_abs_id = dom_map["PubMed Abstracts"]
    pm_cen_id = dom_map["PubMed Central"]
    broad_ids = [v for k, v in dom_map.items() if k not in {"PubMed Abstracts", "PubMed Central"}]

    train_tokens = np.load(args.exp21_pool_dir / "train_tokens.npy", mmap_mode="r")
    train_domain = np.load(args.exp21_pool_dir / "train_domain.npy")

    print("[Exp22 prep] Re-packing PubMed Abstracts & Central into native Qwen2.5 512-token chunks...", flush=True)
    abs_q = repack_to_qwen(train_tokens[train_domain == pm_abs_id], gpt2_tok, qwen_tok, seq_len=args.seq_len)
    cen_q = repack_to_qwen(train_tokens[train_domain == pm_cen_id], gpt2_tok, qwen_tok, seq_len=args.seq_len)
    pm_tokens = np.concatenate([abs_q, cen_q], axis=0)
    pm_subdom = np.concatenate([np.zeros(len(abs_q), dtype=np.int16), np.ones(len(cen_q), dtype=np.int16)])
    print(f"  PubMed native Qwen chunks: Abs={len(abs_q):,}, Cen={len(cen_q):,}, total={len(pm_tokens):,}", flush=True)

    # Broad pool: 25,000 native Qwen chunks per broad domain = 200,000 broad chunks (ample for 80% of 117k = 94k)
    brd_parts = []
    for bid in broad_ids:
        b_idx = np.where(train_domain == bid)[0][:35000]
        bq = repack_to_qwen(train_tokens[b_idx], gpt2_tok, qwen_tok, seq_len=args.seq_len, max_chunks=25000)
        brd_parts.append(bq)
    brd_tokens = np.concatenate(brd_parts, axis=0)
    print(f"  Broad native Qwen chunks: {len(brd_tokens):,}", flush=True)

    # Native Qwen dev & eval blocks (1-to-1 truncated/padded or packed to exact 512)
    with np.load(args.exp21_pool_dir / "pubmed_dev.npz", allow_pickle=False) as d:
        dev_q = repack_to_qwen(d["tokens"], gpt2_tok, qwen_tok, seq_len=args.seq_len, max_chunks=64)
    with np.load(args.exp21_pool_dir / "pubmed_eval_target.npz", allow_pickle=False) as d:
        et_q = repack_to_qwen(d["tokens"], gpt2_tok, qwen_tok, seq_len=args.seq_len, max_chunks=1024)
    with np.load(args.exp21_pool_dir / "pubmed_eval_broad.npz", allow_pickle=False) as d:
        eb_q = repack_to_qwen(d["tokens"], gpt2_tok, qwen_tok, seq_len=args.seq_len, max_chunks=2048)

    np.save(args.out_dir / "pubmed_tokens.npy", pm_tokens)
    np.save(args.out_dir / "pubmed_subdom.npy", pm_subdom)
    np.save(args.out_dir / "broad_tokens.npy", brd_tokens)
    np.save(args.out_dir / "dev_tokens.npy", dev_q)
    np.save(args.out_dir / "eval_target.npy", et_q)
    np.save(args.out_dir / "eval_broad.npy", eb_q)

    # Score native Qwen PubMed chunks
    print(f"[Exp22 prep] Scoring {len(pm_tokens):,} native Qwen PubMed chunks...", flush=True)
    t_tf = time.time()
    _, tfidf_max = st.compute_tfidf_max_and_centroid(pm_tokens, dev_q, vocab_size=qwen_vocab)
    tf_wall = time.time() - t_tf

    t_ds = time.time()
    dsir = st.compute_dsir_collisionfree(pm_tokens, dev_q, vocab_size=qwen_vocab, bigram_buckets=131072)
    ds_wall = time.time() - t_ds

    t_gz = time.time()
    dev_bytes = [qwen_tok.decode(row.tolist()).encode("utf-8", errors="ignore") for row in dev_q]
    n_pm = len(pm_tokens)
    gzip_max = np.empty(n_pm, dtype=np.float32)
    chunk_sz = 10000
    with ProcessPoolExecutor(max_workers=args.workers, initializer=st._init_gzip_worker, initargs=(dev_bytes,)) as ex:
        for start in range(0, n_pm, chunk_sz):
            end = min(n_pm, start + chunk_sz)
            sub_bytes = [qwen_tok.decode(pm_tokens[i].tolist()).encode("utf-8", errors="ignore") for i in range(start, end)]
            sub_batches = [sub_bytes[j : j + 500] for j in range(0, len(sub_bytes), 500)]
            gzip_max[start:end] = np.concatenate(list(ex.map(st._score_gzip_batch, sub_batches)))
    gz_wall = time.time() - t_gz
    gz_core = gz_wall * args.workers

    scores = {"chunk_gzip_max": gzip_max, "chunk_tfidf_max": tfidf_max, "chunk_dsir": dsir}
    np.savez_compressed(args.out_dir / "pubmed_scores.npz", **scores)

    man = {
        "model_id": args.model_id,
        "qwen_vocab_size": int(qwen_vocab),
        "seq_len": int(args.seq_len),
        "n_pubmed_chunks": int(n_pm),
        "n_pubmed_abstracts_chunks": int(len(abs_q)),
        "n_pubmed_central_chunks": int(len(cen_q)),
        "n_broad_chunks": int(len(brd_tokens)),
        "n_dev_blocks": int(len(dev_q)),
        "n_eval_target_blocks": int(len(et_q)),
        "n_eval_broad_blocks": int(len(eb_q)),
        "timing_sec": {
            "tfidf_max_wall_sec": round(tf_wall, 2),
            "dsir_wall_sec": round(ds_wall, 2),
            "gzip_max_wall_sec": round(gz_wall, 2),
            "gzip_max_core_sec": round(gz_core, 1),
            "total_wall_sec": round(time.time() - t0, 2),
        },
        "sha256": {k: st.sha256_array(v) for k, v in scores.items()},
        "spearman_pubmed": {
            "gzip_vs_tfidf_max": round(float(spearmanr(gzip_max, tfidf_max).statistic), 4),
            "gzip_vs_dsir": round(float(spearmanr(gzip_max, dsir).statistic), 4),
            "tfidf_max_vs_dsir": round(float(spearmanr(tfidf_max, dsir).statistic), 4),
        },
    }
    (args.out_dir / "qwen_pool_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(f"[Exp22 prep] Done in {man['timing_sec']['total_wall_sec']}s | spearman={man['spearman_pubmed']}", flush=True)


if __name__ == "__main__":
    main()
