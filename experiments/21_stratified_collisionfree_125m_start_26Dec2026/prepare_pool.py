#!/usr/bin/env python3
"""Prepare a shared 1.5M-chunk (768M-token) non-repeating 512-token pool from monology/pile-uncopyrighted.

Decontaminates (exact hash + 13-gram overlap) against BOTH targets:
  - pubmed: PubMed Abstracts + PubMed Central
  - legal_patent: FreeLaw + USPTO Backgrounds

Outputs into --out-dir (on Sherlock /scratch, never committed to git):
  - train_tokens.npy (1_500_000, 512) uint16
  - train_domain.npy (1_500_000,) int16
  - {pubmed,legal_patent}_{dev,eval_target,eval_broad}.npz
  - pool_manifest.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

import numpy as np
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
DOMAIN_TO_ID = {d: i for i, d in enumerate(DOMAINS)}

TARGETS = {
    "pubmed": ["PubMed Abstracts", "PubMed Central"],
    "legal_patent": ["FreeLaw", "USPTO Backgrounds"],
}


def stream_pile_shards(n_shards: int = 30):
    """Stream monology/pile-uncopyrighted train/00..29.jsonl.zst directly via HTTPS + zstd."""
    try:
        import zstandard as zstd  # type: ignore
    except Exception:
        zstd = None

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    for idx in range(n_shards):
        url = f"https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/train/{idx:02d}.jsonl.zst"
        print(f"  [stream] opening shard {idx:02d}: {url}", flush=True)
        if zstd is not None:
            headers = {"User-Agent": "zip-mix-exp21"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(url, headers=headers)
            resp = urllib.request.urlopen(req, timeout=60)
            dctx = zstd.ZstdDecompressor()
            reader = dctx.stream_reader(resp)
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
            try:
                for line in text_stream:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
            finally:
                try:
                    text_stream.close()
                except Exception:
                    pass
                try:
                    resp.close()
                except Exception:
                    pass
        else:
            auth_flag = f"-H 'Authorization: Bearer {token}'" if token else ""
            cmd = f"curl -fsSL {auth_flag} -A 'zip-mix-exp21' '{url}' | zstd -dc"
            proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=subprocess.PIPE, text=True, errors="ignore")
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()


def extract_13grams(text: str) -> set[bytes]:
    words = re.findall(r"\w+", text.casefold())
    if len(words) < 13:
        return set()
    return {
        hashlib.blake2b(" ".join(words[i : i + 13]).encode(), digest_size=8).digest()
        for i in range(len(words) - 12)
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--chunks-per-domain", type=int, default=150000)
    ap.add_argument("--dev-target-blocks", type=int, default=64)
    ap.add_argument("--eval-target-blocks", type=int, default=1024)
    ap.add_argument("--eval-broad-blocks", type=int, default=2048)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    vocab_size = tok.vocab_size
    eos_id = tok.eos_token_id
    assert vocab_size == 50257

    # Per-domain dev/eval quotas:
    # Target domains (PubMed Abs/Cen, FreeLaw, USPTO): need 32 dev + 512 target eval + 256 broad eval (for the other target!)
    # Non-target domains (6 others): need 256 broad eval (shared across both targets)
    tgt_dom_set = {d for ds in TARGETS.values() for d in ds}
    dev_quota = {d: (args.dev_target_blocks // 2 if d in tgt_dom_set else 0) for d in DOMAINS}
    eval_tgt_quota = {d: (args.eval_target_blocks // 2 if d in tgt_dom_set else 0) for d in DOMAINS}
    eval_brd_quota = {d: args.eval_broad_blocks // 8 for d in DOMAINS}  # 256 per domain

    dev_by_dom: dict[str, list[np.ndarray]] = defaultdict(list)
    eval_tgt_by_dom: dict[str, list[np.ndarray]] = defaultdict(list)
    eval_brd_by_dom: dict[str, list[np.ndarray]] = defaultdict(list)

    eval_buf: dict[str, list[int]] = defaultdict(list)
    train_buf: dict[str, list[int]] = defaultdict(list)
    eval_dev_grams: set[bytes] = set()
    seen_doc_hashes: set[bytes] = set()

    total_train = args.chunks_per_domain * len(DOMAINS)
    train_tokens = np.empty((total_train, args.seq_len), dtype=np.uint16)
    train_domain = np.empty(total_train, dtype=np.int16)
    train_counts = defaultdict(int)
    write_ptr = 0
    dedup_dropped = 0
    decontam_dropped = 0
    docs_seen = 0
    eval_frozen = False

    def eval_dev_done() -> bool:
        return all(
            len(dev_by_dom[d]) >= dev_quota[d]
            and len(eval_tgt_by_dom[d]) >= eval_tgt_quota[d]
            and len(eval_brd_by_dom[d]) >= eval_brd_quota[d]
            for d in DOMAINS
        )

    def all_done() -> bool:
        return eval_frozen and all(train_counts[d] >= args.chunks_per_domain for d in DOMAINS)

    print(
        f"[Exp21 pool] Streaming monology/pile-uncopyrighted via direct HTTPS+zstd "
        f"(target={args.chunks_per_domain}/dom = {total_train:,} chunks, seq={args.seq_len})...",
        flush=True,
    )
    ds = stream_pile_shards(30)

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

        # Phase 1: collect disjoint dev + eval blocks for BOTH targets
        if not eval_frozen:
            need_dev = len(dev_by_dom[dom]) < dev_quota[dom]
            need_et = len(eval_tgt_by_dom[dom]) < eval_tgt_quota[dom]
            need_eb = len(eval_brd_by_dom[dom]) < eval_brd_quota[dom]
            if need_dev or need_et or need_eb:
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
                    if len(dev_by_dom[dom]) < dev_quota[dom]:
                        dev_by_dom[dom].append(blk)
                    elif len(eval_tgt_by_dom[dom]) < eval_tgt_quota[dom]:
                        eval_tgt_by_dom[dom].append(blk)
                    elif len(eval_brd_by_dom[dom]) < eval_brd_quota[dom]:
                        eval_brd_by_dom[dom].append(blk)
                if eval_dev_done():
                    eval_frozen = True
                    eval_buf.clear()
                    print(
                        f"  [phase1] All dev+eval frozen at doc {docs_seen:,} ({time.time()-t0:.1f}s), "
                        f"{len(eval_dev_grams):,} 13-grams indexed",
                        flush=True,
                    )
                continue

        # Phase 2: fill 1.5M decontaminated training pool
        if train_counts[dom] < args.chunks_per_domain:
            if eval_dev_grams and (extract_13grams(text[:16384]) & eval_dev_grams):
                decontam_dropped += 1
                continue
            buf = train_buf[dom]
            buf.extend(ids[: args.seq_len * 10])
            buf.append(eos_id)
            while len(buf) >= args.seq_len and train_counts[dom] < args.chunks_per_domain:
                train_tokens[write_ptr] = buf[: args.seq_len]
                train_domain[write_ptr] = dom_id
                del buf[: args.seq_len]
                write_ptr += 1
                train_counts[dom] += 1

        if docs_seen % 100000 == 0:
            min_d = min(DOMAINS, key=lambda d: train_counts[d])
            print(
                f"  docs={docs_seen:,} train_chunks={write_ptr:,}/{total_train:,} "
                f"({time.time()-t0:.1f}s) min={min_d}:{train_counts[min_d]:,}",
                flush=True,
            )
        if all_done():
            break

    assert write_ptr == total_train, f"Expected {total_train} chunks, got {write_ptr}"
    np.save(args.out_dir / "train_tokens.npy", train_tokens)
    np.save(args.out_dir / "train_domain.npy", train_domain)

    # Save per-target dev, eval_target, eval_broad
    for tname, tdoms in TARGETS.items():
        bdoms = [d for d in DOMAINS if d not in tdoms]
        d_toks = np.stack([b for d in tdoms for b in dev_by_dom[d]], axis=0)
        d_doms = np.array([DOMAIN_TO_ID[d] for d in tdoms for _ in dev_by_dom[d]], dtype=np.int16)
        et_toks = np.stack([b for d in tdoms for b in eval_tgt_by_dom[d]], axis=0)
        et_doms = np.array([DOMAIN_TO_ID[d] for d in tdoms for _ in eval_tgt_by_dom[d]], dtype=np.int16)
        eb_toks = np.stack([b for d in bdoms for b in eval_brd_by_dom[d]], axis=0)
        eb_doms = np.array([DOMAIN_TO_ID[d] for d in bdoms for _ in eval_brd_by_dom[d]], dtype=np.int16)
        np.savez_compressed(args.out_dir / f"{tname}_dev.npz", tokens=d_toks, domain=d_doms)
        np.savez_compressed(args.out_dir / f"{tname}_eval_target.npz", tokens=et_toks, domain=et_doms)
        np.savez_compressed(args.out_dir / f"{tname}_eval_broad.npz", tokens=eb_toks, domain=eb_doms)

    manifest = {
        "dataset": "monology/pile-uncopyrighted",
        "tokenizer": "gpt2",
        "vocab_size": vocab_size,
        "seq_len": args.seq_len,
        "domains": DOMAIN_TO_ID,
        "targets": TARGETS,
        "n_train_chunks": int(total_train),
        "n_train_tokens": int(total_train * args.seq_len),
        "train_counts_by_domain": {d: int(train_counts[d]) for d in DOMAINS},
        "docs_seen": int(docs_seen),
        "dedup_dropped": int(dedup_dropped),
        "decontam_13gram_dropped": int(decontam_dropped),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out_dir / "pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Exp21 pool] Done: {total_train:,} chunks ({manifest['n_train_tokens']/1e6:.1f}M tok) in {manifest['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
