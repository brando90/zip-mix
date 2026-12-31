#!/usr/bin/env python3
"""Construct strictly decontaminated code_qa (Github + StackExchange) dev/eval splits for Exp 21.

Reuses the frozen 1.5M-chunk training pool (train_tokens.npy, train_domain.npy) without
modifying a single training chunk:
  1. code_qa_eval_broad.npz: screen all 2,048 broad candidates from the two
     earlier splits against training and Code development. Save the unfiltered
     file separately. --reuse-frozen-code checks and reuses the original
     development, target, broad and score files in a fresh staging directory.
  2. code_qa_dev.npz (64 blocks: 32 Github + 32 StackExchange) and
     code_qa_eval_target.npz (1,024 blocks: 512 Github + 512 StackExchange):
     streamed from untouched tail shards (29, 28, ...) of monology/pile-uncopyrighted with
     document-disjoint packing (zero cross-document buffer bleed), exhaustively checked across
     all 1,500,000 training chunks for exact-row AND 13-gram overlap. Both domains' dev sets
     are frozen FIRST to form a global union dev_grams set before ANY eval_target block is
     accepted, asserting zero train/dev/eval 13-gram intersection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
import urllib.request

import numpy as np
from transformers import AutoTokenizer

from prepare_pool import DOMAINS, DOMAIN_TO_ID, extract_13grams

CODE_DOMAINS = ["Github", "StackExchange"]
RESULTS = Path(__file__).with_name("results")
AUDIT_VERSION = "code_train_and_dev_exact_13gram_v2"

_WORKER_GRAM_TO_CANDS: dict[bytes, tuple[int, ...]] = {}
_WORKER_EXACT_TO_CANDS: dict[bytes, tuple[int, ...]] = {}
_WORKER_TOK = None


def _init_decontam_worker(
    gram_to_cands: dict[bytes, tuple[int, ...]],
    exact_to_cands: dict[bytes, tuple[int, ...]],
) -> None:
    global _WORKER_GRAM_TO_CANDS, _WORKER_EXACT_TO_CANDS, _WORKER_TOK
    _WORKER_GRAM_TO_CANDS = gram_to_cands
    _WORKER_EXACT_TO_CANDS = exact_to_cands
    _WORKER_TOK = AutoTokenizer.from_pretrained("gpt2")


def _scan_train_slice(args: tuple[str, int, int]) -> tuple[set[int], set[int]]:
    """Scan train_tokens[start:end] for exact-row and 13-gram hits against candidates."""
    tok_path, start, end = args
    arr = np.load(tok_path, mmap_mode="r")
    exact_hits: set[int] = set()
    gram_hits: set[int] = set()
    g2c = _WORKER_GRAM_TO_CANDS
    e2c = _WORKER_EXACT_TO_CANDS
    tok = _WORKER_TOK
    for i in range(start, end):
        row = arr[i]
        eh = hashlib.blake2b(row.tobytes(), digest_size=12).digest()
        if eh in e2c:
            exact_hits.update(e2c[eh])
        txt = tok.decode(row.tolist())
        for g in extract_13grams(txt):
            if g in g2c:
                gram_hits.update(g2c[g])
    return exact_hits, gram_hits


def find_contaminated_candidates(
    cand_blocks: list[np.ndarray],
    train_tokens_path: Path,
    workers: int = 1,
) -> tuple[set[int], set[int]]:
    """Return (exact_hit_cand_indices, gram13_hit_cand_indices) against all rows in train_tokens_path."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    gram_map: dict[bytes, list[int]] = defaultdict(list)
    exact_map: dict[bytes, list[int]] = defaultdict(list)
    for idx, blk in enumerate(cand_blocks):
        eh = hashlib.blake2b(np.asarray(blk, dtype=np.uint16).tobytes(), digest_size=12).digest()
        exact_map[eh].append(idx)
        txt = tok.decode(blk.tolist())
        for g in extract_13grams(txt):
            gram_map[g].append(idx)

    gram_to_cands = {k: tuple(v) for k, v in gram_map.items()}
    exact_to_cands = {k: tuple(v) for k, v in exact_map.items()}

    n_train = len(np.load(train_tokens_path, mmap_mode="r"))
    slice_sz = max(1, (n_train + max(1, workers * 4) - 1) // max(1, workers * 4))
    tasks = [
        (str(train_tokens_path), s, min(n_train, s + slice_sz))
        for s in range(0, n_train, slice_sz)
    ]

    exact_hits: set[int] = set()
    gram_hits: set[int] = set()
    if workers <= 1:
        _init_decontam_worker(gram_to_cands, exact_to_cands)
        for t in tasks:
            eh, gh = _scan_train_slice(t)
            exact_hits.update(eh)
            gram_hits.update(gh)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_decontam_worker,
            initargs=(gram_to_cands, exact_to_cands),
        ) as ex:
            for eh, gh in ex.map(_scan_train_slice, tasks):
                exact_hits.update(eh)
                gram_hits.update(gh)
    return exact_hits, gram_hits


def select_globally_disjoint_dev_eval(
    cand_blocks: list[np.ndarray],
    cand_doms: list[str],
    cand_doc_ids: list[int],
    bad_indices: set[int],
    domains: list[str],
    need_dev_per_dom: int,
    need_eval_per_dom: int,
    decode_fn,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]], int]:
    """Two-pass selection: freeze ALL domains' dev blocks FIRST, then select eval_target globally
    disjoint by BOTH doc_id and 13-gram overlap across ALL domains."""
    dev_sel: dict[str, list[np.ndarray]] = {d: [] for d in domains}
    eval_sel: dict[str, list[np.ndarray]] = {d: [] for d in domains}
    dev_grams: set[bytes] = set()
    dev_doc_ids: set[int] = set()
    dev_rows: set[bytes] = set()
    used_indices: set[int] = set()

    # Pass 1: freeze dev across EVERY domain first
    for idx, (blk, d, doc_id) in enumerate(zip(cand_blocks, cand_doms, cand_doc_ids)):
        if idx in bad_indices or len(dev_sel[d]) >= need_dev_per_dom:
            continue
        dev_sel[d].append(blk)
        dev_doc_ids.add(doc_id)
        dev_rows.add(blk.tobytes())
        used_indices.add(idx)
        dev_grams.update(extract_13grams(decode_fn(blk)))

    for d in domains:
        assert len(dev_sel[d]) == need_dev_per_dom, f"{d}: got {len(dev_sel[d])} dev blocks, need {need_dev_per_dom}"

    # Pass 2: select eval_target disjoint from ALL domains' dev_doc_ids and dev_grams
    dev_eval_dropped = 0
    eval_grams: set[bytes] = set()
    eval_doc_ids: set[int] = set()
    for idx, (blk, d, doc_id) in enumerate(zip(cand_blocks, cand_doms, cand_doc_ids)):
        if idx in bad_indices or idx in used_indices or len(eval_sel[d]) >= need_eval_per_dom:
            continue
        if doc_id in dev_doc_ids or blk.tobytes() in dev_rows:
            dev_eval_dropped += 1
            continue
        g = extract_13grams(decode_fn(blk))
        if g & dev_grams:
            dev_eval_dropped += 1
            continue
        eval_sel[d].append(blk)
        eval_doc_ids.add(doc_id)
        eval_grams.update(g)

    for d in domains:
        assert len(eval_sel[d]) == need_eval_per_dom, f"{d}: got {len(eval_sel[d])} eval blocks, need {need_eval_per_dom}"
    assert not (dev_grams & eval_grams), "Dev/eval 13-gram overlap detected after two-pass filter!"
    assert not (dev_doc_ids & eval_doc_ids), "Dev/eval doc_id overlap detected!"
    return dev_sel, eval_sel, dev_eval_dropped


def stream_tail_pile_shards(shard_ids: list[int]):
    """Stream explicit tail shards of monology/pile-uncopyrighted via HTTPS + zstd."""
    try:
        import zstandard as zstd  # type: ignore
    except Exception:
        zstd = None

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    for idx in shard_ids:
        url = f"https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/train/{idx:02d}.jsonl.zst"
        print(f"  [code_qa tail stream] opening shard {idx:02d}: {url}", flush=True)
        if zstd is not None:
            headers = {"User-Agent": "zip-mix-exp21-code"}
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
            cmd = f"curl -fsSL {auth_flag} -A 'zip-mix-exp21-code' '{url}' | zstd -dc"
            proc = subprocess.Popen(
                ["bash", "-o", "pipefail", "-c", cmd],
                stdout=subprocess.PIPE,
                text=True,
                errors="ignore",
            )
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dev_hits(rows, dev, decode) -> set[int]:
    """Return exact or normalized 13-word overlaps across all development domains."""
    grams = set()
    exact = set()
    for row in dev:
        exact.add(row.tobytes())
        grams.update(extract_13grams(decode(row.tolist())))
    return {
        i for i, row in enumerate(rows)
        if row.tobytes() in exact or extract_13grams(decode(row.tolist())) & grams
    }


def verify_frozen_scores(scores: dict[str, np.ndarray]) -> None:
    expected = json.loads((RESULTS / "code_qa_score_manifest.json").read_text())["sha256"]
    actual = {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in scores.items()}
    if actual != expected:
        raise ValueError("Code scores differ from frozen score manifest")


def finish_split(pool: Path, dev, target, broad, broad_domains, train_hits, tok, metadata, t0):
    exact, grams = train_hits
    overlap_dev = dev_hits(broad, dev, tok.decode)
    excluded = exact | grams | overlap_dev
    keep = np.array([i not in excluded for i in range(len(broad))], dtype=bool)
    if not keep.any() or dev_hits(target, dev, tok.decode):
        raise ValueError("Empty broad split or target leakage into Code development")
    p_eb = pool / "code_qa_eval_broad.npz"
    raw = pool / "code_qa_eval_broad_unfiltered2048.npz"
    if p_eb.exists():
        # Copy instead of modifying the staged input or a symlink's destination.
        shutil.copyfile(p_eb, raw)
    else:
        np.savez_compressed(raw, tokens=broad, domain=broad_domains)
    tmp = pool / "code_qa_eval_broad.filtered.npz"
    np.savez_compressed(tmp, tokens=broad[keep], domain=broad_domains[keep])
    tmp.replace(p_eb)
    files = ("train_tokens.npy", "train_domain.npy", "code_qa_dev.npz",
             "code_qa_eval_target.npz", p_eb.name, raw.name)
    manifest = {
        **metadata,
        "target": "code_qa", "domains": CODE_DOMAINS, "audit_version": AUDIT_VERSION,
        "n_dev_blocks": len(dev), "n_eval_target_blocks": len(target),
        "n_eval_broad_unfiltered_blocks": len(broad), "n_eval_broad_blocks": int(keep.sum()),
        "eval_broad_dropped_overlap_blocks": len(excluded),
        "eval_broad_train_exact": len(exact), "eval_broad_train_gram13": len(grams),
        "eval_broad_dev_overlap": len(overlap_dev),
        "eval_broad_excluded_indices": sorted(excluded),
        "train_pool_scanned_chunks": len(np.load(pool / "train_tokens.npy", mmap_mode="r")),
        "sha256": {name: sha256_file(pool / name) for name in files},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (pool / "code_qa_split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Exp21 Code] Kept {keep.sum()}/{len(broad)} broad blocks in {manifest['elapsed_sec']}s", flush=True)


def reuse_frozen_code(pool: Path, workers: int, tok, t0):
    original = json.loads((RESULTS / "code_qa_split_manifest.json").read_text())
    for name, digest in original["sha256"].items():
        if sha256_file(pool / name) != digest:
            raise ValueError(f"Not the frozen Code split: {name}")
    with np.load(pool / "code_qa_scores.npz", allow_pickle=False) as scores:
        verify_frozen_scores(dict(scores))
    with np.load(pool / "code_qa_dev.npz", allow_pickle=False) as data:
        dev = data["tokens"]
    with np.load(pool / "code_qa_eval_target.npz", allow_pickle=False) as data:
        target = data["tokens"]
    with np.load(pool / "code_qa_eval_broad.npz", allow_pickle=False) as data:
        broad, domains = data["tokens"], data["domain"]
    start = len(dev) + len(target)
    exact, grams = find_contaminated_candidates(
        [*dev, *target, *broad], pool / "train_tokens.npy", workers=workers
    )
    if any(i < start for i in exact | grams):
        raise ValueError("Frozen Code dev or target overlaps the supplied training pool")
    hits = ({i - start for i in exact}, {i - start for i in grams})
    finish_split(pool, dev, target, broad, domains, hits, tok,
                 {"source_shards": original["source_shards"], "reused_frozen_code": True}, t0)


def verify_code_pool(pool: Path, scores: dict[str, np.ndarray]) -> str:
    """Bind the Code training run to the audited split and historical scores."""
    raw = (pool / "code_qa_split_manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("audit_version") != AUDIT_VERSION
            or manifest.get("train_pool_scanned_chunks") != 1500000
            or manifest.get("n_dev_blocks") != 64 or manifest.get("n_eval_target_blocks") != 1024
            or manifest.get("n_eval_broad_unfiltered_blocks") != 2048
            or not 0 < manifest.get("n_eval_broad_blocks", 0) <= 1967):
        raise ValueError("Run the strict Code split audit before training")
    original = json.loads((RESULTS / "code_qa_split_manifest.json").read_text())["sha256"]
    for name in ("train_tokens.npy", "train_domain.npy", "code_qa_dev.npz", "code_qa_eval_target.npz",
                 "code_qa_eval_broad.npz", "code_qa_eval_broad_unfiltered2048.npz"):
        digest = sha256_file(pool / name)
        if manifest["sha256"].get(name) != digest:
            raise ValueError(f"Code pool SHA-256 mismatch on {name}")
        frozen_name = name.replace("_unfiltered2048", "")
        if name != "code_qa_eval_broad.npz" and frozen_name in original and original[frozen_name] != digest:
            raise ValueError(f"Different frozen Code input: {name}")
    verify_frozen_scores(scores)
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--dev-target-blocks", type=int, default=64)
    ap.add_argument("--eval-target-blocks", type=int, default=1024)
    ap.add_argument("--cand-per-domain", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    ap.add_argument("--reuse-frozen-code", action="store_true",
                    help="Audit staged copies of the historical Code splits without new data or scoring")
    args = ap.parse_args()

    t0 = time.time()
    if any((args.pool_dir / name).exists() for name in (
        "code_qa_split_manifest.json", "code_qa_eval_broad_unfiltered2048.npz",
        "code_qa_eval_broad.filtered.npz",
    )):
        raise FileExistsError("Stage the inputs in a fresh directory to preserve prior Code splits")
    train = np.load(args.pool_dir / "train_tokens.npy", mmap_mode="r")
    domains = np.load(args.pool_dir / "train_domain.npy", mmap_mode="r")
    if (train.shape != (1500000, 512) or train.dtype != np.uint16
            or domains.shape != (1500000,) or not np.array_equal(np.bincount(domains), [150000] * 10)):
        raise ValueError("Expected the full Experiment 21 training pool")
    tok = AutoTokenizer.from_pretrained("gpt2")
    assert tok.vocab_size == 50257
    if args.reuse_frozen_code:
        reuse_frozen_code(args.pool_dir, args.workers, tok, t0)
        return
    if any((args.pool_dir / f"code_qa_{key}.npz").exists() for key in ("dev", "eval_target", "eval_broad", "scores")):
        raise FileExistsError("Use --reuse-frozen-code with staged inputs or prepare in a fresh directory")

    # 1. Assemble code_qa_eval_broad.npz (2,048 blocks = 256 per each of 8 non-code domains)
    code_ids = {DOMAIN_TO_ID[d] for d in CODE_DOMAINS}
    broad_by_dom: dict[int, np.ndarray] = {}
    for src_name in ["pubmed_eval_broad.npz", "legal_patent_eval_broad.npz"]:
        with np.load(args.pool_dir / src_name, allow_pickle=False) as d:
            t_arr, d_arr = d["tokens"], d["domain"]
            for dom_id in np.unique(d_arr):
                dom_id_int = int(dom_id)
                if dom_id_int in code_ids or dom_id_int in broad_by_dom:
                    continue
                broad_by_dom[dom_id_int] = t_arr[d_arr == dom_id]

    non_code_ids = [DOMAIN_TO_ID[d] for d in DOMAINS if d not in CODE_DOMAINS]
    assert sorted(broad_by_dom.keys()) == sorted(non_code_ids), f"Missing broad domains: {broad_by_dom.keys()}"
    eb_toks = np.concatenate([broad_by_dom[i] for i in non_code_ids], axis=0)
    eb_doms = np.concatenate([np.full(len(broad_by_dom[i]), i, dtype=np.int16) for i in non_code_ids], axis=0)
    assert eb_toks.shape == (2048, args.seq_len), f"Unexpected eval_broad shape {eb_toks.shape}"

    # 2. Stream untouched tail shards (29 down to 10) using document-disjoint single-doc chunks (zero buffer bleed)
    cand_by_dom: dict[str, list[tuple[np.ndarray, int]]] = {d: [] for d in CODE_DOMAINS}
    seen_hashes: set[bytes] = set()
    docs_seen = 0

    for ex in stream_tail_pile_shards(list(range(29, 9, -1))):
        docs_seen += 1
        meta = ex.get("meta") or {}
        dom = meta.get("pile_set_name", "")
        if dom not in cand_by_dom or len(cand_by_dom[dom]) >= args.cand_per_domain:
            continue
        text = ex.get("text", "")
        if len(text) < 200:
            continue
        h = hashlib.blake2b(text[:2048].encode("utf-8", errors="ignore"), digest_size=12).digest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < args.seq_len:
            continue
        # Emit up to 1 standalone 512-token block per document (100% document-disjoint, zero cross-doc bleed)
        blk = np.array(ids[: args.seq_len], dtype=np.uint16)
        cand_by_dom[dom].append((blk, docs_seen))
        if all(len(cand_by_dom[d]) >= args.cand_per_domain for d in CODE_DOMAINS):
            break

    all_cands: list[np.ndarray] = []
    all_doms: list[str] = []
    all_doc_ids: list[int] = []
    for d in CODE_DOMAINS:
        assert len(cand_by_dom[d]) >= (args.dev_target_blocks + args.eval_target_blocks) // 2
        for blk, did in cand_by_dom[d]:
            all_cands.append(blk)
            all_doms.append(d)
            all_doc_ids.append(did)
    print(
        f"[Exp21 code_qa] Collected {len(all_cands)} standalone-doc candidates ({docs_seen:,} docs, {time.time()-t0:.1f}s). "
        f"Scanning ALL 1.5M train chunks with workers={args.workers}...",
        flush=True,
    )

    # 3. Exhaustive exact + 13-gram decontamination against all 1.5M train chunks
    exact_hits, gram_hits = find_contaminated_candidates(
        all_cands, args.pool_dir / "train_tokens.npy", workers=args.workers
    )
    bad = exact_hits | gram_hits
    print(
        f"[Exp21 code_qa] Train-pool scan done ({time.time()-t0:.1f}s): "
        f"exact_hits={len(exact_hits)}, gram13_hits={len(gram_hits)}, union_dropped={len(bad)}/{len(all_cands)}",
        flush=True,
    )

    # 4. Two-pass global dev-first selection across BOTH domains
    need_dev = args.dev_target_blocks // 2
    need_eval = args.eval_target_blocks // 2
    dev_sel, eval_sel, dev_eval_dropped = select_globally_disjoint_dev_eval(
        all_cands,
        all_doms,
        all_doc_ids,
        bad,
        CODE_DOMAINS,
        need_dev_per_dom=need_dev,
        need_eval_per_dom=need_eval,
        decode_fn=lambda b: tok.decode(b.tolist()),
    )

    d_toks = np.stack([b for d in CODE_DOMAINS for b in dev_sel[d]], axis=0)
    d_doms = np.array([DOMAIN_TO_ID[d] for d in CODE_DOMAINS for _ in dev_sel[d]], dtype=np.int16)
    et_toks = np.stack([b for d in CODE_DOMAINS for b in eval_sel[d]], axis=0)
    et_doms = np.array([DOMAIN_TO_ID[d] for d in CODE_DOMAINS for _ in eval_sel[d]], dtype=np.int16)

    # 5. The original two-target broad splits were never fully decontaminated.
    broad_hits = find_contaminated_candidates(list(eb_toks), args.pool_dir / "train_tokens.npy", workers=args.workers)
    np.savez_compressed(args.pool_dir / "code_qa_dev.npz", tokens=d_toks, domain=d_doms)
    np.savez_compressed(args.pool_dir / "code_qa_eval_target.npz", tokens=et_toks, domain=et_doms)
    finish_split(args.pool_dir, d_toks, et_toks, eb_toks, eb_doms, broad_hits, tok, {
        "source_shards": "tail shards 29..10 (standalone-doc blocks, zero buffer bleed)",
        "candidates_collected": len(all_cands), "reused_frozen_code": False,
        "exact_train_hits_dropped": len(exact_hits),
        "gram13_train_hits_dropped": len(gram_hits),
        "dev_vs_eval_gram13_or_doc_dropped": dev_eval_dropped,
    }, t0)


if __name__ == "__main__":
    main()
