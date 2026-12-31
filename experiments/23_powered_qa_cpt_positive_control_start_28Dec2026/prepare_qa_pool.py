#!/usr/bin/env python3
"""Prepare globally decontaminated native Qwen2.5 512-token Bio-QA pool & scores for Experiment 23.

Sources:
  - subdom 0: openlifescienceai/medmcqa (train split)
  - subdom 1: qiaojin/PubMedQA (pqa_artificial split)

Strict global decontamination guarantees:
  1. Benchmark index covers ALL 5,261 held-out benchmark items (PubMedQA pqa_labeled,
     MedMCQA validation, MMLU-Biomedical, ARC-Challenge test, HellaSwag validation) with
     no minimum question length cutoff >= 15 (keeps normalized questions >= 3 chars) AND
     indexes 13-grams on question-only text, full prompt+choices, AND contexts so template
     differences ("Options: (A)..." vs "Answer:") never bypass decontamination.
  2. Dev (32+32) and eval_target (512+512) are built from strictly document-disjoint slices
     in SEPARATE token buffers (zero cross-boundary document bleed).
  3. Cross-source decontamination: ALL training docs from BOTH MedMCQA and PubMedQA are
     filtered against the GLOBAL union of benchmark 13-grams + both sources' dev/eval holdout
     13-grams, and eval_target docs are filtered against global dev_grams.
  4. Broad-pool audit: filters reused Exp 22 broad_tokens.npy (--broad-pool-dir) against the
     same global benchmark and holdout index. Filters eval_broad.npy against benchmarks,
     holdouts and retained train rows. Binds both index arrays and all inputs to the manifest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time

from datasets import load_dataset
import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

E20_DIR = Path(__file__).resolve().parents[1] / "20_continual_pretraining_downstream_start_25Dec2026"
E21_DIR = Path(__file__).resolve().parents[1] / "21_stratified_collisionfree_125m_start_26Dec2026"


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


eval_ds = _load_mod("_exp20_eval_ds", E20_DIR / "eval_downstream.py")
e21_prep = _load_mod("_exp21_prep_mod", E21_DIR / "prepare_pool.py")
st = _load_mod("_exp21_score_target", E21_DIR / "score_target.py")


def norm_text(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.casefold()))


def extract_ngrams(text: str, n: int = 8) -> set[bytes]:
    words = re.findall(r"\w+", text.casefold())
    if len(words) < n:
        return set()
    return {hashlib.blake2b(" ".join(words[i : i + n]).encode("utf-8"), digest_size=8).digest() for i in range(len(words) - n + 1)}


def build_benchmark_decontam_index(benches: dict[str, list[dict]]) -> tuple[set[str], set[bytes]]:
    """Build exact normalized question/prompt set (no >=15 char drop) AND template-invariant 8/13-gram set."""
    exact_norm: set[str] = set()
    grams: set[bytes] = set()
    for items in benches.values():
        for it in items:
            prompt = it["prompt"]
            choices_txt = " ".join(it["choices"])
            grams.update(e21_prep.extract_13grams(prompt))
            grams.update(e21_prep.extract_13grams(prompt + " " + choices_txt))
            # HellaSwag prompts have no question label. Treat the full context
            # as the question, as in the Experiment 24 benchmark audit.
            qpart = prompt
            if "Question:" in prompt:
                qpart = prompt.split("Question:", 1)[1].split("\nAnswer:", 1)[0]
                if "Abstract:" in prompt:
                    ctx_part = prompt.split("Abstract:", 1)[1].split("\nQuestion:", 1)[0]
                    grams.update(e21_prep.extract_13grams(ctx_part))
            nq = norm_text(qpart)
            if len(nq) >= 3:
                exact_norm.add(nq)
            for text in (qpart, qpart + " " + choices_txt):
                grams.update(e21_prep.extract_13grams(text))
                grams.update(extract_ngrams(text, 8))
            np_full = norm_text(prompt)
            if len(np_full) >= 3:
                exact_norm.add(np_full)
    return exact_norm, grams


def build_short_question_index(exact_norm: set[str]) -> dict[int, set[tuple[str, ...]]]:
    """Build contiguous word-tuple lookup for short (<8-word, >=3-char) benchmark questions."""
    by_len: dict[int, set[tuple[str, ...]]] = {}
    for q in exact_norm:
        words = q.split()
        if 1 <= len(words) < 8 and len(q) >= 3:
            by_len.setdefault(len(words), set()).add(tuple(words))
    return by_len


def is_chunk_text_contaminated(
    text: str,
    exact_norm: set[str],
    forbidden_grams: set[bytes],
    short_q_by_len: dict[int, set[tuple[str, ...]]] | None = None,
    *,
    grams13: set[bytes] | None = None,
) -> bool:
    """Strict chunk-level decontamination predicate: 13-grams, 8-grams, AND contiguous short (<8-word) questions."""
    if short_q_by_len is None:
        short_q_by_len = build_short_question_index(exact_norm)
    if forbidden_grams:
        if grams13 is None:
            grams13 = e21_prep.extract_13grams(text)
        if grams13 & forbidden_grams or extract_ngrams(text, 8) & forbidden_grams:
            return True
    words = re.findall(r"\w+", text.casefold())
    if words and short_q_by_len:
        for klen, qset in short_q_by_len.items():
            if len(words) >= klen:
                for i in range(len(words) - klen + 1):
                    if tuple(words[i : i + klen]) in qset:
                        return True
    return False


def is_contaminated(
    question: str,
    full_text: str,
    exact_norm: set[str],
    eval_grams: set[bytes],
    choices_text: str = "",
    short_q_by_len: dict[int, set[tuple[str, ...]]] | None = None,
) -> bool:
    nq = norm_text(question)
    if nq and nq in exact_norm:
        return True
    if is_chunk_text_contaminated(full_text, exact_norm, eval_grams, short_q_by_len):
        return True
    if eval_grams:
        if extract_ngrams(question, 8) & eval_grams:
            return True
        if choices_text:
            qc = question + " " + choices_text
            if (e21_prep.extract_13grams(qc) & eval_grams) or (extract_ngrams(qc, 8) & eval_grams):
                return True
    return False


def format_medmcqa(ex: dict) -> tuple[str, str, str]:
    q = (ex.get("question") or "").strip()
    opts = [ex.get("opa") or "", ex.get("opb") or "", ex.get("opc") or "", ex.get("opd") or ""]
    cop = int(ex.get("cop", 0))
    ans = opts[cop] if 0 <= cop < 4 else opts[0]
    exp = (ex.get("exp") or "").strip()
    lines = [
        f"Question: {q}",
        f"Options: (A) {opts[0]} (B) {opts[1]} (C) {opts[2]} (D) {opts[3]}",
        f"Answer: {ans}",
    ]
    if exp:
        lines.append(f"Explanation: {exp[:1200]}")
    return q, "\n".join(lines), " ".join(opts)


def format_pubmedqa_art(ex: dict) -> tuple[str, str, str]:
    q = (ex.get("question") or "").strip()
    ctxs = (ex.get("context") or {}).get("contexts") or []
    ctx = " ".join(ctxs)[:1200]
    dec = (ex.get("final_decision") or "").strip()
    long_ans = (ex.get("long_answer") or "").strip()
    txt = f"Abstract: {ctx}\nQuestion: {q}\nAnswer: {dec}\nExplanation: {long_ans[:800]}"
    return q, txt, ""


def pack_texts_to_qwen(
    texts: list[str], qwen_tok, seq_len: int = 512, max_chunks: int | None = None
) -> np.ndarray:
    eos = qwen_tok.eos_token_id
    buf: list[int] = []
    out: list[list[int]] = []
    batch = 2000
    for start in range(0, len(texts), batch):
        enc = qwen_tok(texts[start : start + batch], add_special_tokens=False)["input_ids"]
        for ids in enc:
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= seq_len:
                out.append(buf[:seq_len])
                del buf[:seq_len]
                if max_chunks is not None and len(out) >= max_chunks:
                    return np.asarray(out, dtype=np.int32)
    return np.asarray(out, dtype=np.int32)


def pack_disjoint_slice(
    texts: list[str], start_idx: int, qwen_tok, seq_len: int, need_blocks: int,
    *, reject_block=None,
) -> tuple[np.ndarray, int, set[bytes]]:
    """Pack exactly need_blocks from texts[start_idx:] in an isolated buffer, returning
    (blocks, next_doc_idx, doc_13grams) with ZERO cross-split document bleed."""
    eos = qwen_tok.eos_token_id
    buf: list[int] = []
    blocks: list[list[int]] = []
    grams: set[bytes] = set()
    idx = start_idx
    while idx < len(texts) and len(blocks) < need_blocks:
        t_cur = texts[idx]
        idx += 1
        grams.update(e21_prep.extract_13grams(t_cur))
        ids = qwen_tok.encode(t_cur, add_special_tokens=False)
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= seq_len and len(blocks) < need_blocks:
            block = buf[:seq_len]
            del buf[:seq_len]
            text = qwen_tok.decode(block)
            if reject_block is not None and reject_block(text):
                continue
            grams.update(e21_prep.extract_13grams(text))
            blocks.append(block)
    if len(blocks) != need_blocks:
        raise ValueError(f"Only built {len(blocks)}/{need_blocks} clean blocks")
    return np.asarray(blocks, dtype=np.int32), idx, grams


BENCHMARK_COUNTS = {
    "pubmedqa": 1000, "medmcqa": 1000, "mmlu_biomedical": 1089,
    "arc_challenge": 1172, "hellaswag": 1000,
}
QA_INPUTS = (
    "bioqa_tokens.npy", "bioqa_subdom.npy", "dev_tokens.npy", "eval_target.npy",
    "bioqa_scores.npz", "clean_broad_indices.npy", "clean_eval_broad_indices.npy",
)
BROAD_INPUTS = ("broad_tokens.npy", "eval_broad.npy")
AUDIT_VERSION = "packed_13gram_8gram_short_question_v2"


def benchmark_digest(benches: dict[str, list[dict]]) -> str:
    counts = {key: len(items) for key, items in benches.items()}
    if counts != BENCHMARK_COUNTS:
        raise ValueError(f"Expected all five registered benchmarks, got {counts}")
    return hashlib.sha256(json.dumps(benches, sort_keys=True).encode()).hexdigest()


def input_digests(qa_dir: Path, broad_dir: Path) -> dict[str, str]:
    digests = {}
    for directory, names in ((qa_dir, QA_INPUTS), (broad_dir, BROAD_INPUTS)):
        for name in names:
            h = hashlib.sha256()
            with (directory / name).open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    h.update(block)
            digests[name] = h.hexdigest()
    return digests


def _scan_packed_slice(task, context):
    pools, decode, exact_norm, forbidden, short, holdout, eval_exact, eval_grams = context
    name, start, stop = task
    bad = np.zeros(stop - start, dtype=bool)
    hits: set[int] = set()
    for offset, row in enumerate(pools[name][start:stop]):
        text = decode(row.tolist())
        grams = e21_prep.extract_13grams(text)
        key = row.tobytes()
        if key in holdout or is_chunk_text_contaminated(
            text, exact_norm, forbidden, short, grams13=grams
        ):
            bad[offset] = True
            continue
        hits.update(eval_exact.get(key, ()))
        for gram in grams:
            if gram in eval_grams:
                hits.update(eval_grams[gram])
    return name, start, stop, bad, hits


def _init_packed_worker(context):
    # The read-only arrays, tokenizer and reverse index are inherited on fork.
    global _PACKED_CONTEXT
    _PACKED_CONTEXT = context


def _forked_scan(task):
    return _scan_packed_slice(task, _PACKED_CONTEXT)


def _scan_packed(tasks, context, workers):
    if (workers <= 1 or not sys.platform.startswith("linux")
            or "fork" not in mp.get_all_start_methods() or mp.current_process().daemon):
        for task in tasks:
            yield _scan_packed_slice(task, context)
        return
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks), 16), mp_context=mp.get_context("fork"),
        initializer=_init_packed_worker, initargs=(context,),
    ) as executor:
        yield from executor.map(_forked_scan, tasks)


def audit_packed_pools(
    train_pools: dict[str, np.ndarray], eval_broad: np.ndarray,
    decode, exact_norm: set[str], forbidden_grams: set[bytes],
    holdout_rows: np.ndarray, *, workers: int = 1,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """Screen each row once. Index the smaller broad evaluation set to bound memory.

    Benchmark or development/target hits drop training rows. Training hits
    drop broad evaluation rows, never the reverse. Use exact rows too in
    case a block has fewer than thirteen words.
    """
    short = build_short_question_index(exact_norm)
    holdout_exact = {row.tobytes() for row in holdout_rows}
    eval_exact: dict[bytes, list[int]] = {}
    eval_grams: dict[bytes, list[int]] = {}
    eval_bad = np.zeros(len(eval_broad), dtype=bool)
    for i, row in enumerate(eval_broad):
        text = decode(row.tolist())
        grams = e21_prep.extract_13grams(text)
        if row.tobytes() in holdout_exact or is_chunk_text_contaminated(
            text, exact_norm, forbidden_grams, short, grams13=grams
        ):
            eval_bad[i] = True
            continue
        eval_exact.setdefault(row.tobytes(), []).append(i)
        for gram in grams:
            eval_grams.setdefault(gram, []).append(i)
    audit = {"eval_broad_dropped_benchmark_or_holdout": int(eval_bad.sum())}
    context = (train_pools, decode, exact_norm, forbidden_grams, short, holdout_exact, eval_exact, eval_grams)
    masks = {name: np.zeros(len(pool), dtype=bool) for name, pool in train_pools.items()}
    tasks = [
        (name, start, min(start + 1024, len(pool)))
        for name, pool in train_pools.items() for start in range(0, len(pool), 1024)
    ]
    for name, start, stop, rejected, hits in _scan_packed(tasks, context, workers):
        masks[name][start:stop] = rejected
        if hits:
            eval_bad[list(hits)] = True
    clean = {}
    for name, bad in masks.items():
        clean[name] = np.flatnonzero(~bad)
        audit[name] = {"scanned": len(bad), "dropped": int(bad.sum()), "retained": len(clean[name])}
    eval_indices = np.flatnonzero(~eval_bad)
    audit["eval_broad_dropped_train"] = int(eval_bad.sum()) - audit["eval_broad_dropped_benchmark_or_holdout"]
    if not len(eval_indices) or any(not len(idx) for idx in clean.values()):
        raise ValueError("A packed pool is empty after decontamination")
    return clean, eval_indices, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--broad-pool-dir", type=Path, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-chunks-per-subdom", type=int, default=65000)
    ap.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any((args.out_dir / name).exists() for name in (*QA_INPUTS, "qa_pool_manifest.json")):
        raise FileExistsError("Use a new output directory. Existing pool files must stay frozen")
    # Rust tokenizer threading must be off before the first encode and any fork.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    qwen_vocab = len(qwen_tok)

    print("[Exp23 prep] Loading all 5,261 held-out benchmark items for strict decontamination...", flush=True)
    benches = eval_ds.load_benchmarks()
    bench_sha = benchmark_digest(benches)
    n_eval_items = sum(len(v) for v in benches.values())
    exact_norm, eval_grams = build_benchmark_decontam_index(benches)
    short = build_short_question_index(exact_norm)
    print(
        f"  Indexed {n_eval_items:,} eval items ({len(exact_norm):,} norm questions, {len(eval_grams):,} 8/13-grams)",
        flush=True,
    )

    rng = np.random.default_rng(20261228)

    def load_clean_docs(name: str, ds_iter, fmt_fn):
        seen_q: set[str] = set()
        clean_texts: list[str] = []
        dropped_bench = 0
        dropped_dup = 0
        for ex in ds_iter:
            q, txt, ch = fmt_fn(ex)
            if len(txt) < 80:
                continue
            nq = norm_text(q)
            if nq in seen_q:
                dropped_dup += 1
                continue
            if is_contaminated(q, txt, exact_norm, eval_grams, choices_text=ch, short_q_by_len=short):
                dropped_bench += 1
                continue
            seen_q.add(nq)
            clean_texts.append(txt)
        perm = rng.permutation(len(clean_texts))
        clean_texts = [clean_texts[i] for i in perm]
        return clean_texts, {"clean_docs": len(clean_texts), "dropped_benchmark_overlap": dropped_bench, "dropped_duplicate_q": dropped_dup}

    ds_mm = load_dataset("openlifescienceai/medmcqa", split="train")
    mm_docs, mm_stats = load_clean_docs("medmcqa_train", ds_mm, format_medmcqa)
    ds_pq = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train")
    pq_docs, pq_stats = load_clean_docs("pubmedqa_artificial", ds_pq, format_pubmedqa_art)

    # Pass 1: Freeze dev blocks across BOTH sources first (separate buffers, zero bleed)
    dropped_blocks = {"dev": 0, "eval_target": 0}

    def block_check(split, forbidden):
        def reject(text):
            hit = is_chunk_text_contaminated(text, exact_norm, forbidden, short)
            dropped_blocks[split] += int(hit)
            return hit
        return reject

    reject_dev = block_check("dev", eval_grams)
    mm_dev, mm_after_dev, mm_dev_grams = pack_disjoint_slice(mm_docs, 0, qwen_tok, args.seq_len, need_blocks=32, reject_block=reject_dev)
    pq_dev, pq_after_dev, pq_dev_grams = pack_disjoint_slice(pq_docs, 0, qwen_tok, args.seq_len, need_blocks=32, reject_block=reject_dev)
    global_dev_grams = mm_dev_grams | pq_dev_grams

    # Pass 2: Filter remaining docs against global_dev_grams, then freeze eval_target across BOTH sources
    mm_rem = [t for t in mm_docs[mm_after_dev:] if not (e21_prep.extract_13grams(t) & global_dev_grams)]
    pq_rem = [t for t in pq_docs[pq_after_dev:] if not (e21_prep.extract_13grams(t) & global_dev_grams)]
    reject_eval = block_check("eval_target", eval_grams | global_dev_grams)
    mm_eval, mm_after_eval, mm_eval_grams = pack_disjoint_slice(mm_rem, 0, qwen_tok, args.seq_len, need_blocks=512, reject_block=reject_eval)
    pq_eval, pq_after_eval, pq_eval_grams = pack_disjoint_slice(pq_rem, 0, qwen_tok, args.seq_len, need_blocks=512, reject_block=reject_eval)
    global_holdout_grams = global_dev_grams | mm_eval_grams | pq_eval_grams

    # Pass 3: Cross-source filter ALL training docs against global_holdout_grams
    mm_train_docs = [t for t in mm_rem[mm_after_eval:] if not (e21_prep.extract_13grams(t) & global_holdout_grams)]
    pq_train_docs = [t for t in pq_rem[pq_after_eval:] if not (e21_prep.extract_13grams(t) & global_holdout_grams)]
    mm_stats["dropped_cross_holdout_13gram"] = len(mm_rem) - mm_after_eval - len(mm_train_docs)
    pq_stats["dropped_cross_holdout_13gram"] = len(pq_rem) - pq_after_eval - len(pq_train_docs)

    mm_train = pack_texts_to_qwen(mm_train_docs, qwen_tok, seq_len=args.seq_len, max_chunks=args.max_chunks_per_subdom)
    pq_train = pack_texts_to_qwen(pq_train_docs, qwen_tok, seq_len=args.seq_len, max_chunks=args.max_chunks_per_subdom)
    # Pass 4: include n-grams crossing document boundaries in packed blocks.
    dev_q = np.concatenate([mm_dev, pq_dev], axis=0)
    eval_tgt = np.concatenate([mm_eval, pq_eval], axis=0)
    brd_tokens = np.load(args.broad_pool_dir / "broad_tokens.npy", mmap_mode="r")
    eval_brd_raw = np.load(args.broad_pool_dir / "eval_broad.npy", mmap_mode="r")
    if (brd_tokens.shape != (198721, 512) or eval_brd_raw.shape != (1913, 512)
            or brd_tokens.dtype != np.int32 or eval_brd_raw.dtype != np.int32 or args.seq_len != 512):
        raise ValueError("Expected the frozen Experiment 22 broad training and evaluation sizes and dtype")
    clean, clean_eb_arr, audit = audit_packed_pools(
        {"medmcqa": mm_train, "pubmedqa": pq_train, "broad": brd_tokens},
        eval_brd_raw, qwen_tok.decode, exact_norm, eval_grams | global_holdout_grams,
        np.concatenate([dev_q, eval_tgt]), workers=args.workers,
    )
    audit["holdout_packed_blocks_rejected"] = dropped_blocks
    mm_train, pq_train = mm_train[clean["medmcqa"]], pq_train[clean["pubmedqa"]]
    mm_stats["n_train_chunks"], pq_stats["n_train_chunks"] = len(mm_train), len(pq_train)
    clean_brd_idx_arr = clean["broad"]
    brd_dropped = len(brd_tokens) - len(clean_brd_idx_arr)
    if min(len(mm_train), len(pq_train)) < 14648 or len(clean_brd_idx_arr) < 55662:
        raise ValueError("Insufficient clean rows for the registered 58,592-chunk schedule")
    clean_brd_path = args.out_dir / "clean_broad_indices.npy"
    clean_eb_path = args.out_dir / "clean_eval_broad_indices.npy"
    np.save(clean_brd_path, clean_brd_idx_arr)
    np.save(clean_eb_path, clean_eb_arr)
    print(f"  [packed audit] {audit}", flush=True)

    qa_tokens = np.concatenate([mm_train, pq_train], axis=0)
    qa_subdom = np.concatenate([
        np.zeros(len(mm_train), dtype=np.int16),
        np.ones(len(pq_train), dtype=np.int16),
    ])
    np.save(args.out_dir / "bioqa_tokens.npy", qa_tokens)
    np.save(args.out_dir / "bioqa_subdom.npy", qa_subdom)
    np.save(args.out_dir / "dev_tokens.npy", dev_q)
    np.save(args.out_dir / "eval_target.npy", eval_tgt)

    # Score native Qwen Bio-QA chunks with TF-IDF (cent + max), collision-free DSIR, and gzip max
    print(f"[Exp23 prep] Scoring {len(qa_tokens):,} native Qwen Bio-QA chunks (workers={args.workers})...", flush=True)
    t_tf = time.time()
    tfidf_cent, tfidf_max = st.compute_tfidf_max_and_centroid(qa_tokens, dev_q, vocab_size=qwen_vocab)
    tf_wall = time.time() - t_tf

    t_ds = time.time()
    dsir = st.compute_dsir_collisionfree(qa_tokens, dev_q, vocab_size=qwen_vocab, bigram_buckets=131072)
    ds_wall = time.time() - t_ds

    t_gz = time.time()
    dev_bytes = [qwen_tok.decode(row.tolist()).encode("utf-8", errors="ignore") for row in dev_q]
    n_qa = len(qa_tokens)
    gzip_max = np.empty(n_qa, dtype=np.float32)
    chunk_sz = 10000
    with ProcessPoolExecutor(max_workers=args.workers, initializer=st._init_gzip_worker, initargs=(dev_bytes,)) as ex:
        for start in range(0, n_qa, chunk_sz):
            end = min(n_qa, start + chunk_sz)
            sub_bytes = [qwen_tok.decode(qa_tokens[i].tolist()).encode("utf-8", errors="ignore") for i in range(start, end)]
            sub_batches = [sub_bytes[j : j + 500] for j in range(0, len(sub_bytes), 500)]
            gzip_max[start:end] = np.concatenate(list(ex.map(st._score_gzip_batch, sub_batches)))
    gz_wall = time.time() - t_gz
    gz_core = gz_wall * args.workers

    scores = {
        "chunk_gzip_max": gzip_max,
        "chunk_tfidf_centroid": tfidf_cent,
        "chunk_tfidf_max": tfidf_max,
        "chunk_dsir": dsir,
    }
    np.savez_compressed(args.out_dir / "bioqa_scores.npz", **scores)

    man = {
        "experiment": "23_powered_qa_cpt_positive_control_start_28Dec2026",
        "model_id": args.model_id,
        "qwen_vocab_size": int(qwen_vocab),
        "seq_len": int(args.seq_len),
        "n_eval_benchmark_items_indexed": int(n_eval_items),
        "sources": {"medmcqa_train": mm_stats, "pubmedqa_artificial": pq_stats},
        "broad_pool_audit": {
            "predicate": "strict_13gram_8gram_and_short_question",
            "total_broad_chunks": int(len(brd_tokens)),
            "clean_broad_chunks": int(len(clean_brd_idx_arr)),
            "dropped_overlap_chunks": int(brd_dropped),
            "clean_broad_indices_sha256": hashlib.sha256(clean_brd_path.read_bytes()).hexdigest(),
            "total_eval_broad_blocks": int(len(eval_brd_raw)),
            "clean_eval_broad_blocks": int(len(clean_eb_arr)),
            "clean_eval_broad_indices_sha256": hashlib.sha256(clean_eb_path.read_bytes()).hexdigest(),
        },
        "n_bioqa_chunks": int(n_qa),
        "n_dev_blocks": int(len(dev_q)),
        "n_eval_target_blocks": int(len(eval_tgt)),
        "packed_audit": audit,
        "audit_version": AUDIT_VERSION,
        "benchmark_sha256": bench_sha,
        "input_sha256": input_digests(args.out_dir, args.broad_pool_dir),
        "timing_sec": {
            "tfidf_max_and_cent_wall_sec": round(tf_wall, 2),
            "dsir_wall_sec": round(ds_wall, 2),
            "gzip_max_wall_sec": round(gz_wall, 2),
            "gzip_max_core_sec": round(gz_core, 1),
            "gzip_over_dsir_core_ratio": round(gz_core / max(ds_wall, 1e-6), 1),
            "gzip_over_tfidf_core_ratio": round(gz_core / max(tf_wall, 1e-6), 1),
            "total_wall_sec": round(time.time() - t0, 2),
        },
        "sha256": {k: st.sha256_array(v) for k, v in scores.items()},
        "spearman_bioqa": {
            "gzip_vs_dsir": round(float(spearmanr(gzip_max, dsir).statistic), 4),
            "gzip_vs_tfidf_cent": round(float(spearmanr(gzip_max, tfidf_cent).statistic), 4),
            "gzip_vs_tfidf_max": round(float(spearmanr(gzip_max, tfidf_max).statistic), 4),
            "dsir_vs_tfidf_cent": round(float(spearmanr(dsir, tfidf_cent).statistic), 4),
        },
    }
    (args.out_dir / "qa_pool_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(f"[Exp23 prep] Done in {man['timing_sec']['total_wall_sec']}s | timing={man['timing_sec']}", flush=True)


if __name__ == "__main__":
    main()
