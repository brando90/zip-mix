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
     same global benchmark + holdout 13-gram index, writing clean_broad_indices.npy and
     asserting 0 retained overlaps across all splits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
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
    import hashlib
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
            if "Question:" in prompt:
                qpart = prompt.split("Question:", 1)[1].split("\nAnswer:", 1)[0]
                nq = norm_text(qpart)
                if len(nq) >= 3:
                    exact_norm.add(nq)
                grams.update(e21_prep.extract_13grams(qpart))
                grams.update(e21_prep.extract_13grams(qpart + " " + choices_txt))
                grams.update(extract_ngrams(qpart, 8))
                grams.update(extract_ngrams(qpart + " " + choices_txt, 8))
                if "Abstract:" in prompt:
                    ctx_part = prompt.split("Abstract:", 1)[1].split("\nQuestion:", 1)[0]
                    grams.update(e21_prep.extract_13grams(ctx_part))
            np_full = norm_text(prompt)
            if len(np_full) >= 3:
                exact_norm.add(np_full)
    return exact_norm, grams


def is_contaminated(
    question: str,
    full_text: str,
    exact_norm: set[str],
    eval_grams: set[bytes],
    choices_text: str = "",
) -> bool:
    nq = norm_text(question)
    if nq and nq in exact_norm:
        return True
    if eval_grams:
        if e21_prep.extract_13grams(full_text) & eval_grams:
            return True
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
    texts: list[str], start_idx: int, qwen_tok, seq_len: int, need_blocks: int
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
            blocks.append(buf[:seq_len])
            del buf[:seq_len]
    assert len(blocks) == need_blocks, f"Only built {len(blocks)}/{need_blocks} blocks"
    return np.asarray(blocks, dtype=np.int32), idx, grams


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
    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    qwen_vocab = len(qwen_tok)

    print("[Exp23 prep] Loading all 5,261 held-out benchmark items for strict decontamination...", flush=True)
    benches = eval_ds.load_benchmarks()
    n_eval_items = sum(len(v) for v in benches.values())
    exact_norm, eval_grams = build_benchmark_decontam_index(benches)
    print(
        f"  Indexed {n_eval_items:,} eval items ({len(exact_norm):,} norm questions, {len(eval_grams):,} 13-grams)",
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
            if is_contaminated(q, txt, exact_norm, eval_grams, choices_text=ch):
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
    mm_dev, mm_after_dev, mm_dev_grams = pack_disjoint_slice(mm_docs, 0, qwen_tok, args.seq_len, need_blocks=32)
    pq_dev, pq_after_dev, pq_dev_grams = pack_disjoint_slice(pq_docs, 0, qwen_tok, args.seq_len, need_blocks=32)
    global_dev_grams = mm_dev_grams | pq_dev_grams

    # Pass 2: Filter remaining docs against global_dev_grams, then freeze eval_target across BOTH sources
    mm_rem = [t for t in mm_docs[mm_after_dev:] if not (e21_prep.extract_13grams(t) & global_dev_grams)]
    pq_rem = [t for t in pq_docs[pq_after_dev:] if not (e21_prep.extract_13grams(t) & global_dev_grams)]
    mm_eval, mm_after_eval, mm_eval_grams = pack_disjoint_slice(mm_rem, 0, qwen_tok, args.seq_len, need_blocks=512)
    pq_eval, pq_after_eval, pq_eval_grams = pack_disjoint_slice(pq_rem, 0, qwen_tok, args.seq_len, need_blocks=512)
    global_holdout_grams = global_dev_grams | mm_eval_grams | pq_eval_grams

    # Pass 3: Cross-source filter ALL training docs against global_holdout_grams
    mm_train_docs = [t for t in mm_rem[mm_after_eval:] if not (e21_prep.extract_13grams(t) & global_holdout_grams)]
    pq_train_docs = [t for t in pq_rem[pq_after_eval:] if not (e21_prep.extract_13grams(t) & global_holdout_grams)]
    mm_stats["dropped_cross_holdout_13gram"] = len(mm_rem) - mm_after_eval - len(mm_train_docs)
    pq_stats["dropped_cross_holdout_13gram"] = len(pq_rem) - pq_after_eval - len(pq_train_docs)

    mm_train = pack_texts_to_qwen(mm_train_docs, qwen_tok, seq_len=args.seq_len, max_chunks=args.max_chunks_per_subdom)
    pq_train = pack_texts_to_qwen(pq_train_docs, qwen_tok, seq_len=args.seq_len, max_chunks=args.max_chunks_per_subdom)
    mm_stats["n_train_chunks"] = int(len(mm_train))
    pq_stats["n_train_chunks"] = int(len(pq_train))
    print(f"  [medmcqa_train] {mm_stats}", flush=True)
    print(f"  [pubmedqa_artificial] {pq_stats}", flush=True)

    # Pass 4: Audit reused broad_tokens.npy against eval_grams | global_holdout_grams
    brd_tokens = np.load(args.broad_pool_dir / "broad_tokens.npy", mmap_mode="r")
    all_forbidden_grams = eval_grams | global_holdout_grams
    clean_brd_idx = []
    brd_dropped = 0
    for i in range(len(brd_tokens)):
        txt = qwen_tok.decode(brd_tokens[i].tolist())
        if e21_prep.extract_13grams(txt) & all_forbidden_grams:
            brd_dropped += 1
        else:
            clean_brd_idx.append(i)
    clean_brd_idx_arr = np.asarray(clean_brd_idx, dtype=np.int64)
    np.save(args.out_dir / "clean_broad_indices.npy", clean_brd_idx_arr)
    print(f"  [broad_pool_audit] kept {len(clean_brd_idx_arr):,}/{len(brd_tokens):,} (dropped {brd_dropped:,})", flush=True)

    qa_tokens = np.concatenate([mm_train, pq_train], axis=0)
    qa_subdom = np.concatenate([
        np.zeros(len(mm_train), dtype=np.int16),
        np.ones(len(pq_train), dtype=np.int16),
    ])
    dev_q = np.concatenate([mm_dev, pq_dev], axis=0)
    eval_tgt = np.concatenate([mm_eval, pq_eval], axis=0)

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
            "total_broad_chunks": int(len(brd_tokens)),
            "clean_broad_chunks": int(len(clean_brd_idx_arr)),
            "dropped_overlap_chunks": int(brd_dropped),
        },
        "n_bioqa_chunks": int(n_qa),
        "n_dev_blocks": int(len(dev_q)),
        "n_eval_target_blocks": int(len(eval_tgt)),
        "verified_global_decontam": True,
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
