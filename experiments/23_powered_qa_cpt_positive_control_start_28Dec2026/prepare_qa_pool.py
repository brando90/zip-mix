#!/usr/bin/env python3
"""Prepare decontaminated native Qwen2.5 512-token Bio-QA pool & scores for Experiment 23.

Sources:
  - subdom 0: openlifescienceai/medmcqa (train split)
  - subdom 1: qiaojin/PubMedQA (pqa_artificial split)

Strictly decontaminates against ALL 5,261 held-out benchmark items (PubMedQA pqa_labeled,
MedMCQA validation, MMLU-Biomedical, ARC-Challenge test, HellaSwag validation) via BOTH
exact normalized question matching AND 13-gram word overlap.

Reuses Exp 22's broad_tokens.npy and eval_broad.npy (passed via --exp22-qwen-pool-dir).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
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


def build_benchmark_decontam_index(benches: dict[str, list[dict]]) -> tuple[set[str], set[bytes]]:
    """Build exact normalized question/prompt set AND 13-gram set across all 5,261 eval items."""
    exact_norm: set[str] = set()
    grams: set[bytes] = set()
    for items in benches.values():
        for it in items:
            prompt = it["prompt"]
            full = prompt + " " + " ".join(it["choices"])
            grams.update(e21_prep.extract_13grams(full))
            # Extract question line if present
            if "Question:" in prompt:
                qpart = prompt.split("Question:", 1)[1].split("\nAnswer:", 1)[0]
                nq = norm_text(qpart)
                if len(nq) >= 15:
                    exact_norm.add(nq)
            np_full = norm_text(prompt)
            if len(np_full) >= 20:
                exact_norm.add(np_full)
    return exact_norm, grams


def is_contaminated(question: str, full_text: str, exact_norm: set[str], eval_grams: set[bytes]) -> bool:
    nq = norm_text(question)
    if nq and nq in exact_norm:
        return True
    if eval_grams and (e21_prep.extract_13grams(full_text) & eval_grams):
        return True
    return False


def format_medmcqa(ex: dict) -> tuple[str, str]:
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
    return q, "\n".join(lines)


def format_pubmedqa_art(ex: dict) -> tuple[str, str]:
    q = (ex.get("question") or "").strip()
    ctxs = (ex.get("context") or {}).get("contexts") or []
    ctx = " ".join(ctxs)[:1200]
    dec = (ex.get("final_decision") or "").strip()
    long_ans = (ex.get("long_answer") or "").strip()
    txt = f"Abstract: {ctx}\nQuestion: {q}\nAnswer: {dec}\nExplanation: {long_ans[:800]}"
    return q, txt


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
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

    def collect_source(name: str, ds_iter, fmt_fn, need_dev: int, need_eval: int, max_train: int):
        seen_q: set[str] = set()
        clean_texts: list[str] = []
        dropped_bench = 0
        dropped_dup = 0
        for ex in ds_iter:
            q, txt = fmt_fn(ex)
            if len(txt) < 80:
                continue
            nq = norm_text(q)
            if nq in seen_q:
                dropped_dup += 1
                continue
            if is_contaminated(q, txt, exact_norm, eval_grams):
                dropped_bench += 1
                continue
            seen_q.add(nq)
            clean_texts.append(txt)
        # Shuffle deterministically, split doc-disjoint dev/eval_target vs train
        perm = rng.permutation(len(clean_texts))
        clean_texts = [clean_texts[i] for i in perm]
        # Pack dev + eval_target from first slice of docs, then 13-gram decontam train docs against them
        # Reserve enough docs for 32 dev + 512 eval_target blocks (~2500 docs for medmcqa, ~1200 for pubmedqa)
        dev_eval_blocks = []
        eos = qwen_tok.eos_token_id
        buf: list[int] = []
        split_idx = 0
        need_holdout = need_dev + need_eval
        holdout_grams: set[bytes] = set()
        while split_idx < len(clean_texts) and len(dev_eval_blocks) < need_holdout:
            t_cur = clean_texts[split_idx]
            split_idx += 1
            holdout_grams.update(e21_prep.extract_13grams(t_cur))
            ids = qwen_tok.encode(t_cur, add_special_tokens=False)
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= args.seq_len and len(dev_eval_blocks) < need_holdout:
                dev_eval_blocks.append(buf[: args.seq_len])
                del buf[: args.seq_len]
        assert len(dev_eval_blocks) == need_holdout, f"{name}: only {len(dev_eval_blocks)} holdout blocks"
        dev_arr = np.asarray(dev_eval_blocks[:need_dev], dtype=np.int32)
        eval_arr = np.asarray(dev_eval_blocks[need_dev:], dtype=np.int32)

        train_texts = []
        dropped_holdout = 0
        for t_cur in clean_texts[split_idx:]:
            if holdout_grams and (e21_prep.extract_13grams(t_cur) & holdout_grams):
                dropped_holdout += 1
                continue
            train_texts.append(t_cur)
        train_arr = pack_texts_to_qwen(train_texts, qwen_tok, seq_len=args.seq_len, max_chunks=max_train)
        stats = {
            "source": name,
            "clean_docs": len(clean_texts),
            "dropped_benchmark_overlap": dropped_bench,
            "dropped_duplicate_q": dropped_dup,
            "dropped_holdout_13gram": dropped_holdout,
            "n_dev_blocks": int(len(dev_arr)),
            "n_eval_blocks": int(len(eval_arr)),
            "n_train_chunks": int(len(train_arr)),
        }
        print(f"  [{name}] {stats}", flush=True)
        return dev_arr, eval_arr, train_arr, stats

    ds_mm = load_dataset("openlifescienceai/medmcqa", split="train")
    mm_dev, mm_eval, mm_train, mm_stats = collect_source(
        "medmcqa_train", ds_mm, format_medmcqa, need_dev=32, need_eval=512, max_train=args.max_chunks_per_subdom
    )
    ds_pq = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train")
    pq_dev, pq_eval, pq_train, pq_stats = collect_source(
        "pubmedqa_artificial", ds_pq, format_pubmedqa_art, need_dev=32, need_eval=512, max_train=args.max_chunks_per_subdom
    )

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
        "n_bioqa_chunks": int(n_qa),
        "n_dev_blocks": int(len(dev_q)),
        "n_eval_target_blocks": int(len(eval_tgt)),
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
