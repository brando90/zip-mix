#!/usr/bin/env python3
"""Experiment 23: Powered Biomedical-QA Continual Pretraining Positive Control on Qwen2.5-0.5B.

Trains 29,999,104 native Qwen2.5 tokens/run (58,592 non-repeating 512-token chunks, 0.0% rep.)
comparing 5% Bio-QA / 95% broad (tokprop_5pct) against 50% Bio-QA / 50% broad (flat and 4x
within-sub-domain rank tilts by chunk_gzip_max, chunk_tfidf_centroid, and collision-free chunk_dsir).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

E20_DIR = Path(__file__).resolve().parents[1] / "20_continual_pretraining_downstream_start_25Dec2026"
E21_DIR = Path(__file__).resolve().parents[1] / "21_stratified_collisionfree_125m_start_26Dec2026"
E22_DIR = Path(__file__).resolve().parents[1] / "22_powered_cpt_positive_control_start_26Dec2026"


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


eval_ds = _load_mod("_exp20_eval_ds", E20_DIR / "eval_downstream.py")
e21_train = _load_mod("_exp21_train_mod", E21_DIR / "train_exp21.py")
e22_train = _load_mod("_exp22_train_mod", E22_DIR / "train_exp22.py")

prep = _load_mod("_exp23_prep", Path(__file__).with_name("prepare_qa_pool.py"))

ARMS = (
    "tokprop_5pct",
    "bioqa_50_flat",
    "bioqa_50_gzip_max_tilt4x",
    "bioqa_50_tfidf_cent_tilt4x",
    "bioqa_50_dsir_tilt4x",
)


def build_arm_schedule(
    arm: str,
    qa_subdom: np.ndarray,
    n_broad_pool: int,
    scores_dict: dict[str, np.ndarray],
    n_train_chunks: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (sched_src, sched_idx, diag) with exact sub-domain parity across arms 2..5 and 0% rep."""
    rng = np.random.default_rng(seed + 40000)
    qa_share = 0.05 if arm == "tokprop_5pct" else 0.50
    k_qa = int(round(qa_share * n_train_chunks))
    k_brd = n_train_chunks - k_qa

    score_map = {
        "tokprop_5pct": (None, 1.0),
        "bioqa_50_flat": (None, 1.0),
        "bioqa_50_gzip_max_tilt4x": (scores_dict["chunk_gzip_max"], 4.0),
        "bioqa_50_tfidf_cent_tilt4x": (scores_dict["chunk_tfidf_centroid"], 4.0),
        "bioqa_50_dsir_tilt4x": (scores_dict["chunk_dsir"], 4.0),
    }
    sc, tilt = score_map[arm]
    for sd in (0, 1):
        avail_sd = int((qa_subdom == sd).sum())
        need_sd = k_qa // 2
        if avail_sd < need_sd:
            raise ValueError(f"Sub-domain {sd} has {avail_sd} chunks, fewer than required exact 50/50 quota {need_sd}")
    qa_idx, d_es = e21_train.stratified_sample_without_replacement_es(
        qa_subdom, sc, np.array([0.5, 0.5], dtype=np.float64), total_k=k_qa, tilt_ratio=tilt, seed=seed + 40001
    )
    brd_idx = rng.choice(n_broad_pool, size=k_brd, replace=False)
    assert len(np.unique(qa_idx)) == k_qa and len(np.unique(brd_idx)) == k_brd

    sched_src = np.concatenate([np.ones(k_qa, dtype=np.int8), np.zeros(k_brd, dtype=np.int8)])
    sched_idx = np.concatenate([qa_idx, brd_idx]).astype(np.int64)
    perm = rng.permutation(n_train_chunks)
    sched_src, sched_idx = sched_src[perm], sched_idx[perm]

    diag = {
        "bioqa_chunks": int(k_qa),
        "broad_chunks": int(k_brd),
        "bioqa_share": qa_share,
        "subdom_counts_trained": d_es["domain_counts_trained"],
        "realized_top_vs_bottom_decile_ratio": d_es["realized_top_vs_bottom_decile_ratio"],
    }
    return sched_src, sched_idx, diag


def verified_indices(path: Path, n_rows: int, n_expected: int, digest: str) -> np.ndarray:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch on {path}")
    idx = np.load(path, allow_pickle=False)
    if (idx.ndim != 1 or idx.dtype != np.int64 or len(idx) != n_expected or not len(idx)
            or idx[0] < 0 or idx[-1] >= n_rows or np.any(idx[1:] <= idx[:-1])):
        raise ValueError(f"Expected sorted unique in-range clean indices in {path}")
    return idx


def verify_inputs(qa_dir: Path, broad_dir: Path, model_id: str) -> tuple[dict, str]:
    """Reject partial/legacy pools before fetching benchmarks or allocating a model."""
    raw = (qa_dir / "qa_pool_manifest.json").read_bytes()
    manifest = json.loads(raw)
    audit = manifest.get("broad_pool_audit", {})
    if (manifest.get("audit_version") != prep.AUDIT_VERSION or manifest.get("model_id") != model_id
            or manifest.get("seq_len") != 512 or manifest.get("n_dev_blocks") != 64
            or manifest.get("n_eval_target_blocks") != 1024 or manifest.get("n_eval_benchmark_items_indexed") != 5261
            or audit.get("predicate") != "strict_13gram_8gram_and_short_question"
            or audit.get("total_broad_chunks") != 198721 or audit.get("total_eval_broad_blocks") != 1913):
        raise ValueError("Missing or incompatible strict packed-pool audit. Rebuild in a new directory")
    if prep.input_digests(qa_dir, broad_dir) != manifest.get("input_sha256"):
        raise ValueError("SHA-256 mismatch between pool files and the preparation manifest")
    return manifest, hashlib.sha256(raw).hexdigest()


def is_complete(cell_dir: Path, manifest_sha: str) -> bool:
    metrics_path = cell_dir / "metrics.json"
    if not metrics_path.exists():
        return False
    metrics = json.loads(metrics_path.read_text())
    if metrics.get("pool_manifest_sha256") != manifest_sha:
        raise ValueError(f"Cannot mix output from a different pool in {cell_dir}")
    if metrics.get("status") != "complete":
        return False
    for name in ("heldout_nll.npz", "downstream_preds.npz"):
        if not (cell_dir / name).is_file():
            raise FileNotFoundError(f"Incomplete output in {cell_dir}: missing {name}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-pool-dir", type=Path, required=True)
    ap.add_argument("--broad-pool-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tokens", type=int, default=30_000_000)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-base", action="store_true")
    args = ap.parse_args()

    if args.seed < 320:
        raise ValueError(f"Exp 23 requires strictly fresh seeds >= 320; got {args.seed}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    manifest, manifest_sha = verify_inputs(args.qa_pool_dir, args.broad_pool_dir, args.model_id)
    for old_metrics in args.out_dir.glob("*/metrics.json"):
        if json.loads(old_metrics.read_text()).get("pool_manifest_sha256") != manifest_sha:
            raise ValueError(f"Use a fresh run directory. Stale metrics at {old_metrics}")
    audit = manifest["broad_pool_audit"]
    qa_tokens = np.load(args.qa_pool_dir / "bioqa_tokens.npy", mmap_mode="r")
    qa_subdom = np.load(args.qa_pool_dir / "bioqa_subdom.npy")
    brd_tokens = np.load(args.broad_pool_dir / "broad_tokens.npy", mmap_mode="r")
    eval_tgt = np.load(args.qa_pool_dir / "eval_target.npy")
    eval_brd_all = np.load(args.broad_pool_dir / "eval_broad.npy")
    if (qa_tokens.shape != (manifest["n_bioqa_chunks"], 512)
            or qa_subdom.shape != (len(qa_tokens),) or set(np.unique(qa_subdom)) != {0, 1}
            or brd_tokens.shape != (198721, 512) or eval_brd_all.shape != (1913, 512)
            or eval_tgt.shape != (1024, 512)):
        raise ValueError("Invalid packed pool dimensions or source labels")
    clean_brd_indices = verified_indices(
        args.qa_pool_dir / "clean_broad_indices.npy", len(brd_tokens),
        audit["clean_broad_chunks"], audit["clean_broad_indices_sha256"],
    )
    eval_brd = eval_brd_all[verified_indices(
        args.qa_pool_dir / "clean_eval_broad_indices.npy", len(eval_brd_all),
        audit["clean_eval_broad_blocks"], audit["clean_eval_broad_indices_sha256"],
    )]
    with np.load(args.qa_pool_dir / "bioqa_scores.npz", allow_pickle=False) as sf:
        scores_dict = {k: sf[k] for k in sf.files}
    for key in ("chunk_gzip_max", "chunk_tfidf_centroid", "chunk_dsir"):
        if scores_dict[key].shape != (len(qa_tokens),) or not np.isfinite(scores_dict[key]).all():
            raise ValueError(f"Invalid scores for {key}")
    benches = eval_ds.load_benchmarks()
    if prep.benchmark_digest(benches) != manifest["benchmark_sha256"]:
        raise ValueError("Benchmark items or order differ from the decontamination index")
    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    if len(qwen_tok) != manifest["qwen_vocab_size"]:
        raise ValueError("Tokenizer vocabulary does not match the preparation manifest")
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    base_dir = args.out_dir / "base_unmodified"
    if args.eval_base and not is_complete(base_dir, manifest_sha):
        base_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Exp23] Evaluating base_unmodified ({args.model_id}, tf={transformers.__version__})...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
        t_nll = e22_train.eval_nll_ids(model, eval_tgt, device=device)
        b_nll = e22_train.eval_nll_ids(model, eval_brd, device=device)
        ds_sum, ds_preds = eval_ds.evaluate_all_benchmarks(model, qwen_tok, benches, device=device)
        np.savez_compressed(base_dir / "heldout_nll.npz", target_nll=t_nll, broad_nll=b_nll)
        np.savez_compressed(base_dir / "downstream_preds.npz", **ds_preds)
        (base_dir / "metrics.json").write_text(json.dumps({
            "status": "complete", "arm": "base_unmodified", "model_id": args.model_id,
            "pool_manifest_sha256": manifest_sha, "nll_reduction_dtype": "model",
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "target_nll_mean": float(t_nll.mean()), "broad_nll_mean": float(b_nll.mean()),
            "downstream": ds_sum,
        }, indent=2) + "\n")
        del model
        torch.cuda.empty_cache()

    cell_dir = args.out_dir / f"{args.arm}_seed{args.seed}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    mpath = cell_dir / "metrics.json"
    if is_complete(cell_dir, manifest_sha):
        print(f"[Exp23] Skipping completed {args.arm}_seed{args.seed}", flush=True)
        return

    seq_len = qa_tokens.shape[1]
    eff_batch = args.micro_batch * args.grad_accum
    n_steps = args.tokens // (eff_batch * seq_len)
    n_train_chunks = n_steps * eff_batch
    exact_tokens = n_train_chunks * seq_len

    sched_src, sched_idx, diag = build_arm_schedule(
        args.arm, qa_subdom, len(clean_brd_indices), scores_dict, n_train_chunks, args.seed
    )
    brd_mask = sched_src == 0
    sched_idx[brd_mask] = clean_brd_indices[sched_idx[brd_mask]]
    (cell_dir / "mixture.json").write_text(json.dumps({
        "arm": args.arm, "seed": args.seed,
        "pool_manifest_sha256": manifest_sha,
        "unique_chunks_trained": int(n_train_chunks),
        "exact_qwen_tokens_trained": int(exact_tokens),
        "repetition_rate": 0.0,
        "transformers_version": transformers.__version__,
        **diag,
    }, indent=2) + "\n")

    t0 = time.time()
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(20, int(0.05 * n_steps))

    print(
        f"[Exp23] Training {args.arm}_seed{args.seed}: {n_steps} steps "
        f"({exact_tokens/1e6:.2f}M exact native Qwen tokens, tf={transformers.__version__})...",
        flush=True,
    )
    tokens_seen = 0
    for step in range(n_steps):
        if step < warmup:
            lr = args.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, n_steps - warmup)
            lr = 0.1 * args.lr + 0.5 * 0.9 * args.lr * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        for acc in range(args.grad_accum):
            s0 = (step * args.grad_accum + acc) * args.micro_batch
            s1 = s0 + args.micro_batch
            batch_rows = np.empty((args.micro_batch, seq_len), dtype=np.int64)
            for k_i, (src, idx) in enumerate(zip(sched_src[s0:s1], sched_idx[s0:s1])):
                batch_rows[k_i] = qa_tokens[idx] if src == 1 else brd_tokens[idx]
            ids = torch.tensor(batch_rows, dtype=torch.long, device=device)
            tokens_seen += int(ids.numel())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss / args.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % max(1, n_steps // 4) == 0:
            print(f"  [Exp23] {args.arm}_seed{args.seed} step {step+1}/{n_steps} ({time.time()-t0:.1f}s)", flush=True)

    assert tokens_seen == exact_tokens
    t_nll = e22_train.eval_nll_ids(model, eval_tgt, device=device)
    b_nll = e22_train.eval_nll_ids(model, eval_brd, device=device)
    ds_sum, ds_preds = eval_ds.evaluate_all_benchmarks(model, qwen_tok, benches, device=device)
    np.savez_compressed(cell_dir / "heldout_nll.npz", target_nll=t_nll, broad_nll=b_nll)
    np.savez_compressed(cell_dir / "downstream_preds.npz", **ds_preds)
    res = {
        "status": "complete",
        "pool_manifest_sha256": manifest_sha,
        "nll_reduction_dtype": "model",
        "arm": args.arm,
        "seed": args.seed,
        "model_id": args.model_id,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "exact_qwen_tokens_trained": int(tokens_seen),
        "repetition_rate": 0.0,
        "target_nll_mean": float(t_nll.mean()),
        "broad_nll_mean": float(b_nll.mean()),
        "downstream": ds_sum,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    mpath.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[Exp23] Done {args.arm}_seed{args.seed}: tgt={t_nll.mean():.4f} "
        f"bio={ds_sum['biomedical_macro_pp']:.2f}% mmlu={ds_sum['mmlu_biomedical']:.2f}% "
        f"gen={ds_sum['general_macro_pp']:.2f}% ({res['elapsed_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
