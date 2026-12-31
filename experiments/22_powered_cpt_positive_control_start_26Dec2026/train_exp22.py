#!/usr/bin/env python3
"""Experiment 22: Powered native-tokenized Qwen2.5-0.5B CPT with strong biomedical positive control.

Trains directly on native Qwen2.5 512-token chunks (zero padding/truncation loss, exact Qwen2.5
token counts logged, 0.0% repetition verified by assertion).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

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
e21_train = _load_mod("_exp21_train_mod", E21_DIR / "train_exp21.py")

ARMS = (
    "token_proportional",
    "target_only_flat",
    "target_only_gzip_max_tilt4x",
    "target_only_tfidf_max_tilt4x",
    "target_only_dsir_tilt4x",
)


@torch.no_grad()
def eval_nll_ids(
    model, tokens: np.ndarray, batch_size: int = 8, device: str = "cuda", *, reduction_dtype: str = "model"
) -> np.ndarray:
    """Preserve model-dtype loss and averaging by default. Float32 evaluation is opt-in."""
    if reduction_dtype not in ("float32", "model"):
        raise ValueError(f"Unsupported NLL reduction dtype: {reduction_dtype}")
    model.eval()
    out = np.empty(len(tokens), dtype=np.float64)
    for start in range(0, len(tokens), batch_size):
        end = min(len(tokens), start + batch_size)
        ids = torch.tensor(tokens[start:end], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            logits = model(input_ids=ids).logits
        shift_labels = ids[:, 1:].contiguous()
        if reduction_dtype == "model":
            shift_logits = logits[:, :-1, :].contiguous()
            tok_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction="none"
            ).view_as(shift_labels)
            del shift_logits
        else:
            # Upcast one sequence at a time to bound memory with a 151,936-token vocabulary.
            tok_loss = torch.stack([
                F.cross_entropy(row[:-1].float(), labels, reduction="none")
                for row, labels in zip(logits, shift_labels)
            ])
        out[start:end] = tok_loss.mean(dim=1).float().cpu().numpy()
        del logits
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-pool-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tokens", type=int, default=60_000_000)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-base", action="store_true")
    ap.add_argument("--nll-reduction-dtype", choices=("model", "float32"), default="model",
                    help="Use 'model' to reproduce the historical evaluation. Use a separate output directory for float32.")
    args = ap.parse_args()

    if args.seed < 310:
        raise ValueError(f"Exp 22 requires strictly fresh seeds >= 310; got {args.seed}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    for existing in args.out_dir.glob("*/metrics.json"):
        met = json.loads(existing.read_text())
        if met.get("nll_reduction_dtype", "model") != args.nll_reduction_dtype:
            raise ValueError(f"Use a separate output directory for a different NLL evaluator: {existing}")

    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    pm_tokens = np.load(args.qwen_pool_dir / "pubmed_tokens.npy", mmap_mode="r")
    pm_subdom = np.load(args.qwen_pool_dir / "pubmed_subdom.npy")
    brd_tokens = np.load(args.qwen_pool_dir / "broad_tokens.npy", mmap_mode="r")
    eval_tgt = np.load(args.qwen_pool_dir / "eval_target.npy")
    eval_brd = np.load(args.qwen_pool_dir / "eval_broad.npy")
    with np.load(args.qwen_pool_dir / "pubmed_scores.npz", allow_pickle=False) as sf:
        scores_dict = {k: sf[k] for k in sf.files}

    benches = eval_ds.load_benchmarks()

    # Optional 0-step base evaluation (saved once)
    base_dir = args.out_dir / "base_unmodified"
    if args.eval_base and not (base_dir / "metrics.json").exists():
        base_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Exp22] Evaluating base_unmodified ({args.model_id})...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
        t_nll = eval_nll_ids(model, eval_tgt, device=device, reduction_dtype=args.nll_reduction_dtype)
        b_nll = eval_nll_ids(model, eval_brd, device=device, reduction_dtype=args.nll_reduction_dtype)
        ds_sum, ds_preds = eval_ds.evaluate_all_benchmarks(model, qwen_tok, benches, device=device)
        np.savez_compressed(base_dir / "heldout_nll.npz", target_nll=t_nll, broad_nll=b_nll)
        np.savez_compressed(base_dir / "downstream_preds.npz", **ds_preds)
        (base_dir / "metrics.json").write_text(json.dumps({
            "status": "complete", "arm": "base_unmodified", "model_id": args.model_id,
            "transformers_version": transformers.__version__, "torch_version": torch.__version__,
            "nll_reduction_dtype": args.nll_reduction_dtype,
            "target_nll_mean": float(t_nll.mean()), "broad_nll_mean": float(b_nll.mean()),
            "downstream": ds_sum,
        }, indent=2) + "\n")
        del model
        torch.cuda.empty_cache()

    cell_dir = args.out_dir / f"{args.arm}_seed{args.seed}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    mpath = cell_dir / "metrics.json"
    if mpath.exists() and json.loads(mpath.read_text()).get("status") == "complete":
        print(f"[Exp22] Skipping completed {args.arm}_seed{args.seed}", flush=True)
        return

    seq_len = pm_tokens.shape[1]
    eff_batch = args.micro_batch * args.grad_accum
    n_steps = args.tokens // (eff_batch * seq_len)
    n_train_chunks = n_steps * eff_batch
    exact_tokens = n_train_chunks * seq_len

    # Select non-repeating native Qwen chunks
    rng = np.random.default_rng(args.seed + 30000)
    if args.arm == "token_proportional":
        # 20% PubMed (10% Abs + 10% Cen) / 80% broad
        k_pm = int(round(0.20 * n_train_chunks))
        k_brd = n_train_chunks - k_pm
        pm_idx, _ = e21_train.stratified_sample_without_replacement_es(
            pm_subdom, None, np.array([0.5, 0.5]), total_k=k_pm, tilt_ratio=1.0, seed=args.seed + 30001
        )
        brd_idx = rng.choice(len(brd_tokens), size=k_brd, replace=False)
        assert len(np.unique(pm_idx)) == k_pm and len(np.unique(brd_idx)) == k_brd
        # Combine into a shuffled schedule of (source_flag, local_idx): 1=pm, 0=brd
        sched_src = np.concatenate([np.ones(k_pm, dtype=np.int8), np.zeros(k_brd, dtype=np.int8)])
        sched_idx = np.concatenate([pm_idx, brd_idx]).astype(np.int64)
        perm = rng.permutation(n_train_chunks)
        sched_src, sched_idx = sched_src[perm], sched_idx[perm]
        diag = {"pubmed_chunks": int(k_pm), "broad_chunks": int(k_brd), "pubmed_share": 0.20}
    else:
        score_map = {
            "target_only_flat": (None, 1.0),
            "target_only_gzip_max_tilt4x": (scores_dict["chunk_gzip_max"], 4.0),
            "target_only_tfidf_max_tilt4x": (scores_dict["chunk_tfidf_max"], 4.0),
            "target_only_dsir_tilt4x": (scores_dict["chunk_dsir"], 4.0),
        }
        sc, tilt = score_map[args.arm]
        # Stratified 50/50 PubMed Abstracts & Central (proportional to sub-domain pool counts)
        sub_dw = np.array([(pm_subdom == 0).sum(), (pm_subdom == 1).sum()], dtype=np.float64)
        sub_dw /= sub_dw.sum()
        pm_idx, d_es = e21_train.stratified_sample_without_replacement_es(
            pm_subdom, sc, sub_dw, total_k=n_train_chunks, tilt_ratio=tilt, seed=args.seed + 30001
        )
        assert len(np.unique(pm_idx)) == n_train_chunks
        sched_src = np.ones(n_train_chunks, dtype=np.int8)
        sched_idx = pm_idx
        diag = {"pubmed_chunks": int(n_train_chunks), "broad_chunks": 0, "pubmed_share": 1.0, **d_es}

    (cell_dir / "mixture.json").write_text(json.dumps({
        "arm": args.arm, "seed": args.seed,
        "unique_chunks_trained": int(n_train_chunks),
        "exact_qwen_tokens_trained": int(exact_tokens),
        "repetition_rate": 0.0,
        **diag,
    }, indent=2) + "\n")

    t0 = time.time()
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(20, int(0.05 * n_steps))

    print(f"[Exp22] Training {args.arm}_seed{args.seed}: {n_steps} steps ({exact_tokens/1e6:.2f}M exact native Qwen tokens)...", flush=True)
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
                batch_rows[k_i] = pm_tokens[idx] if src == 1 else brd_tokens[idx]
            ids = torch.tensor(batch_rows, dtype=torch.long, device=device)
            tokens_seen += int(ids.numel())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss / args.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % max(1, n_steps // 4) == 0:
            print(f"  [Exp22] {args.arm}_seed{args.seed} step {step+1}/{n_steps} ({time.time()-t0:.1f}s)", flush=True)

    assert tokens_seen == exact_tokens
    t_nll = eval_nll_ids(model, eval_tgt, device=device, reduction_dtype=args.nll_reduction_dtype)
    b_nll = eval_nll_ids(model, eval_brd, device=device, reduction_dtype=args.nll_reduction_dtype)
    ds_sum, ds_preds = eval_ds.evaluate_all_benchmarks(model, qwen_tok, benches, device=device)
    np.savez_compressed(cell_dir / "heldout_nll.npz", target_nll=t_nll, broad_nll=b_nll)
    np.savez_compressed(cell_dir / "downstream_preds.npz", **ds_preds)
    res = {
        "status": "complete",
        "arm": args.arm,
        "seed": args.seed,
        "model_id": args.model_id,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "nll_reduction_dtype": args.nll_reduction_dtype,
        "exact_qwen_tokens_trained": int(tokens_seen),
        "repetition_rate": 0.0,
        "target_nll_mean": float(t_nll.mean()),
        "broad_nll_mean": float(b_nll.mean()),
        "downstream": ds_sum,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    mpath.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[Exp22] Done {args.arm}_seed{args.seed}: tgt={t_nll.mean():.4f} bio={ds_sum['biomedical_macro_pp']:.2f}% gen={ds_sum['general_macro_pp']:.2f}% ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
