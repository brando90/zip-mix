#!/usr/bin/env python3
"""Experiment 20: Non-repeating Continual Pretraining (CPT) of Qwen2.5-0.5B + downstream MCQ eval."""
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
from transformers import AutoModelForCausalLM, AutoTokenizer

E19_DIR = Path(__file__).resolve().parents[1] / "19_nonrepeating_scaleup_125m_start_25Dec2026"


def _load_e19():
    name = "_exp19_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, E19_DIR / "train_125m.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e19 = _load_e19()
from eval_downstream import evaluate_all_benchmarks, load_benchmarks

ARMS = (
    "token_proportional",
    "doge",
    "doge_chunk_gzip_tilt4x",
    "doge_chunk_tfidf_tilt4x",
    "doge_chunk_dsir_tilt4x",
)


@torch.no_grad()
def eval_nll_texts(model, qwen_tok, texts: list[str], batch_size: int = 8, seq_len: int = 512, device: str = "cuda") -> np.ndarray:
    model.eval()
    out = np.empty(len(texts), dtype=np.float64)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = qwen_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=seq_len).to(device)
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        shift_mask = mask[:, 1:].contiguous().float()
        tok_loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction="none").view_as(shift_labels)
        blk_loss = (tok_loss * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp(min=1.0)
        out[start : start + len(batch)] = blk_loss.float().cpu().numpy()
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--doge-weights-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--eval-base", action="store_true")
    args = ap.parse_args()

    if args.seed < 300:
        raise ValueError(f"Exp 20 requires strictly fresh seeds >= 300; got {args.seed}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    train_tokens = np.load(args.data_dir / "train_tokens.npy", mmap_mode="r")
    train_domain = np.load(args.data_dir / "train_domain.npy")
    with np.load(args.data_dir / "train_scores.npz", allow_pickle=False) as sf:
        scores_dict = {k: sf[k] for k in sf.files}
    with np.load(args.data_dir / "eval_target.npz", allow_pickle=False) as d:
        eval_tgt_texts = [gpt2_tok.decode(row.tolist()) for row in d["tokens"]]
    with np.load(args.data_dir / "eval_broad.npz", allow_pickle=False) as d:
        eval_brd_texts = [gpt2_tok.decode(row.tolist()) for row in d["tokens"]]

    doge_weights = json.loads(args.doge_weights_json.read_text())["average_domain_weights"]
    benches = load_benchmarks()

    # Optional 0-step unmodified base evaluation (saved once)
    base_dir = args.out_dir / "base_unmodified"
    if args.eval_base and not (base_dir / "metrics.json").exists():
        base_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Exp20] Evaluating base_unmodified ({args.model_id})...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
        t_nll = eval_nll_texts(model, qwen_tok, eval_tgt_texts, device=device)
        b_nll = eval_nll_texts(model, qwen_tok, eval_brd_texts, device=device)
        ds_sum, ds_preds = evaluate_all_benchmarks(model, qwen_tok, benches, device=device)
        np.savez_compressed(base_dir / "heldout_nll.npz", target_nll=t_nll, broad_nll=b_nll)
        np.savez_compressed(base_dir / "downstream_preds.npz", **ds_preds)
        (base_dir / "metrics.json").write_text(json.dumps({
            "status": "complete", "arm": "base_unmodified", "model_id": args.model_id,
            "target_nll_mean": float(t_nll.mean()), "broad_nll_mean": float(b_nll.mean()),
            "downstream": ds_sum,
        }, indent=2) + "\n")
        del model
        torch.cuda.empty_cache()

    dom_ids = np.unique(train_domain)
    pop_dw = np.array([(train_domain == d).sum() for d in dom_ids], dtype=np.float64)
    pop_dw /= pop_dw.sum()
    seq_len = train_tokens.shape[1]
    eff_batch = args.micro_batch * args.grad_accum
    n_steps = args.tokens // (eff_batch * seq_len)
    n_train_chunks = n_steps * eff_batch

    for arm in args.arms:
        cell_dir = args.out_dir / f"{arm}_seed{args.seed}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        mpath = cell_dir / "metrics.json"
        if mpath.exists() and json.loads(mpath.read_text()).get("status") == "complete":
            print(f"[Exp20] Skipping completed {arm}_seed{args.seed}", flush=True)
            continue

        t0 = time.time()
        if arm == "token_proportional":
            w = e19.within_domain_tilted_weights(train_domain, np.zeros(len(train_domain)), pop_dw, tilt_ratio=1.0)
        elif arm == "doge":
            w = e19.within_domain_tilted_weights(train_domain, np.zeros(len(train_domain)), np.array(doge_weights), tilt_ratio=1.0)
        elif arm == "doge_chunk_gzip_tilt4x":
            w = e19.within_domain_tilted_weights(train_domain, scores_dict["chunk_gzip_max"], np.array(doge_weights), tilt_ratio=4.0)
        elif arm == "doge_chunk_tfidf_tilt4x":
            w = e19.within_domain_tilted_weights(train_domain, scores_dict["chunk_tfidf_centroid"], np.array(doge_weights), tilt_ratio=4.0)
        elif arm == "doge_chunk_dsir_tilt4x":
            w = e19.within_domain_tilted_weights(train_domain, scores_dict["chunk_dsir"], np.array(doge_weights), tilt_ratio=4.0)
        else:
            raise ValueError(f"Unknown arm {arm}")

        used_idx = e19.sample_without_replacement_es(w, n_train_chunks, seed=args.seed + 20000)
        assert len(np.unique(used_idx)) == n_train_chunks, "Non-repetition invariant violated!"
        (cell_dir / "mixture.json").write_text(json.dumps({
            "arm": arm, "seed": args.seed,
            "unique_chunks_trained": int(n_train_chunks),
            "total_chunks_trained": int(n_train_chunks),
            "repetition_rate": 0.0,
            "domain_counts_trained": {str(int(d)): int((train_domain[used_idx] == d).sum()) for d in dom_ids},
        }, indent=2) + "\n")

        torch.manual_seed(args.seed)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
        model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
        warmup = max(20, int(0.05 * n_steps))

        print(f"[Exp20] Training {arm}_seed{args.seed}: {n_steps} steps ({n_train_chunks} unique chunks, ~{args.tokens/1e6:.1f}M tok)...", flush=True)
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
                bi = used_idx[s0 : s0 + args.micro_batch]
                texts = [gpt2_tok.decode(train_tokens[i].tolist()) for i in bi]
                enc = qwen_tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=seq_len).to(device)
                labels = enc["input_ids"].clone()
                labels[enc["attention_mask"] == 0] = -100
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels).loss / args.grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if (step + 1) % max(1, n_steps // 4) == 0:
                print(f"  [Exp20] {arm}_seed{args.seed} step {step+1}/{n_steps} ({time.time()-t0:.1f}s)", flush=True)

        t_nll = eval_nll_texts(model, qwen_tok, eval_tgt_texts, device=device)
        b_nll = eval_nll_texts(model, qwen_tok, eval_brd_texts, device=device)
        ds_sum, ds_preds = evaluate_all_benchmarks(model, qwen_tok, benches, device=device)
        np.savez_compressed(cell_dir / "heldout_nll.npz", target_nll=t_nll, broad_nll=b_nll)
        np.savez_compressed(cell_dir / "downstream_preds.npz", **ds_preds)
        res = {
            "status": "complete", "arm": arm, "seed": args.seed, "model_id": args.model_id,
            "unique_chunks_trained": int(n_train_chunks), "repetition_rate": 0.0,
            "target_nll_mean": float(t_nll.mean()), "broad_nll_mean": float(b_nll.mean()),
            "downstream": ds_sum, "wall_seconds": round(time.time() - t0, 2),
        }
        mpath.write_text(json.dumps(res, indent=2) + "\n")
        print(f"[Exp20] DONE {arm}_seed{args.seed}: tgt_nll={t_nll.mean():.4f} bio_pp={ds_sum['biomedical_macro_pp']:.2f} gen_pp={ds_sum['general_macro_pp']:.2f} ({res['wall_seconds']}s)", flush=True)
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
