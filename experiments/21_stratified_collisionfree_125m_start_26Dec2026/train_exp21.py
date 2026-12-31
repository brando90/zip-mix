#!/usr/bin/env python3
"""Experiment 21: Per-domain stratified, collision-free 124.0M GPT-2 trainer.

Guarantees:
  1. Exact 0.0% within-run chunk repetition (asserted).
  2. Exact identical domain_counts_trained across all 5 DoGE-stacked arms of a seed (asserted).
  3. Logs realized top-decile vs bottom-decile inclusion ratio in mixture.json.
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
from scipy.stats import rankdata
import torch

E19_DIR = Path(__file__).resolve().parents[1] / "19_nonrepeating_scaleup_125m_start_25Dec2026"


def _load_e19():
    name = "_exp19_train_mod"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, E19_DIR / "train_125m.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e19 = _load_e19()

ARMS = (
    "doge",
    "doge_chunk_gzip_max_tilt4x",
    "doge_chunk_tfidf_max_tilt4x",
    "doge_chunk_tfidf_centroid_tilt4x",
    "doge_chunk_dsir_tilt4x",
)

ARM_SCORE_KEY = {
    "doge": None,
    "doge_chunk_gzip_max_tilt4x": "chunk_gzip_max",
    "doge_chunk_tfidf_max_tilt4x": "chunk_tfidf_max",
    "doge_chunk_tfidf_centroid_tilt4x": "chunk_tfidf_centroid",
    "doge_chunk_dsir_tilt4x": "chunk_dsir",
}


def allocate_domain_counts(domain_sizes: np.ndarray, domain_weights: np.ndarray, total_k: int) -> np.ndarray:
    """Largest-remainder integer allocation capped by domain_sizes, summing exactly to total_k."""
    dw = np.asarray(domain_weights, dtype=np.float64)
    dw = np.maximum(dw, 0.0)
    dw = dw / dw.sum()
    caps = np.asarray(domain_sizes, dtype=np.int64)
    if total_k > int(caps.sum()):
        raise ValueError(f"total_k={total_k} exceeds total pool size {int(caps.sum())}")

    raw = dw * total_k
    counts = np.minimum(np.floor(raw).astype(np.int64), caps)
    rem = total_k - int(counts.sum())
    while rem > 0:
        avail = np.where(counts < caps)[0]
        frac = raw[avail] - counts[avail]
        order = avail[np.argsort(-frac)]
        take = min(rem, len(order))
        counts[order[:take]] += 1
        rem -= take
    assert int(counts.sum()) == total_k
    assert np.all(counts <= caps)
    return counts


def stratified_sample_without_replacement_es(
    domain: np.ndarray,
    scores: np.ndarray | None,
    domain_weights: np.ndarray,
    total_k: int,
    tilt_ratio: float,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Per-domain stratified Efraimidis-Spirakis sampling WITHOUT replacement.

    Returns (shuffled_selected_indices, diagnostics_dict) where diagnostics_dict records
    exact domain_counts_trained and per-domain realized top-decile / bottom-decile inclusion ratios.
    """
    dom_ids = np.unique(domain)
    dom_idx_lists = [np.where(domain == d)[0] for d in dom_ids]
    dom_sizes = np.array([len(ix) for ix in dom_idx_lists], dtype=np.int64)
    counts = allocate_domain_counts(dom_sizes, domain_weights, total_k)

    rng = np.random.default_rng(seed)
    selected_parts = []
    decile_ratios: dict[str, float] = {}
    log_r = math.log(max(tilt_ratio, 1.0))

    for d_pos, (d, idx_d, k_d) in enumerate(zip(dom_ids, dom_idx_lists, counts)):
        n_d = len(idx_d)
        if k_d == 0:
            continue
        if scores is None or tilt_ratio <= 1.0:
            chosen_local = rng.choice(n_d, size=int(k_d), replace=False)
            decile_ratios[str(int(d))] = 1.0
        else:
            sc_d = scores[idx_d]
            ranks = rankdata(sc_d, method="average")
            z = (ranks - 0.5) / n_d - 0.5
            w = np.exp(log_r * z)
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=n_d)
            keys = np.log(u) / np.maximum(w, 1e-15)
            chosen_local = np.argpartition(keys, -int(k_d))[-int(k_d):]

            # Realized top-decile vs bottom-decile inclusion rate
            sel_mask = np.zeros(n_d, dtype=bool)
            sel_mask[chosen_local] = True
            top_mask = ranks > 0.9 * n_d
            bot_mask = ranks <= 0.1 * n_d
            top_rate = float(sel_mask[top_mask].mean()) if top_mask.any() else 0.0
            bot_rate = float(sel_mask[bot_mask].mean()) if bot_mask.any() else 0.0
            decile_ratios[str(int(d))] = round(top_rate / max(bot_rate, 1e-9), 3)

        selected_parts.append(idx_d[chosen_local])

    selected = np.concatenate(selected_parts).astype(np.int64)
    rng.shuffle(selected)
    assert len(selected) == total_k
    assert len(np.unique(selected)) == total_k, "Repetition detected in stratified ES sampler!"

    diag = {
        "domain_counts_trained": {str(int(d)): int(c) for d, c in zip(dom_ids, counts)},
        "realized_top_vs_bottom_decile_ratio": decile_ratios,
        "pool_sampling_fraction": round(float(total_k / len(domain)), 4),
    }
    return selected, diag


def train_one_arm(
    arm: str,
    seed: int,
    train_tokens: np.ndarray,
    train_domain: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    eval_tgt: np.ndarray,
    eval_brd: np.ndarray,
    n_train_chunks: int,
    batch_size: int,
    out_dir: Path,
    doge_weights: list[float],
    grad_accum: int = 1,
) -> dict:
    cell_dir = out_dir / f"{arm}_seed{seed}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    mpath = cell_dir / "metrics.json"
    if mpath.exists() and json.loads(mpath.read_text()).get("status") == "complete":
        print(f"[Exp21] Skipping completed {arm}_seed{seed}", flush=True)
        return json.loads(mpath.read_text())

    t0 = time.time()
    device = "cuda"
    score_key = ARM_SCORE_KEY[arm]
    tilt = 1.0 if score_key is None else 4.0
    n_steps = n_train_chunks // batch_size
    used_total = n_steps * batch_size

    used_idx, diag = stratified_sample_without_replacement_es(
        train_domain,
        None if score_key is None else scores_dict[score_key],
        np.array(doge_weights, dtype=np.float64),
        total_k=used_total,
        tilt_ratio=tilt,
        seed=seed + 10000,
    )
    assert len(np.unique(used_idx)) == used_total, "Non-repetition invariant violated!"

    mix_info = {
        "arm": arm,
        "seed": seed,
        "unique_chunks_trained": int(used_total),
        "total_chunks_trained": int(used_total),
        "total_tokens_trained": int(used_total * train_tokens.shape[1]),
        "repetition_rate": 0.0,
        "doge_weights": doge_weights,
        **diag,
    }
    (cell_dir / "mixture.json").write_text(json.dumps(mix_info, indent=2) + "\n")

    torch.manual_seed(seed)
    model = e19.GPT2CausalLM(
        vocab_size=50257, seq_len=train_tokens.shape[1], d_model=768, n_layers=12, n_heads=12, d_ff=3072
    ).to(device)
    n_params = e19.count_params(model)
    compiled = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

    assert batch_size % grad_accum == 0, f"batch_size={batch_size} not divisible by grad_accum={grad_accum}"
    micro_batch = batch_size // grad_accum
    warmup = max(100, int(0.05 * n_steps))
    curve = []
    eval_every = max(1, n_steps // 4)
    for step in range(n_steps):
        if step < warmup:
            lr = 6e-4 * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, n_steps - warmup)
            lr = 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        bi = used_idx[step * batch_size : (step + 1) * batch_size]
        opt.zero_grad(set_to_none=True)
        for acc in range(grad_accum):
            mbi = bi[acc * micro_batch : (acc + 1) * micro_batch]
            xb = torch.tensor(train_tokens[mbi], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = compiled(xb[:, :-1], xb[:, 1:])
                loss = loss / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % eval_every == 0 or (step + 1) == n_steps:
            t_nll = e19.eval_per_block_nll(model, eval_tgt, device=device)
            b_nll = e19.eval_per_block_nll(model, eval_brd, device=device)
            curve.append({
                "step": int(step + 1),
                "tokens": int((step + 1) * batch_size * train_tokens.shape[1]),
                "target_nll": float(t_nll.mean()),
                "broad_nll": float(b_nll.mean()),
                "elapsed_sec": round(time.time() - t0, 1),
            })
            print(
                f"  [{arm} s={seed}] step {step+1}/{n_steps} | tgt={t_nll.mean():.5f} "
                f"brd={b_nll.mean():.5f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    np.savez_compressed(cell_dir / "heldout_nll.npz", target_nll=t_nll, broad_nll=b_nll)
    res = {
        "status": "complete",
        "arm": arm,
        "seed": seed,
        "n_params": int(n_params),
        "n_steps": int(n_steps),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "micro_batch": int(micro_batch),
        "tokens_trained": int(used_total * train_tokens.shape[1]),
        "repetition_rate": 0.0,
        "target_nll_mean": float(t_nll.mean()),
        "broad_nll_mean": float(b_nll.mean()),
        "curve": curve,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    mpath.write_text(json.dumps(res, indent=2) + "\n")
    del model, compiled, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", type=Path, required=True)
    ap.add_argument("--target", choices=["pubmed", "legal_patent", "code_qa"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--proxy-steps", type=int, default=800)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()

    if args.seed < 210:
        raise ValueError(f"Exp 21 requires strictly fresh seeds >= 210; got {args.seed}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_tokens = np.load(args.pool_dir / "train_tokens.npy", mmap_mode="r")
    train_domain = np.load(args.pool_dir / "train_domain.npy")
    with np.load(args.pool_dir / f"{args.target}_scores.npz", allow_pickle=False) as sf:
        scores_dict = {k: sf[k] for k in sf.files}
    with np.load(args.pool_dir / f"{args.target}_dev.npz", allow_pickle=False) as d:
        dev_tokens = d["tokens"]
    with np.load(args.pool_dir / f"{args.target}_eval_target.npz", allow_pickle=False) as d:
        eval_tgt = d["tokens"]
    with np.load(args.pool_dir / f"{args.target}_eval_broad.npz", allow_pickle=False) as d:
        eval_brd = d["tokens"]

    if args.target == "code_qa":
        from prepare_code_qa_split import verify_code_pool

        digest = verify_code_pool(args.pool_dir, scores_dict)
        receipt = args.out_dir / "code_qa_split_sha256.txt"
        if receipt.exists():
            if receipt.read_text().strip() != digest:
                raise ValueError("Existing run was prepared from a different Code split")
        else:
            if any(args.out_dir.iterdir()):
                raise ValueError("Use a new run directory for the audited Code split")
            receipt.write_text(digest + "\n")

    n_train_chunks = args.tokens // train_tokens.shape[1]
    print(f"[Exp21] target={args.target} seed={args.seed} chunks={n_train_chunks:,} ({args.tokens/1e6:.1f}M tok)", flush=True)

    doge_path = args.out_dir / f"doge_weights_seed{args.seed}.json"
    if doge_path.exists():
        doge_weights = json.loads(doge_path.read_text())["average_domain_weights"]
    else:
        print(f"[Exp21] Fitting 44.9M DoGE proxy for target={args.target} seed={args.seed}...", flush=True)
        doge_weights = e19.fit_doge_proxy(train_tokens, train_domain, dev_tokens, seed=args.seed, steps=args.proxy_steps)
        doge_path.write_text(json.dumps({"seed": args.seed, "target": args.target, "average_domain_weights": doge_weights}, indent=2) + "\n")
    print(f"[Exp21] DoGE weights (seed={args.seed}): {[round(x, 4) for x in doge_weights]}", flush=True)

    ref_counts = None
    for arm in args.arms:
        train_one_arm(
            arm=arm,
            seed=args.seed,
            train_tokens=train_tokens,
            train_domain=train_domain,
            scores_dict=scores_dict,
            eval_tgt=eval_tgt,
            eval_brd=eval_brd,
            n_train_chunks=n_train_chunks,
            batch_size=args.batch_size,
            out_dir=args.out_dir,
            doge_weights=doge_weights,
            grad_accum=args.grad_accum,
        )
        cur_counts = json.loads((args.out_dir / f"{arm}_seed{args.seed}" / "mixture.json").read_text())["domain_counts_trained"]
        if ref_counts is None:
            ref_counts = cur_counts
        else:
            assert cur_counts == ref_counts, f"Domain count mismatch between arms: {cur_counts} != {ref_counts}"


if __name__ == "__main__":
    main()
