#!/usr/bin/env python3
"""Experiment 19: Non-repeating 124M-parameter GPT-2 CausalLM trainer.

Uses exact Efraimidis-Spirakis weighted sampling WITHOUT replacement so every training
chunk is seen at most once (0% chunk repetition, verified by assertion).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = (
    "token_proportional",
    "doge",
    "doge_chunk_gzip_tilt4x",
    "doge_chunk_tfidf_tilt4x",
    "doge_chunk_dsir_tilt4x",
)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class GPT2CausalLM(nn.Module):
    def __init__(self, vocab_size: int = 50257, seq_len: int = 512, d_model: int = 768, n_layers: int = 12, n_heads: int = 12, d_ff: int = 3072):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def within_domain_tilted_weights(domain: np.ndarray, scores: np.ndarray, domain_weights: np.ndarray, tilt_ratio: float = 4.0) -> np.ndarray:
    """Compute per-chunk weights: domain mass fixed to domain_weights, within-domain rank tilt r."""
    n = len(domain)
    w = np.zeros(n, dtype=np.float64)
    dom_ids = np.unique(domain)
    dw = np.asarray(domain_weights, dtype=np.float64)
    dw = dw / dw.sum()
    log_r = math.log(tilt_ratio)
    for idx_d, d in enumerate(dom_ids):
        m = domain == d
        cnt = int(m.sum())
        if cnt == 0:
            continue
        if tilt_ratio <= 1.0:
            sub = np.ones(cnt, dtype=np.float64)
        else:
            ranks = rankdata(scores[m], method="average")
            z = (ranks - 0.5) / cnt - 0.5
            sub = np.exp(log_r * z)
        sub /= sub.sum()
        w[m] = dw[idx_d] * sub
    w /= w.sum()
    return w


def sample_without_replacement_es(weights: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Exact Efraimidis-Spirakis weighted sampling WITHOUT replacement, then shuffled."""
    n = len(weights)
    if k > n:
        raise ValueError(f"Cannot sample k={k} unique chunks from pool of size n={n}")
    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    # Key = log(u) / w_i; largest k keys correspond to weighted sampling without replacement
    keys = np.log(u) / np.maximum(weights, 1e-15)
    top_idx = np.argpartition(keys, -k)[-k:]
    rng.shuffle(top_idx)
    assert len(np.unique(top_idx)) == k, "Repetition detected in non-repeating sampler!"
    return top_idx.astype(np.int64)


def fit_doge_proxy(train_tokens: np.ndarray, train_domain: np.ndarray, dev_tokens: np.ndarray, seed: int, steps: int = 800, device: str = "cuda") -> list[float]:
    """Fit DoGE domain weights with a clean 30M-parameter proxy model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dom_ids = np.unique(train_domain)
    n_dom = len(dom_ids)
    dom_indices = [np.where(train_domain == d)[0] for d in dom_ids]

    proxy = GPT2CausalLM(vocab_size=50257, seq_len=train_tokens.shape[1], d_model=512, n_layers=6, n_heads=8, d_ff=2048).to(device)
    opt = torch.optim.AdamW(proxy.parameters(), lr=5e-4, weight_decay=0.1)
    rng = np.random.default_rng(seed + 777)

    w = np.ones(n_dom, dtype=np.float64) / n_dom
    w_sum = np.zeros(n_dom, dtype=np.float64)
    mu = 0.01
    dev_t = torch.tensor(dev_tokens, dtype=torch.long, device=device)

    for step in range(steps):
        # Compute target gradient on dev minibatch
        opt.zero_grad(set_to_none=True)
        di = rng.integers(0, len(dev_t), size=8)
        db = dev_t[di]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, dloss = proxy(db[:, :-1], db[:, 1:])
        dloss.backward()
        g_dev = torch.cat([p.grad.detach().float().reshape(-1) for p in proxy.parameters() if p.grad is not None])
        g_dev_norm = g_dev.norm() + 1e-12

        # Per-domain gradient alignment
        scores = np.zeros(n_dom, dtype=np.float64)
        for j in range(n_dom):
            opt.zero_grad(set_to_none=True)
            bi = rng.choice(dom_indices[j], size=2, replace=True)
            xb = torch.tensor(train_tokens[bi], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss_j = proxy(xb[:, :-1], xb[:, 1:])
            loss_j.backward()
            g_j = torch.cat([p.grad.detach().float().reshape(-1) for p in proxy.parameters() if p.grad is not None])
            scores[j] = float(torch.clamp(torch.dot(g_j, g_dev) / (g_dev_norm * (g_j.norm() + 1e-12)), -5.0, 5.0).item())

        w = w * np.exp(mu * scores)
        w /= w.sum()
        w_sum += w

        # Proxy update step on weighted mixture
        opt.zero_grad(set_to_none=True)
        chosen_doms = rng.choice(n_dom, size=16, p=w)
        batch_idx = [rng.choice(dom_indices[d]) for d in chosen_doms]
        xb = torch.tensor(train_tokens[batch_idx], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = proxy(xb[:, :-1], xb[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proxy.parameters(), 1.0)
        opt.step()

    avg_w = (w_sum / steps).tolist()
    del proxy, opt
    torch.cuda.empty_cache()
    return avg_w


@torch.no_grad()
def eval_per_block_nll(model: nn.Module, tokens: np.ndarray, batch_size: int = 32, device: str = "cuda") -> np.ndarray:
    model.eval()
    n = len(tokens)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = torch.tensor(tokens[start:end], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xb[:, :-1])
            loss_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), xb[:, 1:].reshape(-1), reduction="none")
            loss_blk = loss_tok.view(end - start, -1).mean(dim=1)
        out[start:end] = loss_blk.float().cpu().numpy()
    model.train()
    return out


def train_arm(
    arm: str,
    seed: int,
    train_tokens: np.ndarray,
    train_domain: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    dev_tokens: np.ndarray,
    eval_tgt: np.ndarray,
    eval_brd: np.ndarray,
    n_train_chunks: int,
    batch_size: int,
    out_dir: Path,
    doge_weights: list[float] | None,
) -> dict:
    cell_dir = out_dir / f"{arm}_seed{seed}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    mpath = cell_dir / "metrics.json"
    if mpath.exists() and json.loads(mpath.read_text()).get("status") == "complete":
        print(f"[Exp19] Skipping completed {arm}_seed{seed}", flush=True)
        return json.loads(mpath.read_text())

    t0 = time.time()
    device = "cuda"
    dom_ids = np.unique(train_domain)
    pop_dw = np.array([(train_domain == d).sum() for d in dom_ids], dtype=np.float64)
    pop_dw /= pop_dw.sum()

    if arm == "token_proportional":
        weights = within_domain_tilted_weights(train_domain, np.zeros(len(train_domain)), pop_dw, tilt_ratio=1.0)
    elif arm == "doge":
        assert doge_weights is not None
        weights = within_domain_tilted_weights(train_domain, np.zeros(len(train_domain)), np.array(doge_weights), tilt_ratio=1.0)
    elif arm == "doge_chunk_gzip_tilt4x":
        assert doge_weights is not None
        weights = within_domain_tilted_weights(train_domain, scores_dict["chunk_gzip_max"], np.array(doge_weights), tilt_ratio=4.0)
    elif arm == "doge_chunk_tfidf_tilt4x":
        assert doge_weights is not None
        weights = within_domain_tilted_weights(train_domain, scores_dict["chunk_tfidf_centroid"], np.array(doge_weights), tilt_ratio=4.0)
    elif arm == "doge_chunk_dsir_tilt4x":
        assert doge_weights is not None
        weights = within_domain_tilted_weights(train_domain, scores_dict["chunk_dsir"], np.array(doge_weights), tilt_ratio=4.0)
    else:
        raise ValueError(f"Unknown arm {arm}")

    selected_idx = sample_without_replacement_es(weights, n_train_chunks, seed=seed + 10000)
    n_steps = n_train_chunks // batch_size
    used_idx = selected_idx[: n_steps * batch_size]
    assert len(np.unique(used_idx)) == len(used_idx), "Non-repetition invariant violated!"

    # Save mixture receipt
    mix_info = {
        "arm": arm,
        "seed": seed,
        "unique_chunks_trained": int(len(used_idx)),
        "total_chunks_trained": int(len(used_idx)),
        "total_tokens_trained": int(len(used_idx) * train_tokens.shape[1]),
        "repetition_rate": 0.0,
        "domain_counts_trained": {str(int(d)): int((train_domain[used_idx] == d).sum()) for d in dom_ids},
        "doge_weights": doge_weights,
    }
    (cell_dir / "mixture.json").write_text(json.dumps(mix_info, indent=2) + "\n")

    torch.manual_seed(seed)
    model = GPT2CausalLM(vocab_size=50257, seq_len=train_tokens.shape[1], d_model=768, n_layers=12, n_heads=12, d_ff=3072).to(device)
    n_params = count_params(model)
    compiled = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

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
        xb = torch.tensor(train_tokens[bi], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = compiled(xb[:, :-1], xb[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % eval_every == 0 or (step + 1) == n_steps:
            t_nll = float(eval_per_block_nll(model, eval_tgt, batch_size=32, device=device).mean())
            b_nll = float(eval_per_block_nll(model, eval_brd, batch_size=32, device=device).mean())
            toks_seen = (step + 1) * batch_size * train_tokens.shape[1]
            curve.append({"step": step + 1, "tokens": toks_seen, "target_nll": t_nll, "broad_nll": b_nll, "elapsed_sec": round(time.time() - t0, 1)})
            print(f"[Exp19] {arm}_seed{seed} step {step+1}/{n_steps} ({toks_seen/1e6:.1f}M tok): tgt={t_nll:.5f} brd={b_nll:.5f} ({time.time()-t0:.1f}s)", flush=True)

    tgt_blocks = eval_per_block_nll(model, eval_tgt, batch_size=32, device=device)
    brd_blocks = eval_per_block_nll(model, eval_brd, batch_size=32, device=device)
    np.savez_compressed(cell_dir / "heldout_nll.npz", target_nll=tgt_blocks, broad_nll=brd_blocks)

    res = {
        "status": "complete",
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "tokens_trained": int(len(used_idx) * train_tokens.shape[1]),
        "repetition_rate": 0.0,
        "target_nll_mean": float(tgt_blocks.mean()),
        "broad_nll_mean": float(brd_blocks.mean()),
        "n_target_blocks": int(len(tgt_blocks)),
        "n_broad_blocks": int(len(brd_blocks)),
        "curve": curve,
        "wall_seconds": round(time.time() - t0, 2),
    }
    mpath.write_text(json.dumps(res, indent=2) + "\n")
    del model, compiled, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=250_000_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()

    if args.seed < 200:
        raise ValueError(f"Exp 19 requires strictly fresh seeds >= 200; got {args.seed}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_tokens = np.load(args.data_dir / "train_tokens.npy", mmap_mode="r")
    train_domain = np.load(args.data_dir / "train_domain.npy")
    with np.load(args.data_dir / "train_scores.npz", allow_pickle=False) as sf:
        scores_dict = {k: sf[k] for k in sf.files}
    with np.load(args.data_dir / "dev.npz", allow_pickle=False) as d:
        dev_tokens = d["tokens"]
    with np.load(args.data_dir / "eval_target.npz", allow_pickle=False) as d:
        eval_tgt = d["tokens"]
    with np.load(args.data_dir / "eval_broad.npz", allow_pickle=False) as d:
        eval_brd = d["tokens"]

    seq_len = train_tokens.shape[1]
    n_train_chunks = args.tokens // seq_len
    doge_w_path = args.out_dir / f"doge_weights_seed{args.seed}.json"
    if doge_w_path.exists():
        doge_weights = json.loads(doge_w_path.read_text())["average_domain_weights"]
    else:
        print(f"[Exp19] Fitting 30M DoGE proxy for seed {args.seed}...", flush=True)
        doge_weights = fit_doge_proxy(train_tokens, train_domain, dev_tokens, seed=args.seed)
        doge_w_path.write_text(json.dumps({"seed": args.seed, "average_domain_weights": doge_weights}, indent=2) + "\n")
        print(f"[Exp19] DoGE weights seed {args.seed}: {[round(x, 4) for x in doge_weights]}", flush=True)

    for arm in args.arms:
        train_arm(
            arm=arm,
            seed=args.seed,
            train_tokens=train_tokens,
            train_domain=train_domain,
            scores_dict=scores_dict,
            dev_tokens=dev_tokens,
            eval_tgt=eval_tgt,
            eval_brd=eval_brd,
            n_train_chunks=n_train_chunks,
            batch_size=args.batch_size,
            out_dir=args.out_dir,
            doge_weights=doge_weights,
        )


if __name__ == "__main__":
    main()
