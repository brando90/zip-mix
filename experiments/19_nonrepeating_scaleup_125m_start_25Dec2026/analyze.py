#!/usr/bin/env python3
"""Analyze Experiment 19 (124M non-repeating scale-up) with seed and two-way (seed x block) 95% CIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

CONTRASTS = [
    ("S1_tfidf_vs_doge", "doge_chunk_tfidf_tilt4x", "doge"),
    ("S2_gzip_vs_doge", "doge_chunk_gzip_tilt4x", "doge"),
    ("S2b_dsir_vs_doge", "doge_chunk_dsir_tilt4x", "doge"),
    ("S3_gzip_vs_tfidf", "doge_chunk_gzip_tilt4x", "doge_chunk_tfidf_tilt4x"),
    ("S4_gzip_vs_dsir", "doge_chunk_gzip_tilt4x", "doge_chunk_dsir_tilt4x"),
    ("S5_doge_vs_tokprop", "doge", "token_proportional"),
]


def bootstrap_twoway_ci(D: np.ndarray, n_draws: int = 20000, rng_seed: int = 0) -> list[float]:
    rng = np.random.default_rng(rng_seed)
    ns, nb = D.shape
    means = np.empty(n_draws, dtype=np.float64)
    batch = 2000
    for start in range(0, n_draws, batch):
        b = min(batch, n_draws - start)
        s_idx = rng.integers(0, ns, size=(b, ns))
        b_idx = rng.integers(0, nb, size=(b, nb))
        s_means = D[s_idx].mean(axis=1)
        means[start : start + b] = np.take_along_axis(s_means, b_idx, axis=1).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def bootstrap_block_ci(D: np.ndarray, n_draws: int = 20000, rng_seed: int = 0) -> list[float]:
    rng = np.random.default_rng(rng_seed)
    blk_means = D.mean(axis=0)
    idx = rng.integers(0, len(blk_means), size=(n_draws, len(blk_means)))
    lo, hi = np.quantile(blk_means[idx].mean(axis=1), [0.025, 0.975])
    return [float(lo), float(hi)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[200, 201, 202])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    arms = ["token_proportional", "doge", "doge_chunk_gzip_tilt4x", "doge_chunk_tfidf_tilt4x", "doge_chunk_dsir_tilt4x"]
    avail = [a for a in arms if all((args.run_dir / f"{a}_seed{s}" / "heldout_nll.npz").exists() for s in args.seeds)]

    arm_summary = {}
    mats = {}
    for a in avail:
        t_rows, b_rows = [], []
        for s in args.seeds:
            with np.load(args.run_dir / f"{a}_seed{s}" / "heldout_nll.npz", allow_pickle=False) as d:
                t_rows.append(d["target_nll"].astype(np.float64))
                b_rows.append(d["broad_nll"].astype(np.float64))
        tm, bm = np.vstack(t_rows), np.vstack(b_rows)
        mats[a] = (tm, bm)
        arm_summary[a] = {
            "target_nll_mean": float(tm.mean()),
            "target_nll_per_seed": [float(x) for x in tm.mean(axis=1)],
            "broad_nll_mean": float(bm.mean()),
            "broad_nll_per_seed": [float(x) for x in bm.mean(axis=1)],
            "n_target_blocks": int(tm.shape[1]),
            "n_broad_blocks": int(bm.shape[1]),
        }

    contrasts = []
    for cid, a, b in CONTRASTS:
        if a not in mats or b not in mats:
            continue
        Dt = mats[a][0] - mats[b][0]
        Db = mats[a][1] - mats[b][1]
        contrasts.append({
            "id": cid,
            "arm_a": a,
            "arm_b": b,
            "target": {
                "mean": float(Dt.mean()),
                "per_seed": [float(x) for x in Dt.mean(axis=1)],
                "block_ci95": bootstrap_block_ci(Dt),
                "twoway_ci95": bootstrap_twoway_ci(Dt),
                "neg": int((Dt.mean(axis=1) < 0).sum()),
                "pos": int((Dt.mean(axis=1) > 0).sum()),
            },
            "broad": {
                "mean": float(Db.mean()),
                "per_seed": [float(x) for x in Db.mean(axis=1)],
                "block_ci95": bootstrap_block_ci(Db),
                "twoway_ci95": bootstrap_twoway_ci(Db),
                "neg": int((Db.mean(axis=1) < 0).sum()),
                "pos": int((Db.mean(axis=1) > 0).sum()),
            },
        })

    out = {"seeds": args.seeds, "completed_arms": avail, "arm_summary": arm_summary, "contrasts": contrasts}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Exp19 analyze] Saved {args.out} ({len(avail)} arms, {len(contrasts)} contrasts)", flush=True)


if __name__ == "__main__":
    main()
