#!/usr/bin/env python3
"""Analyze Experiment 17 (matched-granularity factorial + modern baselines).

Computes paired seed-bootstrap 95% CIs, exact two-sided sign tests (Holm-Bonferroni corrected
over M1-M7), two-way (seed x eval-block) pigeonhole bootstrap 95% CIs, and per-subdomain splits.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

PRIMARY_CONTRASTS = [
    ("M1", "doge_chunk_gzip_max", "doge_chunk_tfidf_max"),
    ("M2", "doge_chunk_gzip_max", "doge_chunk_dsir"),
    ("M3", "doge_chunk_gzip_max", "doge_doc_gzip_max"),
    ("M4", "doge_chunk_tfidf_max", "doge_chunk_tfidf_centroid"),
    ("M5", "doge_chunk_zstd_max", "doge_chunk_gzip_max"),
    ("M6", "doge_chunk_mi_gzip_max", "doge_chunk_gzip_max"),
    ("M7", "doge_chunk_gzip_max", "doge_chunk_dense_centroid"),
]

SECONDARY_CONTRASTS = [
    ("S_gzip_vs_doge", "doge_chunk_gzip_max", "doge"),
    ("S_tfidf_max_vs_doge", "doge_chunk_tfidf_max", "doge"),
    ("S_tfidf_cent_vs_doge", "doge_chunk_tfidf_centroid", "doge"),
    ("S_dsir_vs_doge", "doge_chunk_dsir", "doge"),
    ("S_dense_vs_doge", "doge_chunk_dense_centroid", "doge"),
    ("S_gzip_max_vs_mean", "doge_chunk_gzip_max", "doge_chunk_gzip_mean"),
    ("S_dense_vs_tfidf_cent", "doge_chunk_dense_centroid", "doge_chunk_tfidf_centroid"),
    ("S_gzip_vs_tfidf_cent", "doge_chunk_gzip_max", "doge_chunk_tfidf_centroid"),
]


def exact_sign_p(diffs: np.ndarray) -> float:
    nonzero = diffs[np.abs(diffs) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 1.0
    k = int(min((nonzero < 0).sum(), (nonzero > 0).sum()))
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, p))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bootstrap_seed_ci(diffs: np.ndarray, n_draws: int = 20000, rng_seed: int = 0) -> list[float]:
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(diffs), size=(n_draws, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def bootstrap_twoway_ci(D: np.ndarray, n_draws: int = 20000, rng_seed: int = 0) -> list[float]:
    """Two-way (seed x block) pigeonhole bootstrap 95% CI on matrix D[n_seeds, n_blocks]."""
    rng = np.random.default_rng(rng_seed)
    ns, nb = D.shape
    means = np.empty(n_draws, dtype=np.float64)
    batch = 2000
    for start in range(0, n_draws, batch):
        b = min(batch, n_draws - start)
        s_idx = rng.integers(0, ns, size=(b, ns))
        b_idx = rng.integers(0, nb, size=(b, nb))
        # D[s_idx[:, :, None], b_idx[:, None, :]] -> mean over axes (1, 2)
        # Fast equivalent: sum over resampled seeds first, then resampled blocks
        s_means = D[s_idx].mean(axis=1)  # (b, nb)
        vals = np.take_along_axis(s_means, b_idx, axis=1).mean(axis=1)
        means[start : start + b] = vals
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def load_block_matrix(run_dir: Path, arm: str, seeds: list[int], split_key: str) -> np.ndarray:
    rows = []
    for s in seeds:
        p = run_dir / f"{arm}_seed{s}" / "heldout_nll.npz"
        with np.load(p, allow_pickle=False) as d:
            arr = d[split_key].astype(np.float64)
        rows.append(arr)
    return np.vstack(rows)


def analyze_run_dir(run_dir: Path, eval_w2_path: Path, manifest_path: Path, seeds: list[int], n_draws: int = 20000) -> dict:
    with np.load(eval_w2_path, allow_pickle=False) as d:
        eval_dom = d["domain"].astype(np.int64)
        is_target = d["is_target"].astype(bool)
    manifest = json.loads(manifest_path.read_text())
    id_to_dom = {v: k for k, v in manifest["domains"].items()}
    tgt_dom_ids = sorted(np.unique(eval_dom[is_target]).tolist())

    # Discover completed arms
    completed_arms = []
    arm_means = {}
    for arm_dir in sorted(run_dir.glob("*_seed*")):
        pass
    all_arms = sorted({p.name.rsplit("_seed", 1)[0] for p in run_dir.glob("*_seed*") if (p / "metrics.json").exists()})
    for arm in all_arms:
        ok = all((run_dir / f"{arm}_seed{s}" / "metrics.json").exists() and json.loads((run_dir / f"{arm}_seed{s}" / "metrics.json").read_text()).get("status") == "complete" for s in seeds)
        if ok:
            completed_arms.append(arm)
            t_mat = load_block_matrix(run_dir, arm, seeds, "eval_window2_target_nll")
            b_mat = load_block_matrix(run_dir, arm, seeds, "eval_window2_broad_nll")
            arm_means[arm] = {
                "target_nll_mean": float(t_mat.mean()),
                "broad_nll_mean": float(b_mat.mean()),
                "n_seeds": len(seeds),
                "n_target_blocks": int(t_mat.shape[1]),
                "n_broad_blocks": int(b_mat.shape[1]),
            }

    def eval_contrast(cid: str, arm_a: str, arm_b: str) -> dict | None:
        if arm_a not in completed_arms or arm_b not in completed_arms:
            return None
        ta = load_block_matrix(run_dir, arm_a, seeds, "eval_window2_target_nll")
        tb = load_block_matrix(run_dir, arm_b, seeds, "eval_window2_target_nll")
        ba = load_block_matrix(run_dir, arm_a, seeds, "eval_window2_broad_nll")
        bb = load_block_matrix(run_dir, arm_b, seeds, "eval_window2_broad_nll")

        Dt = ta - tb
        Db = ba - bb
        dt_seed = Dt.mean(axis=1)
        db_seed = Db.mean(axis=1)

        # Per-subdomain breakdown on target blocks
        tgt_doms_vec = eval_dom[is_target]
        subdomains = {}
        for did in tgt_dom_ids:
            m = tgt_doms_vec == did
            Dsub = Dt[:, m]
            dsub_seed = Dsub.mean(axis=1)
            subdomains[id_to_dom[did]] = {
                "n_blocks": int(m.sum()),
                "mean": float(dsub_seed.mean()),
                "seed_ci95": bootstrap_seed_ci(dsub_seed, n_draws=n_draws, rng_seed=0),
                "twoway_ci95": bootstrap_twoway_ci(Dsub, n_draws=n_draws, rng_seed=0),
                "neg": int((dsub_seed < 0).sum()),
                "pos": int((dsub_seed > 0).sum()),
            }

        return {
            "id": cid,
            "arm_a": arm_a,
            "arm_b": arm_b,
            "target": {
                "mean": float(dt_seed.mean()),
                "seed_ci95": bootstrap_seed_ci(dt_seed, n_draws=n_draws, rng_seed=0),
                "twoway_ci95": bootstrap_twoway_ci(Dt, n_draws=n_draws, rng_seed=0),
                "neg": int((dt_seed < 0).sum()),
                "pos": int((dt_seed > 0).sum()),
                "sign_p": exact_sign_p(dt_seed),
            },
            "broad": {
                "mean": float(db_seed.mean()),
                "seed_ci95": bootstrap_seed_ci(db_seed, n_draws=n_draws, rng_seed=0),
                "twoway_ci95": bootstrap_twoway_ci(Db, n_draws=n_draws, rng_seed=0),
                "neg": int((db_seed < 0).sum()),
                "pos": int((db_seed > 0).sum()),
            },
            "subdomains": subdomains,
        }

    prim = [c for c in (eval_contrast(cid, a, b) for cid, a, b in PRIMARY_CONTRASTS) if c is not None]
    if prim:
        holm_p = holm_adjust([c["target"]["sign_p"] for c in prim])
        for c, hp in zip(prim, holm_p):
            c["target"]["holm_sign_p"] = hp
    sec = [c for c in (eval_contrast(cid, a, b) for cid, a, b in SECONDARY_CONTRASTS) if c is not None]

    return {
        "completed_arms": completed_arms,
        "seeds": seeds,
        "arm_means": arm_means,
        "primary_contrasts": prim,
        "secondary_contrasts": sec,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--eval-w2", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(106, 114)))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=20000)
    args = ap.parse_args()

    res = analyze_run_dir(args.run_dir, args.eval_w2, args.manifest, args.seeds, n_draws=args.draws)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[Exp17 analyze] Saved {args.out} ({len(res['completed_arms'])} arms, {len(res['primary_contrasts'])} primary contrasts)", flush=True)


if __name__ == "__main__":
    main()
