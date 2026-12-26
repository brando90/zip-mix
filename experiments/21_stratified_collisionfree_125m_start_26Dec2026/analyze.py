#!/usr/bin/env python3
"""Analyze Experiment 21 (stratified, collision-free 124M scale-up across PubMed and Legal)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats

ARMS = [
    "doge",
    "doge_chunk_gzip_max_tilt4x",
    "doge_chunk_tfidf_max_tilt4x",
    "doge_chunk_tfidf_centroid_tilt4x",
    "doge_chunk_dsir_tilt4x",
]

CONTRASTS = [
    ("U1_gzip_vs_tfidf_max", "doge_chunk_gzip_max_tilt4x", "doge_chunk_tfidf_max_tilt4x"),
    ("U2_gzip_vs_tfidf_cent", "doge_chunk_gzip_max_tilt4x", "doge_chunk_tfidf_centroid_tilt4x"),
    ("U3_gzip_vs_dsir", "doge_chunk_gzip_max_tilt4x", "doge_chunk_dsir_tilt4x"),
    ("U4_gzip_vs_doge", "doge_chunk_gzip_max_tilt4x", "doge"),
    ("U5_tfidf_max_vs_doge", "doge_chunk_tfidf_max_tilt4x", "doge"),
    ("U6_dsir_vs_doge", "doge_chunk_dsir_tilt4x", "doge"),
    ("U7_tfidf_cent_vs_doge", "doge_chunk_tfidf_centroid_tilt4x", "doge"),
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


def paired_t_ci(per_seed: np.ndarray) -> list[float]:
    n = len(per_seed)
    m = float(np.mean(per_seed))
    se = float(np.std(per_seed, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    if se == 0.0:
        return [m, m]
    lo, hi = stats.t.interval(0.95, df=n - 1, loc=m, scale=se)
    return [float(lo), float(hi)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--target", type=str, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[210, 211, 212, 213, 214])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    avail = [a for a in ARMS if all((args.run_dir / f"{a}_seed{s}" / "heldout_nll.npz").exists() for s in args.seeds)]
    arm_summary = {}
    mats = {}
    mixture_audit = {}

    for a in avail:
        t_rows, b_rows = [], []
        tilt_ratios = []
        dom_counts_by_seed = {}
        elapsed = []
        for s in args.seeds:
            cdir = args.run_dir / f"{a}_seed{s}"
            with np.load(cdir / "heldout_nll.npz", allow_pickle=False) as d:
                t_rows.append(d["target_nll"].astype(np.float64))
                b_rows.append(d["broad_nll"].astype(np.float64))
            mix = json.loads((cdir / "mixture.json").read_text())
            met = json.loads((cdir / "metrics.json").read_text())
            assert mix["repetition_rate"] == 0.0
            dom_counts_by_seed[str(s)] = mix["domain_counts_trained"]
            tilt_ratios.append(mix["realized_top_vs_bottom_decile_ratio"])
            elapsed.append(met["elapsed_sec"])
        tm, bm = np.vstack(t_rows), np.vstack(b_rows)
        mats[a] = (tm, bm)
        arm_summary[a] = {
            "target_nll_mean": float(tm.mean()),
            "target_nll_per_seed": [float(x) for x in tm.mean(axis=1)],
            "broad_nll_mean": float(bm.mean()),
            "broad_nll_per_seed": [float(x) for x in bm.mean(axis=1)],
            "n_target_blocks": int(tm.shape[1]),
            "n_broad_blocks": int(bm.shape[1]),
            "mean_elapsed_sec": round(float(np.mean(elapsed)), 1),
        }
        mixture_audit[a] = {
            "domain_counts_seed0": dom_counts_by_seed[str(args.seeds[0])],
            "mean_decile_ratio_by_domain": {
                d: round(float(np.mean([r[d] for r in tilt_ratios])), 3) for d in tilt_ratios[0]
            },
        }

    # Verify exact domain-count parity across all arms per seed
    exact_parity = True
    for s in args.seeds:
        c0 = json.loads((args.run_dir / f"{avail[0]}_seed{s}" / "mixture.json").read_text())["domain_counts_trained"]
        for a in avail[1:]:
            ca = json.loads((args.run_dir / f"{a}_seed{s}" / "mixture.json").read_text())["domain_counts_trained"]
            if ca != c0:
                exact_parity = False

    contrasts = []
    for cid, a, b in CONTRASTS:
        if a not in mats or b not in mats:
            continue
        Dt = mats[a][0] - mats[b][0]
        Db = mats[a][1] - mats[b][1]
        pst = Dt.mean(axis=1)
        psb = Db.mean(axis=1)
        contrasts.append({
            "id": cid,
            "arm_a": a,
            "arm_b": b,
            "target": {
                "mean": float(Dt.mean()),
                "per_seed": [float(x) for x in pst],
                "twoway_ci95": bootstrap_twoway_ci(Dt),
                "paired_t_ci95": paired_t_ci(pst),
                "neg": int((pst < 0).sum()),
                "pos": int((pst > 0).sum()),
            },
            "broad": {
                "mean": float(Db.mean()),
                "per_seed": [float(x) for x in psb],
                "twoway_ci95": bootstrap_twoway_ci(Db),
                "paired_t_ci95": paired_t_ci(psb),
                "neg": int((psb < 0).sum()),
                "pos": int((psb > 0).sum()),
            },
        })

    out = {
        "experiment": "21_stratified_collisionfree_125m_start_26Dec2026",
        "target": args.target,
        "seeds": args.seeds,
        "completed_arms": avail,
        "exact_domain_count_parity_across_arms": exact_parity,
        "arm_summary": arm_summary,
        "mixture_audit": mixture_audit,
        "contrasts": contrasts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Exp21 analyze {args.target}] Saved {args.out} ({len(avail)} arms, parity={exact_parity})", flush=True)


if __name__ == "__main__":
    main()
