#!/usr/bin/env python3
"""Analyze Experiment 20 (non-repeating CPT + downstream MCQ benchmarks) with two-way (seed x item) CIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

CONTRASTS = [
    ("D1_gzip_vs_tfidf", "doge_chunk_gzip_tilt4x", "doge_chunk_tfidf_tilt4x"),
    ("D2_gzip_vs_dsir", "doge_chunk_gzip_tilt4x", "doge_chunk_dsir_tilt4x"),
    ("D3a_tfidf_vs_doge", "doge_chunk_tfidf_tilt4x", "doge"),
    ("D3b_gzip_vs_doge", "doge_chunk_gzip_tilt4x", "doge"),
    ("D3c_dsir_vs_doge", "doge_chunk_dsir_tilt4x", "doge"),
    ("D4_doge_vs_tokprop", "doge", "token_proportional"),
]
BENCHMARKS = ["pubmedqa", "medmcqa", "mmlu_biomedical", "arc_challenge", "hellaswag"]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[300, 301, 302])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    arms = ["token_proportional", "doge", "doge_chunk_gzip_tilt4x", "doge_chunk_tfidf_tilt4x", "doge_chunk_dsir_tilt4x"]
    avail = [a for a in arms if all((args.run_dir / f"{a}_seed{s}" / "downstream_preds.npz").exists() for s in args.seeds)]

    base_info = None
    if (args.run_dir / "base_unmodified" / "metrics.json").exists():
        base_info = json.loads((args.run_dir / "base_unmodified" / "metrics.json").read_text())

    arm_summary = {}
    nll_mats = {}
    pred_mats = {}
    for a in avail:
        t_rows, b_rows = [], []
        p_rows = {bn: [] for bn in BENCHMARKS}
        for s in args.seeds:
            with np.load(args.run_dir / f"{a}_seed{s}" / "heldout_nll.npz", allow_pickle=False) as d:
                t_rows.append(d["target_nll"].astype(np.float64))
                b_rows.append(d["broad_nll"].astype(np.float64))
            with np.load(args.run_dir / f"{a}_seed{s}" / "downstream_preds.npz", allow_pickle=False) as d:
                for bn in BENCHMARKS:
                    p_rows[bn].append(d[bn].astype(np.float64) * 100.0)
        nll_mats[a] = (np.vstack(t_rows), np.vstack(b_rows))
        pred_mats[a] = {bn: np.vstack(p_rows[bn]) for bn in BENCHMARKS}
        bio_pp = float(np.mean([pred_mats[a][bn].mean() for bn in ["pubmedqa", "medmcqa", "mmlu_biomedical"]]))
        gen_pp = float(np.mean([pred_mats[a][bn].mean() for bn in ["arc_challenge", "hellaswag"]]))
        arm_summary[a] = {
            "target_nll_mean": float(nll_mats[a][0].mean()),
            "broad_nll_mean": float(nll_mats[a][1].mean()),
            "biomedical_macro_pp": round(bio_pp, 4),
            "general_macro_pp": round(gen_pp, 4),
            "per_benchmark_pp": {bn: round(float(pred_mats[a][bn].mean()), 4) for bn in BENCHMARKS},
        }

    contrasts = []
    for cid, a, b in CONTRASTS:
        if a not in nll_mats or b not in nll_mats:
            continue
        Dt = nll_mats[a][0] - nll_mats[b][0]
        Db = nll_mats[a][1] - nll_mats[b][1]
        # Pooled item matrix for biomedical (3089 items) and general (2172 items)
        bio_a = np.hstack([pred_mats[a][bn] for bn in ["pubmedqa", "medmcqa", "mmlu_biomedical"]])
        bio_b = np.hstack([pred_mats[b][bn] for bn in ["pubmedqa", "medmcqa", "mmlu_biomedical"]])
        gen_a = np.hstack([pred_mats[a][bn] for bn in ["arc_challenge", "hellaswag"]])
        gen_b = np.hstack([pred_mats[b][bn] for bn in ["arc_challenge", "hellaswag"]])
        Dbio = bio_a - bio_b
        Dgen = gen_a - gen_b

        contrasts.append({
            "id": cid, "arm_a": a, "arm_b": b,
            "target_nll": {"mean": float(Dt.mean()), "twoway_ci95": bootstrap_twoway_ci(Dt)},
            "broad_nll": {"mean": float(Db.mean()), "twoway_ci95": bootstrap_twoway_ci(Db)},
            "biomedical_pooled_pp": {"mean": float(Dbio.mean()), "twoway_ci95": bootstrap_twoway_ci(Dbio)},
            "general_pooled_pp": {"mean": float(Dgen.mean()), "twoway_ci95": bootstrap_twoway_ci(Dgen)},
            "per_benchmark_pp": {
                bn: {"mean": float((pred_mats[a][bn] - pred_mats[b][bn]).mean()), "twoway_ci95": bootstrap_twoway_ci(pred_mats[a][bn] - pred_mats[b][bn])}
                for bn in BENCHMARKS
            },
        })

    out = {"seeds": args.seeds, "base_unmodified": base_info, "completed_arms": avail, "arm_summary": arm_summary, "contrasts": contrasts}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Exp20 analyze] Saved {args.out} ({len(avail)} arms, {len(contrasts)} contrasts)", flush=True)


if __name__ == "__main__":
    main()
