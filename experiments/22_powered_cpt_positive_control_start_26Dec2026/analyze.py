#!/usr/bin/env python3
"""Analyze Experiment 22 (powered native Qwen2.5 CPT) with macro & pooled two-way CIs + paired t_2 CIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats

ARMS = [
    "token_proportional",
    "target_only_flat",
    "target_only_gzip_max_tilt4x",
    "target_only_tfidf_max_tilt4x",
    "target_only_dsir_tilt4x",
]

CONTRASTS = [
    ("P0_target_only_vs_tokprop", "target_only_flat", "token_proportional"),
    ("P1_gzip_vs_tfidf_max", "target_only_gzip_max_tilt4x", "target_only_tfidf_max_tilt4x"),
    ("P2_gzip_vs_dsir", "target_only_gzip_max_tilt4x", "target_only_dsir_tilt4x"),
    ("P3a_tfidf_max_vs_flat", "target_only_tfidf_max_tilt4x", "target_only_flat"),
    ("P3b_gzip_vs_flat", "target_only_gzip_max_tilt4x", "target_only_flat"),
    ("P3c_dsir_vs_flat", "target_only_dsir_tilt4x", "target_only_flat"),
]

BIO_BENCHES = ["pubmedqa", "medmcqa", "mmlu_biomedical"]
GEN_BENCHES = ["arc_challenge", "hellaswag"]
ALL_BENCHES = BIO_BENCHES + GEN_BENCHES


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


def bootstrap_macro_twoway_ci(bench_diffs: list[np.ndarray], n_draws: int = 20000, rng_seed: int = 0) -> list[float]:
    """Two-way (seed x benchmark-stratified item) 95% CI for macro-averaged accuracy difference."""
    rng = np.random.default_rng(rng_seed)
    ns = bench_diffs[0].shape[0]
    means = np.zeros(n_draws, dtype=np.float64)
    batch = 2000
    for start in range(0, n_draws, batch):
        b = min(batch, n_draws - start)
        s_idx = rng.integers(0, ns, size=(b, ns))
        acc = np.zeros(b, dtype=np.float64)
        for D in bench_diffs:
            nb = D.shape[1]
            b_idx = rng.integers(0, nb, size=(b, nb))
            s_means = D[s_idx].mean(axis=1)
            acc += np.take_along_axis(s_means, b_idx, axis=1).mean(axis=1)
        means[start : start + b] = acc / len(bench_diffs)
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
    ap.add_argument("--seeds", type=int, nargs="+", default=[310, 311, 312])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    avail = [a for a in ARMS if all((args.run_dir / f"{a}_seed{s}" / "downstream_preds.npz").exists() for s in args.seeds)]
    base_info = None
    if (args.run_dir / "base_unmodified" / "metrics.json").exists():
        base_info = json.loads((args.run_dir / "base_unmodified" / "metrics.json").read_text())

    arm_summary = {}
    nll_mats = {}
    pred_mats = {}
    for a in avail:
        t_rows, b_rows = [], []
        p_rows = {bn: [] for bn in ALL_BENCHES}
        toks_list, elapsed_list = [], []
        for s in args.seeds:
            cdir = args.run_dir / f"{a}_seed{s}"
            with np.load(cdir / "heldout_nll.npz", allow_pickle=False) as d:
                t_rows.append(d["target_nll"].astype(np.float64))
                b_rows.append(d["broad_nll"].astype(np.float64))
            with np.load(cdir / "downstream_preds.npz", allow_pickle=False) as d:
                for bn in ALL_BENCHES:
                    p_rows[bn].append(d[bn].astype(np.float64) * 100.0)
            met = json.loads((cdir / "metrics.json").read_text())
            toks_list.append(met["exact_qwen_tokens_trained"])
            elapsed_list.append(met["elapsed_sec"])
        nll_mats[a] = (np.vstack(t_rows), np.vstack(b_rows))
        pred_mats[a] = {bn: np.vstack(p_rows[bn]) for bn in ALL_BENCHES}
        bio_macro = float(np.mean([pred_mats[a][bn].mean() for bn in BIO_BENCHES]))
        gen_macro = float(np.mean([pred_mats[a][bn].mean() for bn in GEN_BENCHES]))
        arm_summary[a] = {
            "target_nll_mean": float(nll_mats[a][0].mean()),
            "broad_nll_mean": float(nll_mats[a][1].mean()),
            "biomedical_macro_pp": round(bio_macro, 4),
            "general_macro_pp": round(gen_macro, 4),
            "per_benchmark_pp": {bn: round(float(pred_mats[a][bn].mean()), 4) for bn in ALL_BENCHES},
            "exact_qwen_tokens_trained": int(toks_list[0]),
            "mean_elapsed_sec": round(float(np.mean(elapsed_list)), 1),
        }

    contrasts = []
    for cid, a, b in CONTRASTS:
        if a not in nll_mats or b not in nll_mats:
            continue
        Dt = nll_mats[a][0] - nll_mats[b][0]
        Db = nll_mats[a][1] - nll_mats[b][1]
        bio_diffs = [pred_mats[a][bn] - pred_mats[b][bn] for bn in BIO_BENCHES]
        gen_diffs = [pred_mats[a][bn] - pred_mats[b][bn] for bn in GEN_BENCHES]
        bio_macro_per_seed = np.mean([D.mean(axis=1) for D in bio_diffs], axis=0)
        gen_macro_per_seed = np.mean([D.mean(axis=1) for D in gen_diffs], axis=0)
        Dbio_pool = np.hstack(bio_diffs)
        Dgen_pool = np.hstack(gen_diffs)

        contrasts.append({
            "id": cid, "arm_a": a, "arm_b": b,
            "target_nll": {
                "mean": float(Dt.mean()),
                "per_seed": [float(x) for x in Dt.mean(axis=1)],
                "twoway_ci95": bootstrap_twoway_ci(Dt),
                "paired_t_ci95": paired_t_ci(Dt.mean(axis=1)),
            },
            "broad_nll": {
                "mean": float(Db.mean()),
                "per_seed": [float(x) for x in Db.mean(axis=1)],
                "twoway_ci95": bootstrap_twoway_ci(Db),
                "paired_t_ci95": paired_t_ci(Db.mean(axis=1)),
            },
            "biomedical_macro_pp": {
                "mean": float(bio_macro_per_seed.mean()),
                "per_seed": [float(x) for x in bio_macro_per_seed],
                "twoway_ci95": bootstrap_macro_twoway_ci(bio_diffs),
                "paired_t_ci95": paired_t_ci(bio_macro_per_seed),
            },
            "general_macro_pp": {
                "mean": float(gen_macro_per_seed.mean()),
                "per_seed": [float(x) for x in gen_macro_per_seed],
                "twoway_ci95": bootstrap_macro_twoway_ci(gen_diffs),
                "paired_t_ci95": paired_t_ci(gen_macro_per_seed),
            },
            "biomedical_pooled_pp": {
                "mean": float(Dbio_pool.mean()),
                "twoway_ci95": bootstrap_twoway_ci(Dbio_pool),
            },
            "general_pooled_pp": {
                "mean": float(Dgen_pool.mean()),
                "twoway_ci95": bootstrap_twoway_ci(Dgen_pool),
            },
            "per_benchmark_pp": {
                bn: {
                    "mean": float((pred_mats[a][bn] - pred_mats[b][bn]).mean()),
                    "twoway_ci95": bootstrap_twoway_ci(pred_mats[a][bn] - pred_mats[b][bn]),
                }
                for bn in ALL_BENCHES
            },
        })

    out = {
        "experiment": "22_powered_cpt_positive_control_start_26Dec2026",
        "seeds": args.seeds,
        "base_unmodified": base_info,
        "completed_arms": avail,
        "arm_summary": arm_summary,
        "contrasts": contrasts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Exp22 analyze] Saved {args.out} ({len(avail)} arms, {len(contrasts)} contrasts)", flush=True)


if __name__ == "__main__":
    main()
