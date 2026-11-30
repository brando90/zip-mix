#!/usr/bin/env python3
"""Fixed 1,024-byte UTF-8 window control for Experiment 02 (Q2 & Q5).

Uses cached corpora in ../data_cache/ and the frozen reference strings in
../results/val_suite_manifest_seed42.json so zero network calls or Hugging Face
streaming dependencies are needed. Keeps Phase 3-4 results untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import lz4.frame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXPT_V2_DIR = Path(__file__).resolve().parent
EXP02_DIR = EXPT_V2_DIR.parent
SCRIPTS_DIR = EXP02_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
import prior_core as pc  # noqa: E402

WINDOW_BYTES = 1024
PARTITION_SEED = 20261129
DRAWS = (0, 1, 2)
DOCS_PER_DRAW = 5000
CORPORA = ("fineweb_edu", "dclm", "pile")
CR_AXES = ("cr_lz4_win", "cr_lz4_full")
SUITE_LABEL = {
    "mmlu": "MMLU validation",
    "gsm8k": "GSM8K train questions",
    "arc": "ARC-Challenge validation",
}
AGG_LABEL = {
    "zipfit_mean": "ZIP-FIT mean similarity",
    "zipmix_max": "Zip-Mix maximum similarity",
}

_PREPARED = None


def _init_worker(prepared):
    global _PREPARED
    _PREPARED = prepared


def _score_one_fixed(item: tuple[bytes, int]):
    win, full_len = item
    if len(win) != WINDOW_BYTES:
        raise ValueError(f"Expected {WINDOW_BYTES}-byte window, got {len(win)}")
    cr_win = len(lz4.frame.compress(win)) / float(WINDOW_BYTES)
    sc = pc.score_one(win, _PREPARED, level=pc.GZIP_LEVEL, ks=(50, 100))
    sc["cr_lz4_win"] = cr_win
    sc["cr_gzip_win"] = sc["cr_gzip"]
    sc["window_bytes"] = len(win)
    sc["full_byte_length"] = full_len
    return sc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_references(manifest_path: Path) -> dict[str, list[dict]]:
    payload = json.loads(manifest_path.read_text())
    return payload["suites"]


def run_positive_controls(refs: dict[str, list[dict]]) -> dict:
    mmlu = refs["mmlu"]
    gap = pc.control_gap(
        mmlu[0]["text"].encode("utf-8"),
        [mmlu[i]["text"].encode("utf-8") for i in range(1, min(8, len(mmlu)))],
    )
    if not (gap["max_beats_mean"] and gap["copy_beats_noise"] and gap["pos_max"] > 0.5):
        raise RuntimeError(f"Positive control failed: {gap}")
    return gap


def sample_disjoint_draws(
    df: pd.DataFrame,
    n_draws: int = len(DRAWS),
    n_per_draw: int = DOCS_PER_DRAW,
    seed: int = PARTITION_SEED,
    window_bytes: int = WINDOW_BYTES,
) -> list[pd.DataFrame]:
    """Deterministically sort by doc_id, filter >= window_bytes, and split into disjoint draws."""
    ordered = df.sort_values("doc_id", kind="mergesort").reset_index(drop=True)
    raws = [("" if t is None else str(t)).encode("utf-8") for t in ordered["text"].tolist()]
    keep_idx = [i for i, r in enumerate(raws) if len(r) >= window_bytes]
    need = n_draws * n_per_draw
    if len(keep_idx) < need:
        raise ValueError(f"Need {need} eligible docs (>= {window_bytes} B), found {len(keep_idx)}")
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(np.asarray(keep_idx, dtype=np.int64))[:need]
    draws = []
    for d in range(n_draws):
        sub_idx = chosen[d * n_per_draw : (d + 1) * n_per_draw]
        sub = ordered.iloc[sub_idx].copy().reset_index(drop=True)
        draws.append(sub)
    return draws


def score_draw_rows(
    corpus: str,
    draw_id: int,
    df_draw: pd.DataFrame,
    prepared,
    workers: int,
    window_bytes: int = WINDOW_BYTES,
) -> tuple[pd.DataFrame, float]:
    items = []
    cr_full_list = []
    domains = []
    doc_ids = []
    for rec in df_draw.itertuples(index=False):
        raw = ("" if rec.text is None else str(rec.text)).encode("utf-8")
        if len(raw) < window_bytes:
            raise ValueError(f"Document {rec.doc_id} shorter than {window_bytes} bytes")
        win = raw[:window_bytes]
        cr_full = len(lz4.frame.compress(raw)) / float(len(raw))
        items.append((win, len(raw)))
        cr_full_list.append(cr_full)
        domains.append(str(rec.domain) if rec.domain is not None else corpus)
        doc_ids.append(str(rec.doc_id))

    t0 = time.perf_counter()
    if workers <= 1:
        _init_worker(prepared)
        scored = [_score_one_fixed(it) for it in items]
    else:
        chunksize = max(1, len(items) // (workers * 4))
        with Pool(processes=workers, initializer=_init_worker, initargs=(prepared,)) as pool:
            scored = pool.map(_score_one_fixed, items, chunksize=chunksize)
    elapsed = time.perf_counter() - t0

    rows = []
    for doc_id, dom, cr_full, sc in zip(doc_ids, domains, cr_full_list, scored):
        row = {
            "doc_id": doc_id,
            "corpus": corpus,
            "draw": draw_id,
            "domain": dom,
            "window_bytes": sc["window_bytes"],
            "full_byte_length": sc["full_byte_length"],
            "cr_lz4_win": sc["cr_lz4_win"],
            "cr_lz4_full": cr_full,
            "cr_gzip_win": sc["cr_gzip_win"],
            "gzip_clen_win": sc["gzip_clen"],
        }
        for key, val in sc.items():
            if key not in ("gzip_clen", "cr_gzip", "cr_lz4_win", "cr_gzip_win", "window_bytes", "full_byte_length"):
                row[key] = val
        rows.append(row)
    return pd.DataFrame(rows), elapsed


def score_column(aggregation: str, suite: str, k: int | None = None) -> str:
    prefix = pc.AGG_COLUMN[aggregation]
    return f"{prefix}_{suite}" if k is None else f"{prefix}_{suite}_k{k}"


def compute_bucket_rows(frame: pd.DataFrame, cr_axis: str, k: int | None = None) -> list[dict]:
    buckets = pc.assign_p7_array(frame[cr_axis].to_numpy())
    share = pc.population_share(buckets)
    counts = pc.bucket_counts(buckets)
    rows = []
    for suite in pc.SUITES:
        for aggregation in pc.AGGREGATIONS:
            col = score_column(aggregation, suite, k)
            if col not in frame.columns:
                continue
            scores = frame[col].to_numpy(dtype=float)
            alpha = pc.alignment_prior(scores, buckets)
            excess = pc.excess_weight(alpha, share)
            means, _ = pc.mean_by_bucket(scores, buckets)
            for b in range(pc.N_BUCKETS):
                rows.append({
                    "cr_axis": cr_axis,
                    "corpus": str(frame["corpus"].iloc[0]),
                    "draw": int(frame["draw"].iloc[0]),
                    "suite": suite,
                    "aggregation": aggregation,
                    "k": 200 if k is None else k,
                    "bucket": pc.P7_NAMES[b],
                    "bucket_index": b,
                    "interval": pc.P7_INTERVALS[b],
                    "n": int(counts[b]),
                    "population_share": float(share[b]),
                    "alpha": float(alpha[b]),
                    "excess": float(excess[b]),
                    "mean_score": float(means[b]),
                    "n_docs": int(len(frame)),
                })
    return rows


def analyze_frame(
    frame: pd.DataFrame,
    cr_axis: str,
    n_perm: int = pc.PERMUTATIONS,
    n_boot: int = pc.BOOTSTRAP,
) -> list[dict]:
    cr = frame[cr_axis].to_numpy(dtype=float)
    buckets = pc.assign_p7_array(cr)
    full_len = frame["full_byte_length"].to_numpy(dtype=float)
    cr_gzip = frame["cr_gzip_win"].to_numpy(dtype=float)
    rows = []
    for suite in pc.SUITES:
        neg_frac = float(frame[f"n_neg_{suite}"].sum() / frame[f"n_sim_{suite}"].sum())
        for aggregation in pc.AGGREGATIONS:
            col = score_column(aggregation, suite)
            scores = frame[col].to_numpy(dtype=float)
            summary = pc.summarize_scores(
                scores, buckets, full_len, cr, cr_gzip=cr_gzip, n_perm=n_perm, n_boot=n_boot
            )
            rows.append({
                "cr_axis": cr_axis,
                "corpus": str(frame["corpus"].iloc[0]),
                "draw": int(frame["draw"].iloc[0]),
                "suite": suite,
                "aggregation": aggregation,
                "n": summary["n"],
                "n_mid": summary["n_mid"],
                "n_high": summary["n_high"],
                "pop_mid": summary["pop_mid"],
                "pop_high": summary["pop_high"],
                "alpha_mid": summary["alpha_mid"],
                "alpha_high": summary["alpha_high"],
                "excess_mid": summary["excess_mid"],
                "perm_excess_p": summary["perm_excess_p"],
                "boot_excess_lo": summary["boot_excess_lo"],
                "boot_excess_hi": summary["boot_excess_hi"],
                "mean_mid": summary["mean_mid"],
                "mean_high": summary["mean_high"],
                "mean_diff": summary["mean_diff"],
                "perm_diff_p": summary["perm_diff_p"],
                "boot_diff_lo": summary["boot_diff_lo"],
                "boot_diff_hi": summary["boot_diff_hi"],
                "spearman_score_cr": summary["spearman_score_cr"],
                "spearman_full_len_score": summary["spearman_length_score"],
                "spearman_full_len_cr": summary["spearman_length_cr"],
                "partial_pearson": summary["partial_pearson_score_cr_length"],
                "partial_spearman": summary["partial_spearman_score_cr_length"],
                "spearman_lz4_gzip_win": summary["spearman_lz4_gzip"],
                "neg_similarity_fraction": neg_frac,
                "length_control": summary["length_control"],
                "pass_A": summary["pass_A"],
                "pass_B": summary["pass_B"],
                "pass_C": summary["pass_C"],
            })
    return rows


def group_flags(tests: pd.DataFrame, cr_axis: str, aggregation: str) -> list[dict]:
    part = tests[(tests["cr_axis"] == cr_axis) & (tests["aggregation"] == aggregation)]
    groups = []
    for corpus in CORPORA:
        for suite in pc.SUITES:
            sub = part[(part["corpus"] == corpus) & (part["suite"] == suite)]
            by_draw = {int(r.draw): r for r in sub.itertuples(index=False)}
            present = [d for d in DRAWS if d in by_draw]
            fa = [bool(by_draw[d].pass_A) for d in present]
            fb = [bool(by_draw[d].pass_B) for d in present]
            fc = [bool(by_draw[d].pass_C) for d in present]
            groups.append({
                "cr_axis": cr_axis,
                "corpus": corpus,
                "suite": suite,
                "aggregation": aggregation,
                "n_draws_present": len(present),
                "A": pc.criterion_majority(fa) if fa else "missing_draw",
                "B": pc.criterion_majority(fb) if fb else "missing_draw",
                "C": pc.criterion_majority(fc) if fc else "missing_draw",
                "excess_min": float(sub["excess_mid"].min()) if len(sub) else float("nan"),
                "excess_max": float(sub["excess_mid"].max()) if len(sub) else float("nan"),
                "diff_min": float(sub["mean_diff"].min()) if len(sub) else float("nan"),
                "diff_max": float(sub["mean_diff"].max()) if len(sub) else float("nan"),
                "sp_full_len_min": float(sub["spearman_full_len_score"].min()) if len(sub) else float("nan"),
                "sp_full_len_max": float(sub["spearman_full_len_score"].max()) if len(sub) else float("nan"),
            })
    return groups


def headline(groups: list[dict]) -> dict:
    complete = [g for g in groups if g["n_draws_present"] == len(DRAWS)]
    if len(complete) < 9:
        return {"call": "incomplete", "n_complete": len(complete), "n_ab": 0, "n_abc": 0}
    ab = [g for g in complete if g["A"] == "pass" and g["B"] == "pass"]
    abc = [g for g in ab if g["C"] == "pass"]
    per_ab = {c: sum(1 for g in ab if g["corpus"] == c) for c in CORPORA}
    per_abc = {c: sum(1 for g in abc if g["corpus"] == c) for c in CORPORA}
    if all(per_abc[c] >= 2 for c in CORPORA):
        call = "supported"
    elif len(ab) <= 4:
        call = "not_supported"
    elif all(per_ab[c] >= 2 for c in CORPORA):
        call = "length_confounded"
    else:
        call = "mixed"
    return {
        "call": call,
        "n_complete": 9,
        "n_ab": len(ab),
        "n_abc": len(abc),
        "per_corpus_ab": per_ab,
        "per_corpus_abc": per_abc,
    }


def compute_cross_suite(frames: dict[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    rows = []
    pairs = (("mmlu", "gsm8k"), ("mmlu", "arc"), ("gsm8k", "arc"))
    for (corpus, draw), frame in sorted(frames.items()):
        for agg, prefix in (("zipfit_mean", "s_mean"), ("zipmix_max", "s_max")):
            for a, b in pairs:
                r, p = pc.spearman(frame[f"{prefix}_{a}"], frame[f"{prefix}_{b}"])
                rows.append({
                    "corpus": corpus,
                    "draw": draw,
                    "aggregation": agg,
                    "suite_a": a,
                    "suite_b": b,
                    "spearman": r,
                    "spearman_p": p,
                    "n": len(frame),
                })
    return pd.DataFrame(rows)


def compute_pile_domain_means(frames: dict[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    pile_all = pd.concat([f for (c, _), f in sorted(frames.items()) if c == "pile"], ignore_index=True)
    rows = []
    for dom, part in pile_all.groupby("domain", sort=True):
        row = {
            "domain": dom,
            "n_docs": int(len(part)),
            "mean_cr_lz4_win": float(part["cr_lz4_win"].mean()),
            "mean_cr_lz4_full": float(part["cr_lz4_full"].mean()),
        }
        for agg, prefix in (("zipfit_mean", "s_mean"), ("zipmix_max", "s_max")):
            for suite in pc.SUITES:
                row[f"{agg}_{suite}_mean"] = float(part[f"{prefix}_{suite}"].mean())
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("zipfit_mean_mmlu_mean", ascending=False).reset_index(drop=True)
    return df


def generate_figures(
    bucket_df: pd.DataFrame,
    cross_df: pd.DataFrame,
    pile_dom_df: pd.DataFrame,
    fig_dir: Path,
):
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"mmlu": "#0072B2", "gsm8k": "#E69F00", "arc": "#009E73"}

    # 1. Bucket mean similarities on cr_lz4_win
    part = bucket_df[(bucket_df["cr_axis"] == "cr_lz4_win") & (bucket_df["aggregation"] == "zipfit_mean") & (bucket_df["k"] == 200)]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), sharey=True)
    for ax, corpus in zip(axes, CORPORA):
        for suite in pc.SUITES:
            sub = part[(part["corpus"] == corpus) & (part["suite"] == suite)]
            xs = np.arange(pc.N_BUCKETS)
            ys, lo, hi = [], [], []
            for b in range(pc.N_BUCKETS):
                vals = sub[sub["bucket_index"] == b]["mean_score"].dropna().to_numpy()
                ys.append(vals.mean() if len(vals) else np.nan)
                lo.append(vals.min() if len(vals) else np.nan)
                hi.append(vals.max() if len(vals) else np.nan)
            ax.plot(xs, ys, marker="o", color=colors[suite], label=SUITE_LABEL[suite])
            ax.fill_between(xs, lo, hi, color=colors[suite], alpha=0.15)
        ax.set_xticks(range(pc.N_BUCKETS), pc.P7_NAMES)
        ax.set_title(corpus)
        ax.set_xlabel("P7 bucket (windowed LZ4 CR, 1,024 B)")
        ax.grid(True)
    axes[0].set_ylabel("ZIP-FIT mean similarity (1 - gzip NCD)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Fixed 1,024-byte window: ZIP-FIT mean similarity across P7 buckets (3 disjoint 5,000-doc draws)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fixed1024_zipfit_mean_by_bucket.png", dpi=150)
    plt.close(fig)

    # 2. Excess weight bar chart for MMLU on cr_lz4_win
    sub_ex = part[part["suite"] == "mmlu"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.6), sharey=True)
    for ax, corpus in zip(axes, CORPORA):
        sub = sub_ex[sub_ex["corpus"] == corpus]
        xs = np.arange(pc.N_BUCKETS)
        ys, lo, hi = [], [], []
        for b in range(pc.N_BUCKETS):
            vals = sub[sub["bucket_index"] == b]["excess"].dropna().to_numpy()
            ys.append(vals.mean() if len(vals) else np.nan)
            lo.append(vals.min() if len(vals) else np.nan)
            hi.append(vals.max() if len(vals) else np.nan)
        ax.bar(xs, ys, color="#0072B2", alpha=0.85)
        ax.vlines(xs, lo, hi, color="black", linewidth=1.1)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(xs, pc.P7_NAMES)
        ax.set_title(corpus)
        ax.set_xlabel("P7 bucket (cr_lz4_win)")
        ax.grid(True)
    axes[0].set_ylabel("Excess weight (alpha - doc share)\nZIP-FIT MMLU, 1,024 B")
    fig.suptitle("Fixed 1,024-byte window: excess weight over document share (vertical line = range across 3 draws)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fixed1024_zipfit_excess_mmlu.png", dpi=150)
    plt.close(fig)

    # 3. Q5 Retargetability: cross-suite Spearman & Pile domain means
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4))
    zcross = cross_df[cross_df["aggregation"] == "zipfit_mean"]
    pair_labels = ["MMLU vs GSM8K", "MMLU vs ARC", "GSM8K vs ARC"]
    pair_keys = [("mmlu", "gsm8k"), ("mmlu", "arc"), ("gsm8k", "arc")]
    width = 0.25
    x = np.arange(len(pair_keys))
    for i, corpus in enumerate(CORPORA):
        vals = [
            zcross[(zcross["corpus"] == corpus) & (zcross["suite_a"] == a) & (zcross["suite_b"] == b)]["spearman"].mean()
            for a, b in pair_keys
        ]
        ax1.bar(x + (i - 1) * width, vals, width=width, label=corpus)
    ax1.set_xticks(x, pair_labels)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Spearman rank correlation across documents")
    ax1.set_title("Cross-reference correlation at fixed 1,024 bytes (ZIP-FIT)")
    ax1.legend(fontsize=8)
    ax1.grid(True)

    dom_top = pile_dom_df[pile_dom_df["n_docs"] >= 50].copy()
    yx = np.arange(len(dom_top))
    for suite in pc.SUITES:
        ax2.scatter(dom_top[f"zipfit_mean_{suite}_mean"], yx, label=SUITE_LABEL[suite], color=colors[suite], s=42)
    ax2.set_yticks(yx, dom_top["domain"])
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean ZIP-FIT similarity (1 - gzip NCD)")
    ax2.set_title("The Pile (15,000 fixed 1,024-B docs): domain mean by suite")
    ax2.legend(fontsize=8)
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fixed1024_cross_suite_and_pile_domains.png", dpi=150)
    plt.close(fig)


def run_all(
    cache_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    workers: int = 8,
    n_per_draw: int = DOCS_PER_DRAW,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    refs = load_frozen_references(manifest_path)
    controls = run_positive_controls(refs)
    prepared = pc.prepare_suites({name: [it["text"] for it in items] for name, items in refs.items()}, pc.GZIP_LEVEL)

    t0 = time.perf_counter()
    frames: dict[tuple[str, int], pd.DataFrame] = {}
    meta_records = []
    source_hashes = {"val_suite_manifest_seed42.json": sha256_file(manifest_path)}

    for corpus in CORPORA:
        pq_path = cache_dir / f"{corpus}_texts.parquet"
        source_hashes[pq_path.name] = sha256_file(pq_path)
        raw_df = pd.read_parquet(pq_path)
        draws = sample_disjoint_draws(raw_df, n_draws=len(DRAWS), n_per_draw=n_per_draw, seed=PARTITION_SEED)
        # Disjointness invariant across draws
        seen_ids = set()
        for draw_id, dframe in enumerate(draws):
            ids = set(dframe["doc_id"].tolist())
            if ids & seen_ids:
                raise AssertionError(f"Overlap across draws in {corpus}")
            seen_ids.update(ids)
            out_csv = output_dir / f"fixed1024_{corpus}_draw{draw_id}.csv"
            if out_csv.exists():
                scored_df = pd.read_csv(out_csv)
            else:
                scored_df, score_sec = score_draw_rows(corpus, draw_id, dframe, prepared, workers=workers)
                scored_df.to_csv(out_csv, index=False, float_format="%.8f")
                meta_records.append({
                    "corpus": corpus,
                    "draw": draw_id,
                    "n_docs": int(len(scored_df)),
                    "score_seconds": float(score_sec),
                    "window_bytes": WINDOW_BYTES,
                })
            frames[(corpus, draw_id)] = scored_df

    bucket_rows = []
    test_rows = []
    for key in sorted(frames):
        frame = frames[key]
        for cr_axis in CR_AXES:
            bucket_rows.extend(compute_bucket_rows(frame, cr_axis=cr_axis))
            for k in (50, 100):
                bucket_rows.extend(compute_bucket_rows(frame, cr_axis=cr_axis, k=k))
            test_rows.extend(analyze_frame(frame, cr_axis=cr_axis))

    bucket_df = pd.DataFrame(bucket_rows)
    tests_df = pd.DataFrame(test_rows)
    cross_df = compute_cross_suite(frames)
    pile_dom_df = compute_pile_domain_means(frames)

    bucket_df.to_csv(output_dir / "bucket_table.csv", index=False, float_format="%.8f")
    tests_df.to_csv(output_dir / "tests.csv", index=False, float_format="%.8f")
    cross_df.to_csv(output_dir / "cross_suite.csv", index=False, float_format="%.8f")
    pile_dom_df.to_csv(output_dir / "pile_domain_means.csv", index=False, float_format="%.8f")

    groups_all = {}
    calls = {}
    for cr_axis in CR_AXES:
        groups_all[cr_axis] = {}
        calls[cr_axis] = {}
        for agg in pc.AGGREGATIONS:
            grps = group_flags(tests_df, cr_axis, agg)
            groups_all[cr_axis][agg] = grps
            calls[cr_axis][agg] = headline(grps)

    decision = {
        "window_bytes": WINDOW_BYTES,
        "docs_per_draw": n_per_draw,
        "n_draws": len(DRAWS),
        "total_docs_scored": len(DRAWS) * n_per_draw * len(CORPORA),
        "partition_seed": PARTITION_SEED,
        "wall_seconds": time.perf_counter() - t0,
        "source_sha256": source_hashes,
        "controls": controls,
        "calls": calls,
        "groups": groups_all,
        "scoring_timings": meta_records,
    }
    (output_dir / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    generate_figures(bucket_df, cross_df, pile_dom_df, fig_dir)
    return decision


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=EXP02_DIR / "data_cache")
    ap.add_argument("--manifest", type=Path, default=EXP02_DIR / "results" / "val_suite_manifest_seed42.json")
    ap.add_argument("--output-dir", type=Path, default=EXPT_V2_DIR / "results")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--docs-per-draw", type=int, default=DOCS_PER_DRAW)
    args = ap.parse_args()
    decision = run_all(
        cache_dir=args.cache_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        workers=args.workers,
        n_per_draw=args.docs_per_draw,
    )
    print(json.dumps({"wall_seconds": decision["wall_seconds"], "calls": decision["calls"]}, indent=2))


if __name__ == "__main__":
    main()
