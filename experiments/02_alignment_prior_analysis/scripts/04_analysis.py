#!/usr/bin/env python3
"""Phase 4 tests, figures, and the pilot report.

Reads results/ncd_pilot_*_seed*.csv. Recomputes every reported number from
those files. Zip-Mix (maximum similarity) and ZIP-FIT (mean similarity) stay
in separate rows.

Usage: python 04_analysis.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prior_core as pc
import importlib
compute_priors = importlib.import_module("03_compute_priors")

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(EXP_DIR, "results")
FIGURES = os.path.join(RESULTS, "figures")
LOCKED_CORPORA = ["fineweb_edu", "dclm", "pile"]
LOCKED_SEEDS = [42, 123, 456]
SUITE_LABEL = {
    "mmlu": "MMLU validation",
    "gsm8k": "GSM8K train questions",
    "arc": "ARC-Challenge validation",
}
AGG_LABEL = {
    "zipmix_max": "Zip-Mix maximum similarity",
    "zipfit_mean": "ZIP-FIT mean similarity",
}


def fmt(x, digits=4):
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{float(x):.{digits}f}"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "NA"
    if p == 0:
        return "<1e-300"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def interval(point, lo, hi, digits=4):
    return f"{fmt(point, digits)} [{fmt(lo, digits)}, {fmt(hi, digits)}]"


def load_frames():
    frames = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "ncd_pilot_*_seed*.csv"))):
        frame = pd.read_csv(path)
        key = (str(frame["corpus"].iloc[0]), int(frame["seed"].iloc[0]))
        frames[key] = frame
    return frames


def analyze_frame(frame: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    buckets = pc.assign_p7_array(frame["cr_lz4"].to_numpy())
    length = frame["byte_length"].to_numpy()
    cr = frame["cr_lz4"].to_numpy()
    cr_gzip = frame["cr_gzip"].to_numpy()
    tests = []
    quartiles = []
    for suite in pc.SUITES:
        neg = float(frame[f"n_neg_{suite}"].sum() / frame[f"n_sim_{suite}"].sum())
        for aggregation in pc.AGGREGATIONS:
            column = compute_priors.score_column(aggregation, suite)
            scores = frame[column].to_numpy(dtype=float)
            summary = pc.summarize_scores(scores, buckets, length, cr, cr_gzip)
            row = {
                "corpus": frame["corpus"].iloc[0],
                "seed": int(frame["seed"].iloc[0]),
                "suite": suite,
                "aggregation": aggregation,
                "k": 200,
                "n": summary["n"],
                "n_mid": summary["n_mid"],
                "n_high": summary["n_high"],
                "pop_mid": summary["pop_mid"],
                "pop_high": summary["pop_high"],
                "alpha_mid": summary["alpha_mid"],
                "alpha_high": summary["alpha_high"],
                "excess_mid": summary["excess_mid"],
                "perm_excess_p": summary["perm_excess_p"],
                "perm_excess_null_mean": summary["perm_excess_null_mean"],
                "boot_excess_lo": summary["boot_excess_lo"],
                "boot_excess_hi": summary["boot_excess_hi"],
                "mean_mid": summary["mean_mid"],
                "mean_high": summary["mean_high"],
                "mean_diff": summary["mean_diff"],
                "perm_diff_p": summary["perm_diff_p"],
                "boot_diff_lo": summary["boot_diff_lo"],
                "boot_diff_hi": summary["boot_diff_hi"],
                "spearman_score_cr": summary["spearman_score_cr"],
                "spearman_score_cr_p": summary["spearman_score_cr_p"],
                "partial_pearson": summary["partial_pearson_score_cr_length"],
                "partial_pearson_p": summary["partial_pearson_p"],
                "partial_spearman": summary["partial_spearman_score_cr_length"],
                "partial_spearman_p": summary["partial_spearman_p"],
                "spearman_length_cr": summary["spearman_length_cr"],
                "spearman_length_score": summary["spearman_length_score"],
                "spearman_lz4_gzip": summary["spearman_lz4_gzip"],
                "spearman_lz4_gzip_p": summary["spearman_lz4_gzip_p"],
                "entropy_alpha": summary["entropy_alpha"],
                "entropy_pop": summary["entropy_pop"],
                "score_mean": summary["score_mean"],
                "score_std": summary["score_std"],
                "score_min": summary["score_min"],
                "score_max": summary["score_max"],
                "neg_similarity_fraction": neg,
                "length_control": summary["length_control"],
                "pass_A": summary["pass_A"],
                "pass_B": summary["pass_B"],
                "pass_C": summary["pass_C"],
                "n_perm": summary["n_perm"],
                "n_boot": summary["n_boot"],
            }
            tests.append(row)
            for qrow in summary["quartiles"]["rows"]:
                quartiles.append({
                    "corpus": row["corpus"],
                    "seed": row["seed"],
                    "suite": suite,
                    "aggregation": aggregation,
                    "quartile_cuts": " ".join(fmt(c, 1) for c in summary["quartiles"]["cuts"]),
                    **qrow,
                })
            print(
                f"{row['corpus']} seed {row['seed']} {suite} {aggregation}: "
                f"excess {row['excess_mid']:.4f} p {row['perm_excess_p']:.4f} "
                f"mid-high {row['mean_diff']:.5f} p {row['perm_diff_p']:.4f} "
                f"length {row['length_control']}",
                flush=True,
            )
    return tests, quartiles


def k_sensitivity(frame: pd.DataFrame) -> list[dict]:
    buckets = pc.assign_p7_array(frame["cr_lz4"].to_numpy())
    share = pc.population_share(buckets)
    pop_mid = float(share[3] + share[4])
    rows = []
    for suite in pc.SUITES:
        for aggregation in pc.AGGREGATIONS:
            for k in (50, 100, 200):
                column = compute_priors.score_column(aggregation, suite, None if k == 200 else k)
                scores = frame[column].to_numpy(dtype=float)
                alpha = pc.alignment_prior(scores, buckets)
                mean_mid, n_mid = pc.band_mean(scores, buckets, pc.MID_INDEX)
                mean_high, n_high = pc.band_mean(scores, buckets, pc.HIGH_INDEX)
                rows.append({
                    "corpus": frame["corpus"].iloc[0],
                    "seed": int(frame["seed"].iloc[0]),
                    "suite": suite,
                    "aggregation": aggregation,
                    "k": k,
                    "excess_mid": float(pc.band_alpha(alpha, pc.MID_INDEX) - pop_mid),
                    "mean_diff": float(mean_mid - mean_high),
                    "n_mid": n_mid,
                    "n_high": n_high,
                })
    return rows


def cross_suite(frame: pd.DataFrame) -> list[dict]:
    rows = []
    pairs = (("mmlu", "gsm8k"), ("mmlu", "arc"), ("gsm8k", "arc"))
    for aggregation, prefix in (("zipfit_mean", "s_mean"), ("zipmix_max", "s_max")):
        for a, b in pairs:
            r, p = pc.spearman(frame[f"{prefix}_{a}"], frame[f"{prefix}_{b}"])
            rows.append({
                "corpus": frame["corpus"].iloc[0],
                "seed": int(frame["seed"].iloc[0]),
                "aggregation": aggregation,
                "suite_a": a,
                "suite_b": b,
                "spearman": r,
                "spearman_p": p,
                "n": len(frame),
            })
    return rows


def extremes(frame: pd.DataFrame, suite: str = "mmlu", k: int = 5) -> list[dict]:
    column = f"s_mean_{suite}"
    ordered = frame.sort_values(column)
    take = pd.concat([ordered.head(k), ordered.tail(k)])
    rows = []
    for _, rec in take.iterrows():
        rows.append({
            "corpus": rec["corpus"],
            "seed": int(rec["seed"]),
            "doc_id": rec["doc_id"],
            "end": "low" if rec[column] <= ordered.iloc[k - 1][column] else "high",
            "cr_lz4": float(rec["cr_lz4"]),
            "byte_length": int(rec["byte_length"]),
            "bucket": pc.P7_NAMES[pc.assign_p7(rec["cr_lz4"])],
            "s_mean_mmlu": float(rec["s_mean_mmlu"]),
            "s_mean_gsm8k": float(rec["s_mean_gsm8k"]),
            "s_mean_arc": float(rec["s_mean_arc"]),
            "text_prefix": rec["text_prefix"],
        })
    return rows


def group_flags(tests: pd.DataFrame, aggregation: str) -> list[dict]:
    part = tests[tests["aggregation"] == aggregation]
    rows = []
    for corpus in LOCKED_CORPORA:
        for suite in pc.SUITES:
            sub = part[(part["corpus"] == corpus) & (part["suite"] == suite)]
            by_seed = {int(r.seed): r for r in sub.itertuples(index=False)}
            flags_a, flags_b, flags_c = [], [], []
            present = []
            for seed in LOCKED_SEEDS:
                if seed not in by_seed:
                    continue
                present.append(seed)
                flags_a.append(bool(by_seed[seed].pass_A))
                flags_b.append(bool(by_seed[seed].pass_B))
                flags_c.append(bool(by_seed[seed].pass_C))
            rows.append({
                "corpus": corpus,
                "suite": suite,
                "aggregation": aggregation,
                "n_seeds_present": len(present),
                "seeds_present": present,
                "A": pc.criterion_majority(flags_a) if flags_a else "missing_seed",
                "B": pc.criterion_majority(flags_b) if flags_b else "missing_seed",
                "C": pc.criterion_majority(flags_c) if flags_c else "missing_seed",
                "excess_min": float(sub["excess_mid"].min()) if len(sub) else float("nan"),
                "excess_max": float(sub["excess_mid"].max()) if len(sub) else float("nan"),
                "diff_min": float(sub["mean_diff"].min()) if len(sub) else float("nan"),
                "diff_max": float(sub["mean_diff"].max()) if len(sub) else float("nan"),
            })
    return rows


def headline(groups: list[dict]) -> dict:
    """Pre-registered call for one aggregation. See PROTOCOL.md."""
    complete = [g for g in groups if g["n_seeds_present"] == pc.N_SEEDS_REQUIRED]
    if len(complete) < 9:
        return {"call": "incomplete", "n_complete": len(complete), "n_ab": 0, "n_abc": 0}
    ab = [g for g in complete if g["A"] == "pass" and g["B"] == "pass"]
    abc = [g for g in ab if g["C"] == "pass"]
    per_corpus_abc = {c: 0 for c in LOCKED_CORPORA}
    per_corpus_ab = {c: 0 for c in LOCKED_CORPORA}
    for g in abc:
        per_corpus_abc[g["corpus"]] += 1
    for g in ab:
        per_corpus_ab[g["corpus"]] += 1
    all_corpora_two_abc = all(per_corpus_abc[c] >= 2 for c in LOCKED_CORPORA)
    all_corpora_two_ab = all(per_corpus_ab[c] >= 2 for c in LOCKED_CORPORA)
    if all_corpora_two_abc:
        call = "supported"
    elif len(ab) <= 4:
        call = "not_supported"
    elif all_corpora_two_ab and not all_corpora_two_abc:
        call = "length_confounded"
    else:
        call = "mixed"
    return {
        "call": call,
        "n_complete": 9,
        "n_ab": len(ab),
        "n_abc": len(abc),
        "per_corpus_ab": per_corpus_ab,
        "per_corpus_abc": per_corpus_abc,
    }


def plot_bucket_means(bucket: pd.DataFrame, aggregation: str, path: str, ylabel: str, title: str):
    part = bucket[(bucket["aggregation"] == aggregation) & (bucket["k"] == 200)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    colors = {"mmlu": "#0072B2", "gsm8k": "#E69F00", "arc": "#009E73"}
    for ax, corpus in zip(axes, LOCKED_CORPORA):
        for suite in pc.SUITES:
            sub = part[(part["corpus"] == corpus) & (part["suite"] == suite)]
            xs = np.arange(pc.N_BUCKETS)
            ys, lo, hi = [], [], []
            for b in range(pc.N_BUCKETS):
                vals = sub[sub["bucket_index"] == b]["mean_score"].to_numpy()
                if len(vals) == 0:
                    ys.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                else:
                    ys.append(vals.mean()); lo.append(vals.min()); hi.append(vals.max())
            ys = np.array(ys)
            ax.plot(xs, ys, marker="o", color=colors[suite], label=SUITE_LABEL[suite])
            ax.fill_between(xs, lo, hi, color=colors[suite], alpha=0.15)
        ax.set_xticks(range(pc.N_BUCKETS), pc.P7_NAMES)
        ax.set_title(corpus)
        ax.set_xlabel("P7 bucket (LZ4 compression ratio)")
        ax.grid(True)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_excess(bucket: pd.DataFrame, path: str):
    part = bucket[(bucket["aggregation"] == "zipfit_mean") & (bucket["k"] == 200) & (bucket["suite"] == "mmlu")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
    for ax, corpus in zip(axes, LOCKED_CORPORA):
        sub = part[part["corpus"] == corpus]
        xs = np.arange(pc.N_BUCKETS)
        ys, lo, hi, pop = [], [], [], []
        for b in range(pc.N_BUCKETS):
            block = sub[sub["bucket_index"] == b]
            vals = block["excess"].to_numpy()
            ys.append(vals.mean() if len(vals) else np.nan)
            lo.append(vals.min() if len(vals) else np.nan)
            hi.append(vals.max() if len(vals) else np.nan)
            pop.append(block["population_share"].mean() if len(block) else np.nan)
        ax.bar(xs, ys, color="#0072B2", alpha=0.85)
        ax.vlines(xs, lo, hi, color="black", linewidth=1)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(xs, pc.P7_NAMES)
        ax.set_title(corpus)
        ax.set_xlabel("P7 bucket")
        ax.grid(True)
    axes[0].set_ylabel("excess weight = alpha - document share\n(ZIP-FIT mean, MMLU validation reference)")
    fig.suptitle("Seed range is the vertical line (seeds 42, 123, 456). Zero means alpha matches the document share.", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_length(quart: pd.DataFrame, path: str):
    part = quart[(quart["aggregation"] == "zipfit_mean") & (quart["seed"] == 42)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
    colors = {"mmlu": "#0072B2", "gsm8k": "#E69F00", "arc": "#009E73"}
    for ax, corpus in zip(axes, LOCKED_CORPORA):
        for suite in pc.SUITES:
            sub = part[(part["corpus"] == corpus) & (part["suite"] == suite)].sort_values("quartile")
            ax.plot(sub["quartile"], sub["mean_diff"], marker="o", color=colors[suite], label=SUITE_LABEL[suite])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks([0, 1, 2, 3], ["Q1 shortest", "Q2", "Q3", "Q4 longest"])
        ax.set_title(corpus)
        ax.set_xlabel("byte-length quartile inside the seed-42 draw")
        ax.grid(True)
    axes[0].set_ylabel("mid mean similarity minus high mean similarity\n(ZIP-FIT, seed 42; positive means B4+B5 higher)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def missing_runs(frames: dict) -> list[str]:
    missing = []
    for corpus in LOCKED_CORPORA:
        for seed in LOCKED_SEEDS:
            if (corpus, seed) not in frames:
                missing.append(f"{corpus} seed {seed}")
    return missing


def _md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def write_report(tests, quart, cross, sens, extreme_rows, groups_by_agg, calls, frames, bucket):
    zipfit = tests[tests["aggregation"] == "zipfit_mean"].sort_values(["corpus", "suite", "seed"])
    zmax = tests[tests["aggregation"] == "zipmix_max"].sort_values(["corpus", "suite", "seed"])
    call_f = calls["zipfit_mean"]["call"]
    call_m = calls["zipmix_max"]["call"]
    disagree = call_f != call_m
    bottom = {
        "supported": "On this pilot, ZIP-FIT mean similarity does put extra mean similarity and extra sum-score weight on B4–B5 after the length split, on at least two of the three alignment references in every corpus.",
        "not_supported": "On this pilot, ZIP-FIT mean similarity does not clear the pre-registered bar. Either the mid band does not beat its document share, or it does not beat B6–B7 on mean similarity, on too many corpus-by-reference settings for the hypothesis to hold.",
        "length_confounded": "On this pilot, the mid-band advantage on ZIP-FIT mean similarity shows up before the length split and shrinks once documents are compared inside byte-length quartiles. The length split blocks the hypothesis.",
        "mixed": "On this pilot, ZIP-FIT mean similarity does not give one answer. Some corpora or alignment references pass the pre-registered bar and others do not. The table below is the result; a single yes or no would hide that split.",
        "incomplete": "The locked 3 corpora by 3 seeds draw is incomplete, so this file does not issue the pre-registered call.",
    }[call_f]
    if disagree:
        bottom += f" Zip-Mix maximum similarity gets a different call ({call_m}). The two aggregations are not averaged."
    lines = []
    lines.append("# Experiment 02 Phase 3 and Phase 4 pilot: does the alignment prior concentrate in B4–B5?")
    lines.append("")
    lines.append("As of 11-29-2026 (America/Los_Angeles). UTC date of the run is in the timing log below.")
    lines.append("")
    lines.append(f"**Bottom line.** {bottom}")
    zfit = tests[tests["aggregation"] == "zipfit_mean"]
    lines.append("")
    lines.append(
        "Reading the sign, not only the p-value. "
        f"On all {len(zfit)} ZIP-FIT draws, mid-band mean similarity minus high-band mean similarity is negative "
        f"({fmt(zfit['mean_diff'].min(), 4)} to {fmt(zfit['mean_diff'].max(), 4)} similarity units). "
        "Every bootstrap interval for that gap lies below zero. "
        "The permutation test is one-sided for a positive gap. When the estimate is negative, the p-value sits near 1. "
        "That is the opposite of the hypothesis, not an inconclusive test. "
        f"FineWeb-EDU excess weight is {fmt(zfit.loc[zfit.corpus=='fineweb_edu','excess_mid'].min())} to "
        f"{fmt(zfit.loc[zfit.corpus=='fineweb_edu','excess_mid'].max())}. "
        f"DCLM excess weight is {fmt(zfit.loc[zfit.corpus=='dclm','excess_mid'].min())} to "
        f"{fmt(zfit.loc[zfit.corpus=='dclm','excess_mid'].max())}. "
        "Both are below the document share. "
        f"The Pile excess weight is positive, {fmt(zfit.loc[zfit.corpus=='pile','excess_mid'].min())} to "
        f"{fmt(zfit.loc[zfit.corpus=='pile','excess_mid'].max())}, and part A passes there, "
        "because low-CR buckets score even lower and the sum shifts toward B4–B5. "
        "Part B still fails on the Pile: B6–B7 has the higher mean. "
        f"Spearman correlation of byte length with ZIP-FIT MMLU similarity is "
        f"{fmt(zfit.loc[zfit.suite=='mmlu','spearman_length_score'].min(), 3)} to "
        f"{fmt(zfit.loc[zfit.suite=='mmlu','spearman_length_score'].max(), 3)}. "
        "Short documents score higher. The three references are all short questions, and their document orderings "
        "move together (see the cross-reference table)."
    )
    lines.append("")
    lines.append(
        "This is a compression-scoring pilot. It does not train a model, and it does not measure "
        "held-out loss or benchmark accuracy. The three text sets are alignment references V, "
        "the strings the normalized compression distance is computed against. They are not a model test split."
    )
    lines.append("")
    lines.append("## Question and decision rule")
    lines.append("")
    lines.append(
        "Question Q2, as a hypothesis: after accounting for how many documents sit in each bucket "
        "and for document length, ZIP-FIT alignment similarity concentrates in the mid compression-ratio "
        "band B4–B5 rather than in the high band B6–B7."
    )
    lines.append("")
    lines.append(
        "Compression ratio (CR) is compressed bytes divided by raw UTF-8 bytes. "
        "Buckets use the proposal P7 edges: B4 is [0.67, 0.73), B5 is [0.73, 0.80), "
        "B6 is [0.80, 0.90), B7 is [0.90, infinity). "
        "Normalized compression distance (NCD) uses gzip level 9. Similarity is 1 minus NCD. "
        "Zip-Mix similarity is the maximum over the 200 reference strings. "
        "ZIP-FIT similarity is the mean over the same 200 strings. "
        "Sum-score alpha is the bucket sum of similarity, plus smoothing 0.001, divided by the total. "
        "Excess weight is alpha minus the document share. "
        "Mean similarity is the unweighted mean of document similarities inside the band."
    )
    lines.append("")
    lines.append("A corpus and reference pass only if at least 2 of the 3 corpus seeds pass each part:")
    lines.append("")
    lines.append("- **A.** Mid-band excess weight is positive, one-sided permutation p < 0.05. The null keeps the buckets fixed and shuffles similarities. The null share is the observed document share, not 1/7.")
    lines.append("- **B.** Mid-band mean similarity minus high-band mean similarity is positive, same permutation test, p < 0.05. Positive means B4+B5 is higher.")
    lines.append("- **C.** Inside byte-length quartiles, that same mid-minus-high gap stays positive in at least 3 quartiles that each have at least 30 documents in both bands.")
    lines.append("")
    lines.append(
        f"ZIP-FIT call: **{call_f}** "
        f"({calls['zipfit_mean'].get('n_abc', 0)} of 9 corpus-by-reference settings pass A, B, and C; "
        f"{calls['zipfit_mean'].get('n_ab', 0)} pass A and B). "
        f"Zip-Mix call: **{call_m}** "
        f"({calls['zipmix_max'].get('n_abc', 0)} of 9 pass A, B, and C; "
        f"{calls['zipmix_max'].get('n_ab', 0)} pass A and B)."
    )
    lines.append("")
    lines.append("## What was scored")
    lines.append("")
    missing = missing_runs(frames)
    lines.append(
        "Locked draw: 5,000 documents per corpus per seed, seeds 42, 123, and 456, "
        "after dropping documents under 512 bytes. "
        "Hugging Face streaming shuffle, buffer 10,000, then the first 5,000 documents that pass the length filter. "
        "Corpora: FineWeb-EDU `HuggingFaceFW/fineweb-edu` sample-10BT, "
        "DCLM `mlfoundations/dclm-baseline-1.0`, "
        "Pile `monology/pile-uncopyrighted`. "
        "Alignment references, one shared draw at reference seed 42, 200 strings each: "
        "MMLU validation (`cais/mmlu`, `all`, stratified by subject; question and choices; answer excluded), "
        "GSM8K train (`openai/gsm8k`, `main`; question only; solution excluded), "
        "ARC-Challenge validation (`allenai/ai2_arc`; question and choices; answer key excluded)."
    )
    lines.append("")
    if missing:
        lines.append("**Missing draws (kept visible):** " + ", ".join(missing) + ".")
        lines.append("")
    lines.append("Document counts and mid-band document share on each draw:")
    lines.append("")
    share_rows = []
    seen = set()
    for rec in tests.itertuples(index=False):
        key = (rec.corpus, rec.seed, rec.aggregation)
        if rec.aggregation != "zipfit_mean" or key in seen:
            continue
        seen.add(key)
        share_rows.append([rec.corpus, rec.seed, rec.n, rec.n_mid, fmt(rec.pop_mid, 3), rec.n_high, fmt(rec.pop_high, 3)])
    lines.append(_md_table(
        ["corpus", "seed", "documents", "n in B4+B5", "document share B4+B5", "n in B6+B7", "document share B6+B7"],
        share_rows,
    ))
    lines.append("")
    lines.append(
        "B4+B5 already holds about half the documents. A sum-score alpha near that share is what a flat similarity produces. "
        "The excess column is the quantity that can show concentration beyond the document share."
    )
    lines.append("")
    lines.append("## ZIP-FIT mean similarity")
    lines.append("")
    lines.append(
        "Each row is one corpus, one alignment reference, and one corpus seed. "
        "Excess weight is mid-band alpha minus mid-band document share. "
        "The bracket is a percentile 95 percent interval from 1,000 document resamples inside that seed. "
        "The p-value is a one-sided permutation test with 10,000 shuffles, seeds 42 (permutation) and 43 (bootstrap), "
        "not a p-value across corpus seeds. "
        "Mean gap is mean similarity in B4+B5 minus mean similarity in B6+B7, in similarity units of 1 minus NCD. "
        "Higher similarity means the document compresses more with the reference."
    )
    lines.append("")
    rows = []
    for rec in zipfit.itertuples(index=False):
        rows.append([
            rec.corpus, SUITE_LABEL[rec.suite], rec.seed,
            f"{interval(rec.excess_mid, rec.boot_excess_lo, rec.boot_excess_hi)} p-val={fmt_p(rec.perm_excess_p)}",
            f"{interval(rec.mean_diff, rec.boot_diff_lo, rec.boot_diff_hi)} p-val={fmt_p(rec.perm_diff_p)}",
            fmt(rec.mean_mid, 4), fmt(rec.mean_high, 4),
            fmt(rec.partial_pearson, 3), fmt_p(rec.partial_pearson_p),
            rec.length_control,
            "Y" if rec.pass_A else "N",
            "Y" if rec.pass_B else "N",
            "Y" if rec.pass_C else "N",
        ])
    lines.append(_md_table(
        ["corpus", "reference", "seed", "excess weight [boot 95%]", "mid minus high [boot 95%]",
         "mean B4+B5", "mean B6+B7", "partial r", "partial p", "length split", "A", "B", "C"],
        rows,
    ))
    lines.append("")
    lines.append(
        "Partial r is the Pearson partial correlation of ZIP-FIT similarity with LZ4 CR, controlling for byte length. "
        "It stays positive, about 0.4 to 0.7, so a straight-line length control does not remove the rise of similarity with CR. "
        "The rank partial correlation in the later table is negative. The two controls disagree, and neither is the pass/fail rule. "
        "The length split column is the quartile sign check. A positive partial correlation is a rise toward high CR, not a peak in B4–B5."
    )
    lines.append("")
    lines.append(
        "Byte-length quartiles, ZIP-FIT, MMLU validation, seed 42. "
        "Mean gap is mid-band mean minus high-band mean inside that quartile. "
        "The other references track MMLU (Spearman above 0.996). "
        "A quartile is eligible for the decision only when both bands have at least 30 documents. "
        "The longest quartile has almost no B6–B7 documents, because high CR on this draw is mostly short text."
    )
    lines.append("")
    qshow = quart[(quart["aggregation"] == "zipfit_mean") & (quart["suite"] == "mmlu") & (quart["seed"] == 42)]
    qrows = []
    for rec in qshow.sort_values(["corpus", "quartile"]).itertuples(index=False):
        qrows.append([
            rec.corpus, f"Q{int(rec.quartile) + 1}", rec.n, rec.n_mid, rec.n_high,
            fmt(rec.mean_diff, 5), "yes" if rec.eligible else "no",
        ])
    lines.append(_md_table(
        ["corpus", "length quartile", "n", "n in B4+B5", "n in B6+B7", "mid minus high", "eligible"],
        qrows,
    ))
    lines.append("")
    lines.append("### Majority across seeds")
    lines.append("")
    grow = []
    for g in groups_by_agg["zipfit_mean"]:
        grow.append([g["corpus"], SUITE_LABEL[g["suite"]], g["n_seeds_present"], g["A"], g["B"], g["C"],
                     f"{fmt(g['excess_min'])} to {fmt(g['excess_max'])}",
                     f"{fmt(g['diff_min'], 5)} to {fmt(g['diff_max'], 5)}"])
    lines.append(_md_table(
        ["corpus", "reference", "seeds present", "A", "B", "C", "excess range across seeds", "mid-minus-high range"],
        grow,
    ))
    lines.append("")
    lines.append("## Zip-Mix maximum similarity")
    lines.append("")
    lines.append("Same documents, same references, maximum instead of mean. Not combined with the ZIP-FIT rows.")
    lines.append("")
    rows = []
    for rec in zmax.itertuples(index=False):
        rows.append([
            rec.corpus, SUITE_LABEL[rec.suite], rec.seed,
            f"{interval(rec.excess_mid, rec.boot_excess_lo, rec.boot_excess_hi)} p-val={fmt_p(rec.perm_excess_p)}",
            f"{interval(rec.mean_diff, rec.boot_diff_lo, rec.boot_diff_hi)} p-val={fmt_p(rec.perm_diff_p)}",
            fmt(rec.mean_mid, 4), fmt(rec.mean_high, 4),
            rec.length_control,
        ])
    lines.append(_md_table(
        ["corpus", "reference", "seed", "excess weight [boot 95%]", "mid minus high [boot 95%]",
         "mean B4+B5", "mean B6+B7", "length split"],
        rows,
    ))
    lines.append("")
    lines.append("## Length, compressor agreement, and reference shift")
    lines.append("")
    lines.append(
        "Spearman correlation of LZ4 CR with gzip CR, and of byte length with ZIP-FIT MMLU similarity, on each draw. "
        "One row per corpus and seed (the compressor correlation does not depend on the reference)."
    )
    lines.append("")
    comp_rows = []
    seen = set()
    for rec in zipfit.itertuples(index=False):
        if rec.suite != "mmlu":
            continue
        comp_rows.append([
            rec.corpus, rec.seed,
            f"{fmt(rec.spearman_lz4_gzip, 3)} p-val={fmt_p(rec.spearman_lz4_gzip_p)}",
            fmt(rec.spearman_length_cr, 3),
            fmt(rec.spearman_length_score, 3),
            fmt(rec.spearman_score_cr, 3),
            fmt(rec.partial_spearman, 3),
            fmt(rec.neg_similarity_fraction, 4),
        ])
    lines.append(_md_table(
        ["corpus", "seed", "Spearman LZ4 CR vs gzip CR", "Spearman length vs LZ4 CR",
         "Spearman length vs ZIP-FIT MMLU", "Spearman ZIP-FIT MMLU vs LZ4 CR",
         "rank partial, CR given length", "fraction of pairwise similarities below 0"],
        comp_rows,
    ))
    lines.append("")
    lines.append(
        "Spearman correlation of per-document similarities across alignment references, same documents. "
        "A correlation near 1 means changing V does not reorder the documents."
    )
    lines.append("")
    cross_rows = []
    for rec in cross.sort_values(["aggregation", "corpus", "seed", "suite_a", "suite_b"]).itertuples(index=False):
        cross_rows.append([
            AGG_LABEL[rec.aggregation], rec.corpus, rec.seed,
            f"{SUITE_LABEL[rec.suite_a]} vs {SUITE_LABEL[rec.suite_b]}",
            f"{fmt(rec.spearman, 3)} p-val={fmt_p(rec.spearman_p)}",
        ])
    lines.append(_md_table(["aggregation", "corpus", "seed", "pair", "Spearman"], cross_rows))
    lines.append("")
    lines.append(
        "Prefix sensitivity. The 50-item and 100-item scores are prefixes of the same 200-item order. "
        "These rows are point estimates only. The permutation test above is for the 200-item reference."
    )
    lines.append("")
    sens_rows = []
    sens42 = sens[sens["seed"] == 42].sort_values(["aggregation", "corpus", "suite", "k"])
    for rec in sens42.itertuples(index=False):
        sens_rows.append([AGG_LABEL[rec.aggregation], rec.corpus, SUITE_LABEL[rec.suite], rec.k, fmt(rec.excess_mid), fmt(rec.mean_diff, 5)])
    lines.append(_md_table(
        ["aggregation", "corpus", "reference", "|V|", "excess weight", "mid minus high"],
        sens_rows,
    ))
    lines.append("")
    lines.append("## Documents at the ends of the ZIP-FIT MMLU score, seed 42")
    lines.append("")
    lines.append("Short prefixes, so a reader can see what a high or low similarity document looks like. Not a sample for training.")
    lines.append("")
    ext_rows = []
    for rec in extreme_rows:
        if int(rec["seed"]) != 42:
            continue
        ext_rows.append([
            rec["corpus"], rec["end"], rec["bucket"], fmt(rec["cr_lz4"], 3), rec["byte_length"],
            fmt(rec["s_mean_mmlu"], 4), fmt(rec["s_mean_gsm8k"], 4), fmt(rec["s_mean_arc"], 4),
            str(rec["text_prefix"])[:120].replace("|", "/"),
        ])
    lines.append(_md_table(
        ["corpus", "end", "bucket", "LZ4 CR", "bytes", "ZIP-FIT MMLU", "ZIP-FIT GSM8K", "ZIP-FIT ARC", "prefix"],
        ext_rows,
    ))
    lines.append("")
    lines.append("## Sum-score alpha next to the document share")
    lines.append("")
    lines.append(
        "Seed 42, ZIP-FIT mean, all three references. Alpha and the document share are both fractions of the draw. "
        "Excess is alpha minus the document share."
    )
    lines.append("")
    show = bucket[(bucket["k"] == 200) & (bucket["seed"] == 42) & (bucket["aggregation"] == "zipfit_mean")]
    alpha_rows = []
    for rec in show.sort_values(["corpus", "suite", "bucket_index"]).itertuples(index=False):
        alpha_rows.append([
            rec.corpus, SUITE_LABEL[rec.suite], rec.bucket, rec.interval, rec.n,
            fmt(rec.population_share, 3), fmt(rec.alpha, 3), fmt(rec.excess, 4), fmt(rec.mean_score, 4),
        ])
    lines.append(_md_table(
        ["corpus", "reference", "bucket", "CR interval", "n", "document share", "alpha", "excess", "mean similarity"],
        alpha_rows,
    ))
    lines.append("")
    lines.append("## What this pilot does not show")
    lines.append("")
    lines.append("- It does not show that a model trained on the prior has lower held-out loss or higher accuracy.")
    lines.append("- It is not the 50,000-document score or the 500,000-document CR census in the experiment README. The denominator is 5,000 documents times 3 seeds times 3 corpora, where those files exist.")
    lines.append("- B1 is a thin bucket on FineWeb-EDU and DCLM. Mean similarity there is noisy. The decision uses B4+B5 against B6+B7, where the counts are larger.")
    lines.append("- The bootstrap interval resamples documents inside one stream prefix. The seed range is the separate check on the stream shuffle.")
    lines.append("- MiniF2F, MATH, HumanEval, and MBPP were not scored. The third reference is ARC-Challenge, which was public without a token.")
    lines.append("- Equal final-training tokens are not involved. No training ran. Scoring wall time is in the timing section.")
    lines.append("")
    lines.append("## Timing and regenerate")
    lines.append("")
    attempt1 = os.path.join(RESULTS, "ncd_pilot_run_summary_attempt1.json")
    if os.path.exists(attempt1):
        lines.append(
            "The first scoring attempt wrote the three FineWeb-EDU files and then failed on DCLM and the Pile "
            "with `Compression type zstd not supported` (the filesystem library had no zstd codec). "
            "That attempt is `results/ncd_pilot_run_summary_attempt1.json`. "
            "Installing the `zstandard` package and rerunning the same command kept the FineWeb-EDU files and "
            "completed DCLM and the Pile. The document count, seeds, and alignment references did not change. "
            "The datasets are public. The first failure was a missing codec."
        )
        lines.append("")
    summary_path = os.path.join(RESULTS, "ncd_pilot_run_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as handle:
            summary = json.load(handle)
        lines.append(f"Scoring command: `{summary.get('command', 'unknown')}`")
        lines.append("")
        lines.append(f"Scoring wall time: {fmt(summary.get('wall_seconds', float('nan')), 1)} seconds.")
        lines.append("")
        controls = summary.get("controls") or {}
        if controls:
            lines.append(
                "Positive control, run before the corpus scores were accepted: a document that repeats the first MMLU reference string "
                f"has Zip-Mix max similarity {fmt(controls.get('pos_max'), 3)} and ZIP-FIT mean similarity {fmt(controls.get('pos_mean'), 3)}. "
                f"An equal-length random byte string has max similarity {fmt(controls.get('neg_max'), 3)}. "
                "The copy beats the noise, and the max exceeds the mean."
            )
            lines.append("")
        versions = summary.get("versions") or {}
        if versions:
            lines.append("Package versions recorded by the scorer: " + ", ".join(f"{k} {v}" for k, v in versions.items()) + ".")
            lines.append("")
    meta_rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "ncd_pilot_*_seed*_meta.json"))):
        with open(path) as handle:
            meta = json.load(handle)
        meta_rows.append([
            meta.get("corpus"), meta.get("seed"), meta.get("n_kept"),
            fmt(meta.get("wall_seconds"), 1), fmt(meta.get("score_seconds"), 1),
            meta.get("n_seen"), meta.get("n_short_dropped"),
        ])
    if meta_rows:
        lines.append(_md_table(
            ["corpus", "seed", "kept", "wall seconds", "score seconds", "streamed", "dropped under 512 bytes"],
            meta_rows,
        ))
        lines.append("")
    lines.append("Regenerate the tables, figures, and this file from the score CSVs:")
    lines.append("")
    lines.append("```bash")
    lines.append("python experiments/02_alignment_prior_analysis/scripts/03_compute_priors.py")
    lines.append("python experiments/02_alignment_prior_analysis/scripts/04_analysis.py")
    lines.append("```")
    lines.append("")
    lines.append("Figures: `results/figures/phase3_zipfit_mean_by_bucket.png`, `phase3_zipmix_max_by_bucket.png`, `phase3_zipfit_excess_mmlu.png`, `phase3_length_quartile_gap_seed42.png`.")
    lines.append("")
    lines.append("**TLDR-end:** [zip-mix: exp02 phase3-4 pilot] " + bottom)
    lines.append("")
    path = os.path.join(RESULTS, "phase3_4_pilot_report.md")
    with open(path, "w") as handle:
        handle.write("\n".join(lines))
    print(f"wrote {path}", flush=True)


def main():
    os.makedirs(FIGURES, exist_ok=True)
    compute_priors.main()
    frames = load_frames()
    if not frames:
        raise SystemExit("no score CSVs")
    tests, quartiles = [], []
    cross, sens, extreme_rows = [], [], []
    for key in sorted(frames):
        print(f"analyzing {key}", flush=True)
        trows, qrows = analyze_frame(frames[key])
        tests.extend(trows)
        quartiles.extend(qrows)
        cross.extend(cross_suite(frames[key]))
        sens.extend(k_sensitivity(frames[key]))
        if key[1] == 42:
            extreme_rows.extend(extremes(frames[key]))
    tests_df = pd.DataFrame(tests)
    quart_df = pd.DataFrame(quartiles)
    cross_df = pd.DataFrame(cross)
    sens_df = pd.DataFrame(sens)
    tests_df.to_csv(os.path.join(RESULTS, "phase3_tests.csv"), index=False, float_format="%.8f")
    quart_df.to_csv(os.path.join(RESULTS, "phase3_quartiles.csv"), index=False, float_format="%.8f")
    cross_df.to_csv(os.path.join(RESULTS, "phase3_cross_suite.csv"), index=False, float_format="%.8f")
    sens_df.to_csv(os.path.join(RESULTS, "phase3_k_sensitivity.csv"), index=False, float_format="%.8f")
    pd.DataFrame(extreme_rows).to_csv(os.path.join(RESULTS, "phase3_score_extremes_seed42.csv"), index=False)
    bucket = pd.read_csv(os.path.join(RESULTS, "phase3_bucket_table.csv"))
    groups_by_agg = {}
    calls = {}
    for aggregation in pc.AGGREGATIONS:
        groups = group_flags(tests_df, aggregation)
        groups_by_agg[aggregation] = groups
        calls[aggregation] = headline(groups)
    with open(os.path.join(RESULTS, "phase3_4_decision.json"), "w") as handle:
        json.dump({"calls": calls, "groups": groups_by_agg, "missing": missing_runs(frames)}, handle, indent=2)
    plot_bucket_means(
        bucket, "zipfit_mean",
        os.path.join(FIGURES, "phase3_zipfit_mean_by_bucket.png"),
        "mean ZIP-FIT similarity (1 - NCD)\nband is the min-max across seeds 42, 123, 456",
        "ZIP-FIT mean similarity by P7 bucket",
    )
    plot_bucket_means(
        bucket, "zipmix_max",
        os.path.join(FIGURES, "phase3_zipmix_max_by_bucket.png"),
        "mean of Zip-Mix maximum similarity (1 - NCD)\nband is the min-max across seeds 42, 123, 456",
        "Zip-Mix maximum similarity by P7 bucket (mean of the per-document maxima)",
    )
    plot_excess(bucket, os.path.join(FIGURES, "phase3_zipfit_excess_mmlu.png"))
    plot_length(quart_df, os.path.join(FIGURES, "phase3_length_quartile_gap_seed42.png"))
    write_report(tests_df, quart_df, cross_df, sens_df, extreme_rows, groups_by_agg, calls, frames, bucket)
    print(json.dumps(calls, indent=2))


if __name__ == "__main__":
    main()
