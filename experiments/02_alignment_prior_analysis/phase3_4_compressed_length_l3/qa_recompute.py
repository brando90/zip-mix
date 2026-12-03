#!/usr/bin/env python3
"""Recompute the headline numbers from the score CSVs.

This file does not import the decision functions in ``length_controlled.py``
or ``prior_core.permutation_tests``. It reads the raw score rows and the
saved tests table, recomputes the mean gap, excess weight, Spearman
correlation, permutation p-values, and the Q2 call, and exits non-zero if
those disagree with ``results/tests.csv`` or ``results/decision.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
EDGES = np.array([0.50, 0.60, 0.67, 0.73, 0.80, 0.90], dtype=float)
MID = (3, 4)
HIGH = (5, 6)
LOW = (0, 1, 2)
TAU = 1e-3
N_BUCKETS = 7
N_PERM = 10_000
PERM_SEED = 42
ALPHA = 0.05
MIN_BAND_N = 30
MONOTONE_SPEARMAN = -0.30
AB_REFUTED_MAX = 4
PREFIX = {"L3": "l3", "L4": "l4", "L4b": "l4b"}
FAMILIES = {"L1": ("l1_mmlu", "l1_gsm8k", "l1_arc"), "L2": ("l2_mmlu_stem_bio", "l2_gsm8k_solutions", "l2_code")}
CORPORA = ("fineweb_edu", "dclm", "pile")


def buckets_of(cr: np.ndarray) -> np.ndarray:
    return np.digitize(np.asarray(cr, dtype=float), EDGES, right=False).astype(int)


def band_mean(scores, buckets, indexes):
    mask = np.isin(buckets, np.asarray(indexes, dtype=int))
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    return float(scores[mask].mean()), n


def excess_and_gap(scores, buckets):
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    counts = np.bincount(buckets, minlength=N_BUCKETS).astype(float)
    pop_mid = float((counts[3] + counts[4]) / counts.sum())
    mid = np.isin(buckets, MID)
    high = np.isin(buckets, HIGH)
    n_mid = int(mid.sum())
    n_high = int(high.sum())
    denom = float(scores.sum()) + N_BUCKETS * TAU
    sum_mid = float(scores[mid].sum()) if n_mid else 0.0
    excess = (sum_mid + 2.0 * TAU) / denom - pop_mid
    gap = float(scores[mid].mean() - scores[high].mean()) if n_mid and n_high else float("nan")
    return excess, gap, n_mid, n_high


def permutation(scores, buckets):
    """Same null as the length-controlled scorer: shuffle scores, take a prefix subset."""
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    excess, gap, n_mid, n_high = excess_and_gap(scores, buckets)
    counts = np.bincount(buckets, minlength=N_BUCKETS).astype(float)
    pop_mid = float((counts[3] + counts[4]) / counts.sum())
    denom = float(scores.sum()) + N_BUCKETS * TAU
    rng = np.random.default_rng(PERM_SEED)
    work = scores.copy()
    ge_ex = 0
    ge_gap = 0
    for _ in range(N_PERM):
        rng.shuffle(work)
        sum_mid = float(work[:n_mid].sum()) if n_mid else 0.0
        ex = (sum_mid + 2.0 * TAU) / denom - pop_mid
        if ex >= excess - 1e-12:
            ge_ex += 1
        if n_mid and n_high and not np.isnan(gap):
            diff = float(work[:n_mid].mean() - work[n_mid:n_mid + n_high].mean())
            if diff >= gap - 1e-12:
                ge_gap += 1
    p_ex = (ge_ex + 1) / (N_PERM + 1)
    p_gap = float("nan") if not (n_mid and n_high) else (ge_gap + 1) / (N_PERM + 1)
    return excess, gap, p_ex, p_gap, n_mid, n_high


def low_band(scores, buckets):
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    mid = np.isin(buckets, MID)
    low = np.isin(buckets, LOW)
    n_mid = int(mid.sum())
    n_low = int(low.sum())
    if n_mid == 0 or n_low == 0:
        return float("nan"), float("nan"), n_mid, n_low
    obs = float(scores[mid].mean() - scores[low].mean())
    rng = np.random.default_rng(PERM_SEED)
    work = scores.copy()
    ge = 0
    for _ in range(N_PERM):
        rng.shuffle(work)
        diff = float(work[:n_mid].mean() - work[n_mid:n_mid + n_low].mean())
        if diff >= obs - 1e-12:
            ge += 1
    return obs, (ge + 1) / (N_PERM + 1), n_mid, n_low


def q2_call(rows):
    """rows: dicts with corpus, suite, pass_A, pass_B, gold, monotone. One row per corpus x suite, already majority-collapsed."""
    by = {}
    for row in rows:
        by.setdefault(row["corpus"], []).append(row)
    if set(by) != set(CORPORA) or any(len(v) != 3 for v in by.values()):
        return "incomplete"
    def ab(r):
        return bool(r["pass_A"] and r["pass_B"])
    n_ab = sum(ab(r) for r in rows)
    every = all(sum(ab(r) for r in by[c]) >= 2 for c in CORPORA)
    if every and all(sum(ab(r) and r["gold"] for r in by[c]) >= 2 for c in CORPORA):
        return "rescued_goldilocks"
    if every and all(sum(ab(r) and r["monotone"] for r in by[c]) >= 2 for c in CORPORA):
        return "literal_pass_but_monotone"
    if every:
        return "literal_pass_not_goldilocks"
    if n_ab <= AB_REFUTED_MAX:
        return "still_refuted"
    return "partial"


def majority(flags):
    flags = list(flags)
    if len(flags) != 3:
        return False
    return sum(bool(f) for f in flags) >= 2


def main():
    tests = pd.read_csv(RESULTS / "tests.csv")
    mismatches = []
    checked = 0
    # Recompute every ZIP-FIT and Zip-Mix window-CR row. Full-document rows are checked too.
    cache = {}
    for corpus in CORPORA:
        for seed in (42, 123, 456):
            path = RESULTS / f"scores_{corpus}_seed{seed}.csv"
            cache[(corpus, seed)] = pd.read_csv(path)
    for _, rec in tests.iterrows():
        frame = cache[(rec["corpus"], int(rec["seed"]))]
        prefix = PREFIX[rec["similarity_condition"]]
        column = f"s_{'mean' if rec['aggregation'] == 'zipfit_mean' else 'max'}_{prefix}_{rec['suite']}"
        scores = frame[column].to_numpy(dtype=float)
        cr = frame[rec["cr_axis"]].to_numpy(dtype=float)
        buckets = buckets_of(cr)
        excess, gap, p_ex, p_gap, n_mid, n_high = permutation(scores, buckets)
        sp = float("nan")
        if np.std(scores) > 0 and np.std(cr) > 0 and len(scores) >= 3:
            sp = float(stats.spearmanr(scores, cr).statistic)
        checked += 1
        if abs(excess - float(rec["excess_mid"])) > 1e-9:
            mismatches.append(("excess", rec["corpus"], int(rec["seed"]), rec["suite"], excess, rec["excess_mid"]))
        if not (np.isnan(gap) and np.isnan(rec["mean_diff"])) and abs(gap - float(rec["mean_diff"])) > 1e-9:
            mismatches.append(("gap", rec["corpus"], int(rec["seed"]), rec["suite"], gap, rec["mean_diff"]))
        if abs(p_ex - float(rec["perm_excess_p"])) > 1e-12:
            mismatches.append(("p_excess", rec["corpus"], int(rec["seed"]), rec["suite"], p_ex, rec["perm_excess_p"]))
        if not (np.isnan(p_gap) and np.isnan(rec["perm_diff_p"])) and abs(p_gap - float(rec["perm_diff_p"])) > 1e-12:
            mismatches.append(("p_gap", rec["corpus"], int(rec["seed"]), rec["suite"], p_gap, rec["perm_diff_p"]))
        if np.isfinite(sp) and abs(sp - float(rec["spearman_score_cr"])) > 1e-9:
            mismatches.append(("spearman", rec["corpus"], int(rec["seed"]), rec["suite"], sp, rec["spearman_score_cr"]))
        pass_a = bool(excess > 0 and p_ex < ALPHA)
        pass_b = bool(np.isfinite(gap) and gap > 0 and p_gap < ALPHA)
        if pass_a != bool(rec["pass_A"]) or pass_b != bool(rec["pass_B"]):
            mismatches.append(("pass", rec["corpus"], int(rec["seed"]), rec["suite"], (pass_a, pass_b), (bool(rec["pass_A"]), bool(rec["pass_B"]))))
        if rec["cr_axis"] == "cr_lz4_win":
            low_gap, low_p, n_mid_low, n_low = low_band(scores, buckets)
            low_eligible = n_mid_low >= MIN_BAND_N and n_low >= MIN_BAND_N
            gold = bool(low_eligible and np.isfinite(low_gap) and low_gap > 0 and low_p < ALPHA)
            monotone = bool(
                np.isfinite(sp) and sp < MONOTONE_SPEARMAN and low_eligible and np.isfinite(low_gap) and low_gap < 0
            )
            if gold != bool(rec["goldilocks_seed"]) or monotone != bool(rec["monotone_seed"]):
                mismatches.append(("gold", rec["corpus"], int(rec["seed"]), rec["suite"], (gold, monotone), (bool(rec["goldilocks_seed"]), bool(rec["monotone_seed"]))))
            if np.isfinite(low_gap) and abs(low_gap - float(rec["mid_minus_low"])) > 1e-9:
                mismatches.append(("mid_low", rec["corpus"], int(rec["seed"]), rec["suite"], low_gap, rec["mid_minus_low"]))
        if len(mismatches) >= 8:
            break
    if mismatches:
        print(json.dumps({"checked_before_stop": checked, "mismatches": mismatches[:8]}, default=str, indent=2))
        raise SystemExit(1)

    # Calls from the recomputed pass bits, not from decision.json's stored call alone.
    recomputed_calls = {}
    for condition in PREFIX:
        recomputed_calls[condition] = {}
        for family, suites in FAMILIES.items():
            recomputed_calls[condition][family] = {}
            for aggregation in ("zipfit_mean", "zipmix_max"):
                for axis in ("cr_lz4_win", "cr_lz4_full"):
                    collapsed = []
                    for corpus in CORPORA:
                        for suite in suites:
                            part = tests[
                                (tests["similarity_condition"] == condition)
                                & (tests["source_family"] == family)
                                & (tests["aggregation"] == aggregation)
                                & (tests["cr_axis"] == axis)
                                & (tests["corpus"] == corpus)
                                & (tests["suite"] == suite)
                            ]
                            # Goldilocks and monotone are seed-level in tests.csv. Majority of seeds.
                            collapsed.append({
                                "corpus": corpus,
                                "suite": suite,
                                "pass_A": majority(part["pass_A"].tolist()),
                                "pass_B": majority(part["pass_B"].tolist()),
                                "gold": majority(part["goldilocks_seed"].tolist()),
                                "monotone": majority(part["monotone_seed"].tolist()),
                            })
                    recomputed_calls[condition][family][f"{aggregation}__{axis}"] = q2_call(collapsed)

    decision = json.loads((RESULTS / "decision.json").read_text())
    call_mismatches = []
    for condition, families in recomputed_calls.items():
        for family, axes in families.items():
            for key, call in axes.items():
                stored = decision["calls"][condition][family][key]
                if stored != call:
                    call_mismatches.append((condition, family, key, stored, call))
    if call_mismatches:
        print(json.dumps({"call_mismatches": call_mismatches}, indent=2))
        raise SystemExit(1)

    # Headline ranges from tests.csv, quoted by the report writer.
    headlines = {}
    window = tests[(tests["aggregation"] == "zipfit_mean") & (tests["cr_axis"] == "cr_lz4_win")]
    for condition in PREFIX:
        for family in FAMILIES:
            part = window[(window["similarity_condition"] == condition) & (window["source_family"] == family)]
            gaps = part["mean_diff"].to_numpy(dtype=float)
            headlines[f"{condition}_{family}"] = {
                "n": int(len(part)),
                "n_pass_B": int(part["pass_B"].sum()),
                "n_pass_A": int(part["pass_A"].sum()),
                "mean_gap_min": float(gaps.min()),
                "mean_gap_max": float(gaps.max()),
                "excess_min": float(part["excess_mid"].min()),
                "excess_max": float(part["excess_mid"].max()),
                "spearman_min": float(part["spearman_score_cr"].min()),
                "spearman_max": float(part["spearman_score_cr"].max()),
                "call_zipfit_window": recomputed_calls[condition][family]["zipfit_mean__cr_lz4_win"],
                "call_zipmix_window": recomputed_calls[condition][family]["zipmix_max__cr_lz4_win"],
            }
    payload = {
        "checked_rows": int(len(tests)),
        "mismatches": 0,
        "calls": recomputed_calls,
        "headlines_zipfit_window": headlines,
        "match": decision["labels"]["L3"].get("match"),
        "match_median_abs_miss": decision["labels"]["L3"].get("match_median_abs_miss"),
        "match_frac_within_16": decision["labels"]["L3"].get("match_frac_within_16"),
    }
    (RESULTS / "qa_recompute.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["headlines_zipfit_window"], indent=2))
    print("qa_recompute_ok", payload["checked_rows"])


if __name__ == "__main__":
    main()
