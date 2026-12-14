#!/usr/bin/env python3
"""Experiment 09 analysis (CPU only, no LLM). Reads */metrics.json under one or more run directories,
pairs arms by training seed and writes analysis.json + analysis.md (into --write-to or the first --output-dir).

Units: held-out NLL in nats/token, lower is better. Every difference is "first arm minus second arm",
so a negative value favors the first arm. Resampling unit = training seed (20,000 paired bootstrap draws,
numpy seed 0). Sign test = exact two-sided binomial over non-tied seeds. Holm over the primary family.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel

SPLITS = ("fresh_target", "fresh_broad", "target", "broad")
PRIMARY = [  # (first, second, split) -- Holm family, m = 3
    ("doge_tilt4x", "doge", "fresh_target"),
    ("doge_tilt4x", "doge_tilt4x_shuffled", "fresh_target"),
    ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_target"),
]
GUARD = ("doge_tilt4x", "doge", "fresh_broad")
SECONDARY = [
    ("doge_tilt4x_shuffled", "doge", "fresh_target"),
    ("doge_tilt4x_shuffled", "doge", "fresh_broad"),
    ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_broad"),
    ("within_domain_conditional", "within_meanzip_tilt4x", "fresh_target"),
    ("within_domain_conditional", "within_meanzip_tilt4x", "fresh_broad"),
    ("within_domain_conditional", "token_proportional", "fresh_target"),
    ("within_domain_conditional", "token_proportional", "fresh_broad"),
    ("within_tfidf_tilt4x", "token_proportional", "fresh_target"),
    ("within_tfidf_tilt4x", "token_proportional", "fresh_broad"),
    ("within_meanzip_tilt4x", "token_proportional", "fresh_target"),
    ("zipmix_domain_bin", "doge", "fresh_target"),
    ("zipmix_domain_bin", "doge", "fresh_broad"),
    ("zipmix_domain_bin", "domain_matched_zipmix", "fresh_target"),
    ("zipmix_domain_bin", "domain_matched_zipmix", "fresh_broad"),
    ("doge_tilt4x", "zipmix_domain_bin", "fresh_target"),
    ("doge_tilt4x", "zipmix_domain_bin", "fresh_broad"),
]
B = 20000
BROAD_LIMIT = 0.010
TFIDF_MARGIN = 0.010


def load(dirs):
    table, cost = {}, {}
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "*_seed*" / "metrics.json"))):
            m = json.loads(Path(f).read_text())
            if m.get("status") != "complete":
                continue
            key = (m["arm"], int(m["seed"]))
            if key in table:
                raise ValueError(f"duplicate cell {key}")
            table[key] = {s: float(m["metrics"][s]["nll"]) for s in SPLITS}
            cost[key] = (float(m["total_stage_wall_seconds"]), float(m["total_training_flops_proxy"]))
    return table, cost


def paired(table, a, b, split):
    seeds = sorted({s for (arm, s) in table if arm == a} & {s for (arm, s) in table if arm == b})
    return seeds, np.array([table[(a, s)][split] - table[(b, s)][split] for s in seeds])


def stats(diff):
    rng = np.random.default_rng(0)
    n = len(diff)
    idx = rng.integers(0, n, size=(B, n))
    boot = diff[idx].mean(axis=1)
    neg, pos = int((diff < 0).sum()), int((diff > 0).sum())
    sign_p = float(binomtest(neg, neg + pos, 0.5).pvalue) if neg + pos else 1.0
    t_p = float(ttest_rel(diff, np.zeros_like(diff)).pvalue) if n > 1 else float("nan")
    return {
        "n_seeds": n, "mean": float(diff.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "neg": neg, "pos": pos, "tie": n - neg - pos, "sign_p": sign_p, "paired_t_p": t_p,
        "per_seed": [float(x) for x in diff],
    }


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def analyze(dirs):
    table, cost = load(dirs)
    arms = sorted({a for a, _ in table})
    per_arm = {}
    for a in arms:
        seeds = sorted(s for (x, s) in table if x == a)
        per_arm[a] = {"n_seeds": len(seeds), "seeds": seeds,
                      **{s: float(np.mean([table[(a, k)][s] for k in seeds])) for s in SPLITS},
                      "mean_wall_seconds_incl_shared_proxy": float(np.mean([cost[(a, k)][0] for k in seeds])),
                      "mean_flops_proxy_incl_shared_proxy": float(np.mean([cost[(a, k)][1] for k in seeds]))}
    out = {"per_arm": per_arm, "primary": [], "secondary": []}
    for a, b, split in PRIMARY:
        seeds, d = paired(table, a, b, split)
        out["primary"].append({"first": a, "second": b, "split": split, "seeds": seeds, **stats(d)})
    adj_sign = holm([r["sign_p"] for r in out["primary"]])
    adj_t = holm([r["paired_t_p"] for r in out["primary"]])
    for r, hs, ht in zip(out["primary"], adj_sign, adj_t):
        r["holm_sign_p"], r["holm_t_p"] = hs, ht
    for a, b, split in SECONDARY:
        seeds, d = paired(table, a, b, split)
        if len(d):
            out["secondary"].append({"first": a, "second": b, "split": split, "seeds": seeds, **stats(d)})
    p1, p2, p3 = out["primary"]
    _, g = paired(table, *GUARD)
    guard = stats(g)
    out["guard"] = {"first": GUARD[0], "second": GUARD[1], "split": GUARD[2], **guard}
    sig = lambda r: r["holm_sign_p"] < 0.05 and r["ci95"][1] < 0
    c_p1, c_p2 = sig(p1), sig(p2)
    c_guard = guard["ci95"][1] <= BROAD_LIMIT
    zip_worse = p3["mean"] > TFIDF_MARGIN and p3["holm_sign_p"] < 0.05 and p3["ci95"][0] > 0
    zip_ok = p3["ci95"][1] < TFIDF_MARGIN
    if not c_p1 or not c_p2:
        verdict = "REFUTED_no_gain_beyond_doge" if not c_p1 else "REFUTED_gain_not_from_alignment"
    elif not c_guard:
        verdict = "PARTIAL_target_gain_with_broad_cost"
    elif zip_worse:
        verdict = "PARTIAL_alignment_helps_but_compression_worse_than_tfidf"
    elif zip_ok:
        verdict = "CONFIRMED"
    else:
        verdict = "PARTIAL_alignment_helps_compression_not_distinguishable_from_tfidf"
    out["gate"] = {"P1_doge_tilt_beats_doge": c_p1, "P2_ranking_matters": c_p2, "broad_guard_ok": c_guard,
                   "zip_not_worse_than_tfidf_by_margin": zip_ok, "zip_worse_than_tfidf": zip_worse, "verdict": verdict}
    out["n_cells"] = len(table)
    return out


def fmt(r):
    return (f"| {r['first']} - {r['second']} | {r['split']} | {r['n_seeds']} | {r['mean']:+.5f} "
            f"[{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}] | {r['neg']}/{r['pos']}/{r['tie']} | {r['sign_p']:.3g} | {r['paired_t_p']:.3g} |")


def write_md(out, path):
    L = ["# Experiment 09 analysis (generated by analyze.py, no LLM)", "",
         f"Cells: {out['n_cells']}. Verdict: **{out['gate']['verdict']}**. Gate: {json.dumps(out['gate'])}", "",
         "## Per-arm mean held-out NLL (nats/token, lower is better)", "",
         "| Arm | seeds | fresh_target | fresh_broad | target | broad | mean wall s (incl. shared proxy) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for a, v in out["per_arm"].items():
        L.append(f"| {a} | {v['n_seeds']} | {v['fresh_target']:.5f} | {v['fresh_broad']:.5f} | {v['target']:.5f} | {v['broad']:.5f} | {v['mean_wall_seconds_incl_shared_proxy']:.0f} |")
    hdr = ["| Contrast (first - second) | split | seeds | mean [95% seed-bootstrap CI] | neg/pos/tie | sign p | paired t p |", "|---|---|---:|---|---:|---:|---:|"]
    L += ["", "## Primary family (Holm, m = 3)", ""] + hdr
    for r in out["primary"]:
        L.append(fmt(r) + f" Holm sign p = {r['holm_sign_p']:.3g}; Holm t p = {r['holm_t_p']:.3g}")
    L += ["", "## Broad guard", ""] + hdr + [fmt(out["guard"])]
    L += ["", "## Secondary (unadjusted)", ""] + hdr + [fmt(r) for r in out["secondary"]]
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--write-to", type=Path, default=None)
    args = ap.parse_args()
    out = analyze(args.output_dir)
    dest = args.write_to or args.output_dir[0]
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    write_md(out, dest / "analysis.md")
    print(json.dumps(out["gate"]))


if __name__ == "__main__":
    main()

