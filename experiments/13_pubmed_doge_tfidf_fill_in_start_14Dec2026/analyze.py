#!/usr/bin/env python3
"""Experiment 13 analysis: frozen PREREG rule for the PubMed TF-IDF-on-DoGE fill-in."""
from __future__ import annotations
import argparse, glob, json, math, re
from pathlib import Path
import numpy as np

DRAWS = 20000
PRIMARY = ("doge_tilt4x", "doge_tfidf_tilt4x", "fresh_target")
SECONDARY = [
    ("doge_tilt4x", "doge", "fresh_target"), ("doge_tilt4x", "doge", "fresh_broad"),
    ("doge_tfidf_tilt4x", "doge", "fresh_target"), ("doge_tfidf_tilt4x", "doge", "fresh_broad"),
    ("doge_tilt2x", "doge", "fresh_target"), ("doge_tilt2x", "doge", "fresh_broad"),
    ("doge_tilt2x", "doge_tilt4x", "fresh_target"), ("doge_tilt2x", "doge_tilt4x", "fresh_broad"),
]


def load(roots):
    out = {}
    for root in roots:
        for f in glob.glob(str(Path(root) / "**" / "metrics.json"), recursive=True):
            m = json.loads(Path(f).read_text())
            if m.get("status") != "complete":
                continue
            out[(m["arm"], int(m["seed"]))] = {k: m["metrics"][k]["nll"] for k in ("fresh_target", "fresh_broad")}
    return out


def sign_p(diff):
    neg, pos = int((diff < 0).sum()), int((diff > 0).sum())
    n = neg + pos
    k = min(neg, pos)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else float("nan")
    return neg, pos, p


def contrast(cells, a, b, split):
    seeds = sorted(s for (arm, s) in cells if arm == a and (b, s) in cells)
    d = np.array([cells[(a, s)][split] - cells[(b, s)][split] for s in seeds])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(DRAWS, len(d)))
    bs = d[idx].mean(1)
    neg, pos, p = sign_p(d)
    return {"a": a, "b": b, "split": split, "n": len(d), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "neg": neg, "pos": pos, "sign_p": p, "seeds": seeds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cells = load(a.runs)
    prim = contrast(cells, *PRIMARY)
    lo, hi = prim["ci95"]
    call = "N1_holds_pubmed_stacked" if lo > -0.010 else ("N1_withdrawn_pubmed_stacked" if hi < -0.010 else "unresolved")
    res = {"n_cells": len(cells), "primary": prim, "call": call, "secondary": [contrast(cells, *c) for c in SECONDARY]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "analysis.json").write_text(json.dumps(res, indent=1))
    f = lambda x: f"{x:+.5f}"
    L = [f"cells complete: {len(cells)}", f"CALL: {call}", "", "| Contrast | Split | n | Mean | 95% CI | neg/pos | sign p |", "|---|---|---|---|---|---|---|"]
    for r in [prim] + res["secondary"]:
        L.append(f"| {r['a']} - {r['b']} | {r['split']} | {r['n']} | {f(r['mean'])} | [{f(r['ci95'][0])}, {f(r['ci95'][1])}] | {r['neg']}/{r['pos']} | {r['sign_p']:.3g} |")
    (a.out / "analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
