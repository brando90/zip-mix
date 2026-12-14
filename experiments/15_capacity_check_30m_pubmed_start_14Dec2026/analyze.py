#!/usr/bin/env python3
"""Experiment 15 analysis: frozen PREREG rule (C1-C3, Holm over 3) for the ~30M capacity check."""
from __future__ import annotations
import argparse, glob, json, math
from pathlib import Path
import numpy as np

DRAWS = 20000
PRIMARY = [("C1", "within_domain_conditional", "token_proportional", "fresh_target"),
           ("C2", "doge_tilt4x", "doge", "fresh_target"),
           ("C3", "doge_tilt4x", "doge_tfidf_tilt4x", "fresh_target")]
SECONDARY = [("within_domain_conditional", "token_proportional", "fresh_broad"), ("doge_tilt4x", "doge", "fresh_broad"),
             ("doge_tilt4x", "doge_tfidf_tilt4x", "fresh_broad"),
             ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_target"), ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_broad"),
             ("doge_tfidf_tilt4x", "doge", "fresh_target"), ("doge_tfidf_tilt4x", "doge", "fresh_broad"),
             ("doge", "token_proportional", "fresh_target"), ("doge", "token_proportional", "fresh_broad")]


def load(roots):
    out = {}
    for root in roots:
        for f in glob.glob(str(Path(root) / "**" / "metrics.json"), recursive=True):
            m = json.loads(Path(f).read_text())
            if m.get("status") == "complete":
                out[(m["arm"], int(m["seed"]))] = {k: m["metrics"][k]["nll"] for k in ("fresh_target", "fresh_broad")}
    return out


def sign_p(d):
    neg, pos = int((d < 0).sum()), int((d > 0).sum()); n = neg + pos; k = min(neg, pos)
    return neg, pos, (min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else float("nan"))


def contrast(cells, a, b, split):
    seeds = sorted(s for (arm, s) in cells if arm == a and (b, s) in cells)
    d = np.array([cells[(a, s)][split] - cells[(b, s)][split] for s in seeds])
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), size=(DRAWS, len(d)))].mean(1)
    neg, pos, p = sign_p(d)
    return {"a": a, "b": b, "split": split, "n": len(d), "mean": float(d.mean()),
            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "neg": neg, "pos": pos, "sign_p": p}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); cells = load(a.runs)
    prim = [dict(contrast(cells, x, y, s), id=i) for i, x, y, s in PRIMARY]
    order = sorted(range(3), key=lambda j: prim[j]["sign_p"]); run = 0.0
    for r, j in enumerate(order):
        run = max(run, min(1.0, (3 - r) * prim[j]["sign_p"])); prim[j]["holm_p"] = run
    c1, c2, c3 = prim
    c1h, c2h = c1["ci95"][1] < 0, c2["ci95"][1] < 0
    c3call = "N1_holds_30m" if c3["ci95"][0] > -0.010 else ("N1_withdrawn_30m" if c3["ci95"][1] < -0.010 else "unresolved")
    if c1h and c2h and c3call == "N1_holds_30m": overall = "claims_survive_capacity"
    elif c1["ci95"][0] > 0 or c2["ci95"][0] > 0 or c3call == "N1_withdrawn_30m": overall = "claims_flip"
    else: overall = "mixed"
    res = {"n_cells": len(cells), "primary": prim, "C1_holds": c1h, "C2_holds": c2h, "C3": c3call, "overall": overall,
           "secondary": [contrast(cells, *c) for c in SECONDARY]}
    a.out.mkdir(parents=True, exist_ok=True); (a.out / "analysis.json").write_text(json.dumps(res, indent=1))
    f = lambda x: f"{x:+.5f}"
    L = [f"cells complete: {len(cells)}", f"C1_holds={c1h} C2_holds={c2h} C3={c3call} OVERALL={overall}", "",
         "| Id | Contrast | Split | n | Mean | 95% CI | neg/pos | sign p | Holm p |", "|---|---|---|---|---|---|---|---|---|"]
    for r in prim:
        L.append(f"| {r['id']} | {r['a']} - {r['b']} | {r['split']} | {r['n']} | {f(r['mean'])} | [{f(r['ci95'][0])}, {f(r['ci95'][1])}] | {r['neg']}/{r['pos']} | {r['sign_p']:.3g} | {r['holm_p']:.3g} |")
    for r in res["secondary"]:
        L.append(f"| sec | {r['a']} - {r['b']} | {r['split']} | {r['n']} | {f(r['mean'])} | [{f(r['ci95'][0])}, {f(r['ci95'][1])}] | {r['neg']}/{r['pos']} | {r['sign_p']:.3g} | |")
    (a.out / "analysis.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
