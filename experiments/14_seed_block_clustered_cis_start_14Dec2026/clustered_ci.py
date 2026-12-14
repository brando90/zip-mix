#!/usr/bin/env python3
"""Seed x evaluation-block clustered bootstrap CIs for the headline Exp09/Exp11/Exp13 contrasts.

For each contrast (arm A - arm B, split), D[s, b] = NLL_A(seed s, block b) - NLL_B(seed s, block b)
on the same fresh eval_window2 blocks (blocks are all 128 tokens, so the block mean equals the token mean
reported in metrics.json). We report:
  - seed-only bootstrap (blocks fixed; this is what results.md used),
  - block-only bootstrap (seeds fixed),
  - two-way (seed x block) pigeonhole bootstrap: resample seeds and blocks independently, with replacement,
    paired across arms. This is the CI that accounts for the eval set being a sample too.
20,000 draws, numpy default_rng(0). Reads runs/<...>/<arm>_seed<s>/heldout_nll.npz directly.
"""
from __future__ import annotations
import argparse, json, glob, os, re
from pathlib import Path
import numpy as np

DRAWS = 20000
EXP09 = [
    ("within_domain_conditional", "token_proportional", "fresh_target"),
    ("within_domain_conditional", "token_proportional", "fresh_broad"),
    ("doge_tilt4x", "doge", "fresh_target"),
    ("doge_tilt4x", "doge", "fresh_broad"),
    ("doge_tilt4x", "doge_tilt4x_shuffled", "fresh_target"),
    ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_target"),
    ("within_domain_conditional", "within_meanzip_tilt4x", "fresh_target"),
    ("zipmix_domain_bin", "domain_matched_zipmix", "fresh_target"),
    ("zipmix_domain_bin", "doge", "fresh_broad"),
]
EXP11 = [
    ("within_domain_conditional", "token_proportional", "fresh_target"),
    ("doge_tilt4x", "doge", "fresh_target"),
    ("doge_tilt4x", "doge", "fresh_broad"),
    ("doge_tilt4x", "doge_tilt4x_shuffled", "fresh_target"),
    ("doge_tilt4x", "doge_tfidf_tilt4x", "fresh_target"),
    ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_target"),
    ("zipmix_domain_bin", "domain_matched_zipmix", "fresh_target"),
    ("zipmix_domain_bin", "doge", "fresh_broad"),
]
EXP13 = [
    ("doge_tilt4x", "doge_tfidf_tilt4x", "fresh_target"),
    ("doge_tilt4x", "doge", "fresh_target"),
    ("doge_tilt4x", "doge", "fresh_broad"),
    ("doge_tfidf_tilt4x", "doge", "fresh_target"),
    ("doge_tfidf_tilt4x", "doge", "fresh_broad"),
    ("doge_tilt2x", "doge", "fresh_target"),
    ("doge_tilt2x", "doge", "fresh_broad"),
]

EXP15 = [
    ("within_domain_conditional", "token_proportional", "fresh_target"),
    ("doge_tilt4x", "doge", "fresh_target"),
    ("doge_tilt4x", "doge_tfidf_tilt4x", "fresh_target"),
    ("doge_tilt4x", "doge", "fresh_broad"),
    ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_target"),
]


def load(root: Path):
    cells = {}
    for f in glob.glob(str(root / "**" / "heldout_nll.npz"), recursive=True):
        d = Path(f).parent
        m = re.fullmatch(r"(.+)_seed(\d+)", d.name)
        if not m:
            continue
        met = d / "metrics.json"
        if not met.exists() or json.loads(met.read_text()).get("status") != "complete":
            continue
        cells[(m.group(1), int(m.group(2)))] = np.load(f)
    return cells


def boot(D: np.ndarray, rng, mode: str):
    nS, nB = D.shape
    if mode == "seed":
        CS = rng.multinomial(nS, np.full(nS, 1 / nS), size=DRAWS)
        return (CS @ D.mean(1)) / nS
    if mode == "block":
        CB = rng.multinomial(nB, np.full(nB, 1 / nB), size=DRAWS)
        return (CB @ D.mean(0)) / nB
    CS = rng.multinomial(nS, np.full(nS, 1 / nS), size=DRAWS)
    CB = rng.multinomial(nB, np.full(nB, 1 / nB), size=DRAWS)
    return ((CS @ D) * CB).sum(1) / (nS * nB)


def contrast(cells, a, b, split):
    seeds = sorted(s for (arm, s) in cells if arm == a and (b, s) in cells)
    if not seeds:
        return None
    key = split + "_nll"
    A = np.stack([cells[(a, s)][key] for s in seeds])
    B = np.stack([cells[(b, s)][key] for s in seeds])
    da = np.stack([cells[(a, s)][split + "_domain"] for s in seeds])
    assert (da == da[0]).all(), "eval blocks differ across cells"
    D = A - B
    rng = np.random.default_rng(0)
    out = {"a": a, "b": b, "split": split, "n_seeds": len(seeds), "n_blocks": int(D.shape[1]),
           "mean": float(D.mean()), "seeds": seeds}
    for mode in ("seed", "block", "two_way"):
        x = boot(D, rng, mode)
        out[f"ci_{mode}"] = [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    out["two_way_excludes_0"] = bool(out["ci_two_way"][0] > 0 or out["ci_two_way"][1] < 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", nargs=3, metavar=("LABEL", "FAMILY", "RUNS_ROOT"), required=True,
                    help="e.g. --set pubmed_exp09 EXP09 path/to/runs")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    fam = {"EXP09": EXP09, "EXP11": EXP11, "EXP13": EXP13, "EXP15": EXP15}
    rows = []
    for label, family, root in args.set:
        cells = load(Path(root))
        for a, b, split in fam[family]:
            r = contrast(cells, a, b, split)
            if r:
                r["set"] = label
                rows.append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "clustered_ci.json").write_text(json.dumps(rows, indent=1))
    f = lambda x: f"{x:+.5f}"
    L = ["| Set | Contrast | Split | Seeds x blocks | Mean | Seed-only 95% CI | Block-only 95% CI | Seed x block 95% CI | Excl. 0 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['set']} | {r['a']} - {r['b']} | {r['split']} | {r['n_seeds']} x {r['n_blocks']} | {f(r['mean'])} | "
                 f"[{f(r['ci_seed'][0])}, {f(r['ci_seed'][1])}] | [{f(r['ci_block'][0])}, {f(r['ci_block'][1])}] | "
                 f"[{f(r['ci_two_way'][0])}, {f(r['ci_two_way'][1])}] | {'yes' if r['two_way_excludes_0'] else 'no'} |")
    (args.out / "clustered_ci.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
