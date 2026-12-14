#!/usr/bin/env python3
"""Experiment 10: non-topical reference control for the Experiment 02 B4-B5 > B6-B7 slope (suggestion p9).

Scores the same 45,000 length-controlled 2,048-byte document windows (3 corpora x seeds 42/123/456 x 5,000)
against two NON-topical references of 32 blocks x 2,048 bytes each, with the identical gzip-9 1-NCD code
(prior_core.score_one):
  nt_fiction: one 2,048-byte slice (bytes 40,000..42,047) from each of 32 distinct English Project Gutenberg books
              (>= 200 KB, deduplicated by slice prefix, no license/boilerplate text).
  nt_web:     32 first-2,048-byte windows from the SAME corpus, drawn with shuffle seed 777 and excluding
              every window in the 45,000-window draw (generic same-distribution text, no target topic).
The topical similarities are the published length-controlled scores (phase3_4_length_controlled/results),
joined by window sha256 after verifying the re-streamed draw is identical.

Question: is the residual B4-B5 advantage target-specific (topical), or generic compressibility that any
reference shows? Excess = topical similarity minus non-topical similarity, per window.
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
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
EXP02 = HERE.parent / "02_alignment_prior_analysis"
LCDIR = EXP02 / "phase3_4_length_controlled"
sys.path.insert(0, str(EXP02 / "scripts"))
sys.path.insert(0, str(LCDIR))
import length_controlled as lc  # noqa: E402
import prior_core as pc  # noqa: E402
import run_length_controlled as base  # noqa: E402

RESULTS = HERE / "results"
PUB = LCDIR / "results"
CORPORA = ("fineweb_edu", "dclm", "pile")
SEEDS = (42, 123, 456)
TOPICAL = tuple(lc.L1_SUITES) + tuple(lc.L2_SUITES)
NT = ("nt_fiction", "nt_web")
MID, HIGH = (3, 4), (5, 6)
N_PERM, PERM_SEED = 10000, 42
WEB_SEED = 777
FICTION_OFFSET = 40000
GUTENBERG_SOURCES = (("manu/project_gutenberg", None, "en"), ("sedthh/gutenberg_english", None, "train"))


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_fiction(n=32):
    from datasets import load_dataset
    last = None
    for path, name, split in GUTENBERG_SOURCES:
        try:
            ds = load_dataset(path, name, split=split, streaming=True) if name else load_dataset(path, split=split, streaming=True)
            blocks, meta, seen_prefix = [], [], set()
            for i, ex in enumerate(ds):
                text = ex.get("text") or ""
                raw = text.encode("utf-8")
                if len(raw) < 200_000:
                    continue  # long books only, so the slice is deep inside the body text
                if raw[FICTION_OFFSET:FICTION_OFFSET + 80] in seen_prefix:
                    continue  # duplicate editions of the same book
                low = raw[FICTION_OFFSET:FICTION_OFFSET + lc.WINDOW_BYTES].lower()
                if b"gutenberg" in low or b"copyright" in low or b"license" in low:
                    continue
                block = raw[FICTION_OFFSET:FICTION_OFFSET + lc.WINDOW_BYTES]
                letters = sum(c.isalpha() for c in block.decode("utf-8", errors="replace"))
                ascii_frac = sum(b < 128 for b in block) / len(block)
                if ascii_frac < 0.98 or letters < 0.6 * len(block):
                    continue  # keep English prose; skip non-Latin scripts and tables
                seen_prefix.add(raw[FICTION_OFFSET:FICTION_OFFSET + 80])
                blocks.append(block)
                meta.append({"source": path, "row": i, "sha256": sha(block),
                             "prefix": " ".join(block.decode("utf-8", errors="replace").split())[:80]})
                if len(blocks) >= n:
                    return blocks, meta
                if i > 5000:
                    break
        except Exception as e:  # try the next Gutenberg mirror
            last = e
            print(f"gutenberg source {path} failed: {e}", flush=True)
    raise RuntimeError(f"could not build fiction reference: {last}")


def published(corpus, seed):
    return pd.read_csv(PUB / f"scores_{corpus}_seed{seed}.csv")


def build_web(corpus, exclude: set, n=32):
    rows, meta = base.stream_documents(corpus, 400, WEB_SEED, lc.SHUFFLE_BUFFER, max_seen=200_000)
    blocks, info = [], []
    for r in rows:
        w = r["window"]
        if sha(w) in exclude:
            continue
        blocks.append(w)
        info.append({"sha256": sha(w), "prefix": r["text_prefix"][:80], "cr_lz4_win": len(lz4.frame.compress(w)) / len(w)})
        if len(blocks) >= n:
            break
    if len(blocks) < n:
        raise RuntimeError(f"only {len(blocks)} web reference windows for {corpus}")
    return blocks, info


_P = None


def _init(p):
    global _P
    _P = p


def _score(w):
    row = pc.score_one(w, _P, level=pc.GZIP_LEVEL, ks=())
    row["cr_lz4_win"] = len(lz4.frame.compress(w)) / float(lc.WINDOW_BYTES)
    return row


def score_draw(corpus, seed, refs, workers):
    out_csv = RESULTS / f"nt_scores_{corpus}_seed{seed}.csv"
    if out_csv.exists():
        return
    pub = published(corpus, seed)
    t0 = time.time()
    rows, meta = base.stream_documents(corpus, lc.N_DOCS, seed, lc.SHUFFLE_BUFFER, max_seen=200_000)
    shas = [sha(r["window"]) for r in rows]
    if shas != pub["window_sha256"].tolist():
        raise RuntimeError(f"{corpus} seed {seed}: re-streamed draw differs from the published draw")
    prepared = pc.prepare_suites({"nt_fiction": refs["nt_fiction"], "nt_web": refs[f"nt_web_{corpus}"]})
    with Pool(workers, initializer=_init, initargs=(prepared,)) as pool:
        scored = pool.map(_score, [r["window"] for r in rows], chunksize=50)
    frame = pd.DataFrame(scored)
    frame.insert(0, "window_sha256", shas)
    frame.insert(0, "doc_id", pub["doc_id"].tolist())
    frame.to_csv(out_csv, index=False)
    print(f"{corpus} seed {seed}: scored {len(frame)} in {time.time() - t0:.0f}s", flush=True)


def band_test(scores, buckets):
    return lc.permutation_band_diff(scores, buckets, MID, HIGH, n_perm=N_PERM, seed=PERM_SEED)


def analyze():
    rows = []
    for corpus in CORPORA:
        for seed in SEEDS:
            pub = published(corpus, seed)
            nt = pd.read_csv(RESULTS / f"nt_scores_{corpus}_seed{seed}.csv")
            assert (nt["window_sha256"].values == pub["window_sha256"].values).all()
            cr = nt["cr_lz4_win"].to_numpy(float)
            b = pc.assign_p7_array(cr)
            for agg, pre in (("zipfit_mean", "s_mean"), ("zipmix_max", "s_max")):
                ntv = {k: nt[f"{pre}_{k}"].to_numpy(float) for k in NT}
                ntt = {k: band_test(v, b) for k, v in ntv.items()}
                for suite in TOPICAL:
                    top = pub[f"{pre}_{suite}"].to_numpy(float)
                    tt = band_test(top, b)
                    rec = {"corpus": corpus, "seed": seed, "aggregation": agg, "suite": suite,
                           "family": "L1" if suite in lc.L1_SUITES else "L2",
                           "gap_topical": tt["mean_diff"], "p_topical": tt["p"],
                           "spearman_topical_cr": float(spearmanr(top, cr).statistic),
                           "n_mid": tt["n_left"], "n_high": tt["n_right"]}
                    for k in NT:
                        ex = top - ntv[k]
                        et = band_test(ex, b)
                        rec.update({f"gap_{k}": ntt[k]["mean_diff"], f"p_{k}": ntt[k]["p"],
                                    f"spearman_{k}_cr": float(spearmanr(ntv[k], cr).statistic),
                                    f"gap_excess_{k}": et["mean_diff"], f"p_excess_{k}": et["p"],
                                    f"spearman_excess_{k}_cr": float(spearmanr(ex, cr).statistic),
                                    f"ratio_{k}": ntt[k]["mean_diff"] / tt["mean_diff"] if tt["mean_diff"] else float("nan")})
                    rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tests.csv", index=False)
    return df, decide(df)


def decide(df):
    """Frozen call (PREREG.md), on ZIP-FIT mean, window CR, nt_web as the primary non-topical reference."""
    d = df[df.aggregation == "zipfit_mean"]
    calls = {}
    for k in NT:
        corpus_pass, ratios = {}, []
        for corpus in CORPORA:
            suites_pass = 0
            for suite in TOPICAL:
                s = d[(d.corpus == corpus) & (d.suite == suite)]
                seeds_pass = int(((s[f"gap_excess_{k}"] > 0) & (s[f"p_excess_{k}"] < 0.05)).sum())
                suites_pass += seeds_pass >= 2
            corpus_pass[corpus] = int(suites_pass)
            ratios += d[d.corpus == corpus][f"ratio_{k}"].tolist()
        n_corpora_pass = sum(v >= 4 for v in corpus_pass.values())
        med_ratio = float(np.median(ratios))
        if n_corpora_pass == len(CORPORA):
            call = "topical_residual"
        elif n_corpora_pass <= 1 and med_ratio >= 0.5:
            call = "generic_compressibility"
        else:
            call = "mixed"
        calls[k] = {"call": call, "suites_passing_excess_B_per_corpus": corpus_pass,
                    "corpora_passing": n_corpora_pass, "median_ratio_nontopical_gap_over_topical_gap": med_ratio}
    calls["primary_call"] = calls["nt_web"]["call"]
    return calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--build-refs-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    ref_path = RESULTS / "reference_blocks.json"
    if not a.analyze_only:
        if ref_path.exists():
            raw = json.loads(ref_path.read_text())
            refs = {k: [bytes.fromhex(h) for h in v] for k, v in raw["blocks_hex"].items()}
        else:
            exclude = set()
            for c in CORPORA:
                for s in SEEDS:
                    exclude |= set(published(c, s)["window_sha256"])
            refs, meta = {}, {}
            refs["nt_fiction"], meta["nt_fiction"] = build_fiction()
            for c in CORPORA:
                refs[f"nt_web_{c}"], meta[f"nt_web_{c}"] = build_web(c, exclude)
            ref_path.write_text(json.dumps({"meta": meta, "blocks_hex": {k: [x.hex() for x in v] for k, v in refs.items()},
                                            "gzip_len_mean": {k: float(np.mean([pc.gzip_len(x) for x in v])) for k, v in refs.items()}},
                                           indent=1))
        if a.build_refs_only:
            return
        for c in CORPORA:
            for s in SEEDS:
                score_draw(c, s, refs, a.workers)
    df, calls = analyze()
    (RESULTS / "decision.json").write_text(json.dumps(calls, indent=2) + "\n")
    print(json.dumps(calls, indent=2))


if __name__ == "__main__":
    main()
