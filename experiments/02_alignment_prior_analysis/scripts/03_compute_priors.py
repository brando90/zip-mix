#!/usr/bin/env python3
"""Phase 4 prior tables from the Phase 3 score CSVs.

For every corpus, corpus-sample seed, alignment reference, and aggregation,
write the document share, the sum-score alignment prior alpha, the excess
weight alpha minus document share, and the mean similarity in each P7 bucket.

Zip-Mix max and ZIP-FIT mean are separate rows. They are not averaged.

Usage: python 03_compute_priors.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prior_core as pc

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(EXP_DIR, "results")


def score_column(aggregation: str, suite: str, k: int | None = None) -> str:
    prefix = pc.AGG_COLUMN[aggregation]
    if k is None:
        return f"{prefix}_{suite}"
    return f"{prefix}_{suite}_k{k}"


def load_score_frames(results_dir: str = RESULTS) -> list[pd.DataFrame]:
    paths = sorted(glob.glob(os.path.join(results_dir, "ncd_pilot_*_seed*.csv")))
    frames = []
    for path in paths:
        if path.endswith("_meta.json"):
            continue
        frame = pd.read_csv(path)
        frame["source_csv"] = os.path.basename(path)
        frames.append(frame)
    return frames


def bucket_rows(frame: pd.DataFrame, k: int | None = None) -> list[dict]:
    rows = []
    buckets = pc.assign_p7_array(frame["cr_lz4"].to_numpy())
    share = pc.population_share(buckets)
    counts = pc.bucket_counts(buckets)
    for suite in pc.SUITES:
        for aggregation in pc.AGGREGATIONS:
            column = score_column(aggregation, suite, k)
            if column not in frame.columns:
                continue
            scores = frame[column].to_numpy(dtype=float)
            alpha = pc.alignment_prior(scores, buckets)
            excess = pc.excess_weight(alpha, share)
            means, _ = pc.mean_by_bucket(scores, buckets)
            for b in range(pc.N_BUCKETS):
                rows.append({
                    "corpus": frame["corpus"].iloc[0],
                    "seed": int(frame["seed"].iloc[0]),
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


def main():
    frames = load_score_frames()
    if not frames:
        raise SystemExit(f"no ncd_pilot_*_seed*.csv files in {RESULTS}")
    rows = []
    for frame in frames:
        rows.extend(bucket_rows(frame))
        for k in (50, 100):
            rows.extend(bucket_rows(frame, k=k))
    table = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS, "phase3_bucket_table.csv")
    table.to_csv(out_csv, index=False, float_format="%.8f")
    # Machine-readable priors at the primary |V|=200, one object per setting.
    priors = []
    primary = table[table["k"] == 200]
    for keys, part in primary.groupby(["corpus", "seed", "suite", "aggregation"], sort=True):
        part = part.sort_values("bucket_index")
        priors.append({
            "corpus": keys[0],
            "seed": int(keys[1]),
            "suite": keys[2],
            "aggregation": keys[3],
            "definition": (
                "Zip-Mix maximum of (1 - gzip NCD) over the alignment reference"
                if keys[3] == "zipmix_max"
                else "ZIP-FIT mean of (1 - gzip NCD) over the alignment reference"
            ),
            "tau": pc.TAU,
            "buckets": part["bucket"].tolist(),
            "n": part["n"].tolist(),
            "population_share": part["population_share"].tolist(),
            "alpha": part["alpha"].tolist(),
            "excess": part["excess"].tolist(),
            "mean_score": part["mean_score"].tolist(),
            "alpha_sums_to_one": float(np.sum(part["alpha"])),
        })
    payload = {
        "scale": "pilot",
        "note": (
            "Pilot priors. Not the 50,000-document grid in the experiment README. "
            "alpha is the sum-score prior. excess is alpha minus the document share. "
            "A large alpha in B4-B5 is expected when those buckets hold most documents."
        ),
        "priors": priors,
    }
    out_json = os.path.join(RESULTS, "alignment_priors_pilot.json")
    with open(out_json, "w") as handle:
        json.dump(payload, handle)
    print(f"wrote {out_csv} ({len(table)} rows) and {out_json} ({len(priors)} priors)")


if __name__ == "__main__":
    main()
