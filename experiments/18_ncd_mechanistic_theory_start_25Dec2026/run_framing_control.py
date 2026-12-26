#!/usr/bin/env python3
"""Exp 18 CPU control: quantify zlib framing and dynamic Huffman tree-header amortization.

Compares standard zlib (wbits=15) vs raw DEFLATE (wbits=-15) under both Z_DEFAULT_STRATEGY
and Z_HUFFMAN_ONLY on:
  (a) 500 real 128-token (chunk, dev_block) pairs per target (pubmed, legal_patent, code_qa),
  (b) 500 matched byte-shuffled pairs (identical byte histograms & lengths, zero substring/token MI),
  (c) 500 matched i.i.d. uniform-ASCII pairs (identical lengths, zero byte-frequency or substring MI).

Leaves frozen results/mechanistic_analysis.json untouched and writes
results/framing_null_control.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import zlib

import numpy as np
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = Path(__file__).resolve().parent / "results" / "framing_null_control.json"


def comp_len(data: bytes, *, wbits: int, huffman_only: bool) -> int:
    strat = zlib.Z_HUFFMAN_ONLY if huffman_only else zlib.Z_DEFAULT_STRATEGY
    c = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=wbits, strategy=strat)
    return len(c.compress(data) + c.flush())


def ic_bytes(xb: bytes, yb: bytes, *, wbits: int, huffman_only: bool) -> int:
    return (
        comp_len(xb, wbits=wbits, huffman_only=huffman_only)
        + comp_len(yb, wbits=wbits, huffman_only=huffman_only)
        - comp_len(xb + yb, wbits=wbits, huffman_only=huffman_only)
    )


def summarize_pairs(pairs: list[tuple[bytes, bytes]]) -> dict:
    out = {}
    for wname, wbits in [("zlib_wbits15", 15), ("raw_deflate_wbits_neg15", -15)]:
        ic_def = np.array([ic_bytes(x, y, wbits=wbits, huffman_only=False) for x, y in pairs], dtype=np.float64)
        ic_huf = np.array([ic_bytes(x, y, wbits=wbits, huffman_only=True) for x, y in pairs], dtype=np.float64)
        denom = np.where(np.abs(ic_def) > 0, ic_def, np.nan)
        huf_share = ic_huf / denom
        out[wname] = {
            "mean_ic_deflate_bytes": round(float(np.mean(ic_def)), 3),
            "median_ic_deflate_bytes": round(float(np.median(ic_def)), 3),
            "mean_ic_huffman_bytes": round(float(np.mean(ic_huf)), 3),
            "median_ic_huffman_bytes": round(float(np.median(ic_huf)), 3),
            "mean_ic_lz77_delta_bytes": round(float(np.mean(ic_def - ic_huf)), 3),
            "median_ic_lz77_delta_bytes": round(float(np.median(ic_def - ic_huf)), 3),
            "mean_huf_over_def_ratio": round(float(np.nanmean(huf_share)), 4),
            "median_huf_over_def_ratio": round(float(np.nanmedian(huf_share)), 4),
        }
    return out


def main() -> None:
    ddir = REPO / "experiments/04_validation_guided_zipmix/expt_v2/data"
    tok = Tokenizer.from_file(str(ddir / "tokenizer.json"))
    manifest = json.loads((ddir / "manifest.json").read_text())
    dom_map = manifest["domains"] if "domains" in manifest else {}
    with np.load(ddir / "train.npz", allow_pickle=False) as d:
        tokens = d["tokens"]
        domains = d["domain"]
    with np.load(ddir / "dev.npz", allow_pickle=False) as d:
        pubmed_dev_tokens = d["tokens"]

    target_domain_sets = {
        "pubmed": ["PubMed Abstracts", "PubMed Central"],
        "legal_patent": ["FreeLaw", "USPTO Backgrounds"],
        "code_qa": ["Github", "StackExchange"],
    }
    rng = np.random.default_rng(20261226)
    n_pairs = 500
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz0123456789 \n", dtype=np.uint8)

    results = {"n_pairs_per_target": n_pairs, "seed": 20261226, "targets": {}}
    for tname, dom_names in target_domain_sets.items():
        if tname == "pubmed":
            dev_pool = pubmed_dev_tokens
        else:
            t_ids = [dom_map[n] for n in dom_names if n in dom_map]
            mask = np.isin(domains, t_ids)
            dev_pool = tokens[mask]

        c_idx = rng.choice(len(tokens), size=n_pairs, replace=False)
        d_idx = rng.integers(0, len(dev_pool), size=n_pairs)

        real_pairs: list[tuple[bytes, bytes]] = []
        shuf_pairs: list[tuple[bytes, bytes]] = []
        iid_pairs: list[tuple[bytes, bytes]] = []

        for ci, di in zip(c_idx, d_idx):
            xb = tok.decode(tokens[ci].tolist()).encode("utf-8", errors="ignore")
            yb = tok.decode(dev_pool[di].tolist()).encode("utf-8", errors="ignore")
            real_pairs.append((xb, yb))

            # Matched byte-shuffled pair: preserves exact byte histogram & lengths, destroys substrings
            xa = np.frombuffer(xb, dtype=np.uint8).copy()
            ya = np.frombuffer(yb, dtype=np.uint8).copy()
            rng.shuffle(xa)
            rng.shuffle(ya)
            shuf_pairs.append((xa.tobytes(), ya.tobytes()))

            # Matched i.i.d. uniform ASCII pair: zero byte-frequency MI and zero substring MI
            xi = rng.choice(alphabet, size=len(xb)).tobytes()
            yi = rng.choice(alphabet, size=len(yb)).tobytes()
            iid_pairs.append((xi, yi))

        real_s = summarize_pairs(real_pairs)
        shuf_s = summarize_pairs(shuf_pairs)
        iid_s = summarize_pairs(iid_pairs)

        # Excess savings above i.i.d. null (framing + Huffman tree header amortization)
        raw_r = real_s["raw_deflate_wbits_neg15"]
        raw_i = iid_s["raw_deflate_wbits_neg15"]
        raw_sh = shuf_s["raw_deflate_wbits_neg15"]
        excess_def = raw_r["mean_ic_deflate_bytes"] - raw_i["mean_ic_deflate_bytes"]
        excess_huf = raw_r["mean_ic_huffman_bytes"] - raw_i["mean_ic_huffman_bytes"]
        excess_shuf_huf = raw_sh["mean_ic_huffman_bytes"] - raw_i["mean_ic_huffman_bytes"]

        results["targets"][tname] = {
            "mean_chunk_bytes": round(float(np.mean([len(x) for x, _ in real_pairs])), 1),
            "mean_dev_bytes": round(float(np.mean([len(y) for _, y in real_pairs])), 1),
            "real_pairs": real_s,
            "byte_shuffled_pairs": shuf_s,
            "iid_ascii_null_pairs": iid_s,
            "excess_above_iid_raw_deflate": {
                "mean_excess_deflate_bytes": round(float(excess_def), 3),
                "mean_excess_huffman_bytes": round(float(excess_huf), 3),
                "mean_excess_shuffled_huffman_bytes": round(float(excess_shuf_huf), 3),
                "excess_huffman_fraction_of_excess_deflate": round(
                    float(excess_huf / excess_def) if abs(excess_def) > 1e-9 else float("nan"), 4
                ),
            },
        }
        print(
            f"[{tname}] real_w15(def={real_s['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}B, "
            f"huf={real_s['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}B) | "
            f"iid_w15(def={iid_s['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}B, "
            f"huf={iid_s['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}B) | "
            f"raw_excess(def={excess_def:.2f}B, huf={excess_huf:.2f}B, frac={excess_huf/excess_def:.3f})",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
