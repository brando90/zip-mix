#!/usr/bin/env python3
"""Execute Experiment 24 Parts B1, B2, and C1 on the frozen compact 103,123-chunk suite across all 3 targets.

  - H24-B1: Deployed argmax-selector S_max(d) partial Spearman rho(S_max, C(d) | I_C*(d)) and
            rho(S_max, C(d) | I_{C,max}(d)) across 470,208 pairs (2,449 chunks x 64 dev x 3 targets).
  - H24-B2: RFC-1951 DEFLATE strategy comparison (Z_FIXED static Huffman vs Z_HUFFMAN_ONLY
            dynamic Huffman vs Z_DEFAULT_STRATEGY) across 500 real + 500 byte-permuted + 500 i.i.d.
            uniform-ASCII pairs per target (seed=20261229), with joint M=12 Holm-Bonferroni correction
            and Hard Rule 11 JS_pi agreement metrics.
  - H24-C1: Full 2x2 Span x Wrapper factorial ({1,024-B parent-doc prefix, 128-token chunk} x
            {gzip 18-B RFC-1952 wrapper, zlib 6-B RFC-1950 wrapper}) across all 103,123 chunks x 3 targets.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy import stats
from tokenizers import Tokenizer

from exp24_core import (
    agreement_metrics,
    bootstrap_and_perm_partial_spearman,
    byte_js_divergence_bits,
    deflate_len,
    gzip_18b_len,
    holm_bonferroni,
    paired_diff_boot_and_signflip,
    partial_spearman,
    top_decile_jaccard,
)

REPO = Path(__file__).resolve().parents[2]
V1_PREP = REPO / "experiments/04_validation_guided_zipmix/expt_v1/prepare.py"

_W_DEV_BYTES: list[bytes] = []
_W_DEV_ZLIB: list[int] = []
_W_DEV_GZIP: list[int] = []


def _init_2x2_worker(dev_bytes: list[bytes]) -> None:
    global _W_DEV_BYTES, _W_DEV_ZLIB, _W_DEV_GZIP
    _W_DEV_BYTES = dev_bytes
    _W_DEV_ZLIB = [deflate_len(b, wbits=15) for b in dev_bytes]
    _W_DEV_GZIP = [c + 12 for c in _W_DEV_ZLIB]


def _score_both_wrappers_batch(batch_bytes: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact max(1 - NCD) under BOTH zlib (6-B wrapper) and gzip (18-B wrapper = zlib + 12 B) in one pass!"""
    n = len(batch_bytes)
    out_zlib = np.empty(n, dtype=np.float32)
    out_gzip = np.empty(n, dtype=np.float32)
    for i, xb in enumerate(batch_bytes):
        cx_z = deflate_len(xb, wbits=15)
        cx_g = cx_z + 12
        best_z = -1e9
        best_g = -1e9
        for yb, cy_z, cy_g in zip(_W_DEV_BYTES, _W_DEV_ZLIB, _W_DEV_GZIP):
            cxy_z = deflate_len(xb + yb, wbits=15)
            ic_z = cx_z + cy_z - cxy_z
            sz = ic_z / max(cx_z, cy_z)
            # Since C_gzip(u) = C_zlib(u) + 12 identically, I_gzip = (cx_z+12)+(cy_z+12)-(cxy_z+12) = ic_z + 12!
            sg = (ic_z + 12) / max(cx_g, cy_g)
            if sz > best_z:
                best_z = sz
            if sg > best_g:
                best_g = sg
        out_zlib[i] = best_z
        out_gzip[i] = best_g
    return out_zlib, out_gzip


def score_both_wrappers_parallel(items_bytes: list[bytes], dev_bytes: list[bytes], workers: int) -> tuple[np.ndarray, np.ndarray]:
    batches = [items_bytes[i : i + 400] for i in range(0, len(items_bytes), 400)]
    if workers <= 1:
        _init_2x2_worker(dev_bytes)
        res = [_score_both_wrappers_batch(b) for b in batches]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_2x2_worker, initargs=(dev_bytes,)) as ex:
            res = list(ex.map(_score_both_wrappers_batch, batches))
    z = np.concatenate([r[0] for r in res])
    g = np.concatenate([r[1] for r in res])
    return z, g


def within_domain_median_corr(a: np.ndarray, b: np.ndarray, domain: np.ndarray) -> dict:
    sp_list, kt_list, pr_list = [], [], []
    for d_id in np.unique(domain):
        m = domain == d_id
        if m.sum() >= 20:
            sp_list.append(float(stats.spearmanr(a[m], b[m]).statistic))
            kt_list.append(float(stats.kendalltau(a[m], b[m]).statistic))
            pr_list.append(float(stats.pearsonr(a[m], b[m]).statistic))
    return {
        "within_domain_median_spearman": round(float(np.median(sp_list)), 5),
        "within_domain_median_kendall_tau": round(float(np.median(kt_list)), 5),
        "within_domain_median_pearson": round(float(np.median(pr_list)), 5),
        "pooled_spearman": round(float(stats.spearmanr(a, b).statistic), 5),
    }


def adjust_mechanistic_tests(raw: list[tuple[str, float]]) -> tuple[dict, dict]:
    """Preserve the joint 12-test family and also report its two six-test subfamilies."""
    expected = {
        f"{group}:{target}:{test}"
        for group, tests in (("B1", ("ic_star", "ic_max")), ("B2", ("delta_tree", "delta_lz77_fixed")))
        for target in ("pubmed", "legal_patent", "code_qa")
        for test in tests
    }
    if len(raw) != 12 or {k for k, _ in raw} != expected or any(not 0 <= p <= 1 for _, p in raw):
        raise ValueError("Expected one valid p-value per registered test")

    def adjusted(entries):
        ps = holm_bonferroni([p for _, p in entries])
        return {k: round(p, 6) for (k, _), p in zip(entries, ps)}

    by_family = {}
    for prefix in ("B1:", "B2:"):
        by_family.update(adjusted([entry for entry in raw if entry[0].startswith(prefix)]))
    return adjusted(raw), by_family


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubmed-dir", type=Path, required=True)
    ap.add_argument("--legal-dir", type=Path, required=True)
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--source-parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    ap.add_argument("--margin-diagnostic", action="store_true",
                    help="Also test the 18-byte threshold as a separate exploratory sensitivity analysis.")
    args = ap.parse_args()
    if args.out.resolve() == (Path(__file__).parent / "results/part_b_c1_compact.json").resolve():
        ap.error("Use a new output path to preserve the frozen receipt")

    t0 = time.time()
    tok = Tokenizer.from_file(str(args.pubmed_dir / "tokenizer.json"))
    manifest = json.loads((args.pubmed_dir / "manifest.json").read_text())
    domains_map = manifest["domains"]
    id_to_dom = {v: k for k, v in domains_map.items()}

    # Load v1.split_rows for exact 1,024-byte parent-doc prefix reconstruction
    spec = importlib.util.spec_from_file_location("_v1prep_e24", V1_PREP)
    v1 = importlib.util.module_from_spec(spec)
    sys.modules["_v1prep_e24"] = v1
    spec.loader.exec_module(v1)
    frame = pd.read_parquet(args.source_parquet)
    train_rows, dev_rows, test_rows, _ = v1.split_rows(frame)
    by_id = {r["id"]: r["text"] for r in train_rows + dev_rows + test_rows}

    targets_cfg = [
        ("pubmed", args.pubmed_dir, ["PubMed Abstracts", "PubMed Central"], 1801),
        ("legal_patent", args.legal_dir, ["FreeLaw", "USPTO Backgrounds"], 1802),
        ("code_qa", args.code_dir, ["Github", "StackExchange"], 1803),
    ]

    # Verify exact C_gzip(x) == C_zlib(x) + 12 empirical check on 500 real chunks
    with np.load(args.pubmed_dir / "train.npz", allow_pickle=False) as d0:
        tok0 = d0["tokens"]
    emp_diffs = []
    for i in range(500):
        b = tok.decode(tok0[i, :128].tolist()).encode("utf-8", errors="ignore")
        emp_diffs.append(abs(len(gzip.compress(b, compresslevel=6)) - (deflate_len(b, wbits=15) + 12)))
    assert max(emp_diffs) == 0, f"Wrapper identity failed: {max(emp_diffs)}"

    part_b1: dict[str, dict] = {}
    part_b2: dict[str, dict] = {}
    part_c1: dict[str, dict] = {}

    # Track all M=12 confirmatory p-values in fixed order for joint Holm-Bonferroni
    raw_pvals_labels: list[tuple[str, float]] = []

    rng_b2 = np.random.default_rng(20261229)
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz0123456789 \n", dtype=np.uint8)

    for tname, tdir, target_dom_names, seed18 in targets_cfg:
        print(f"[Exp24 B/C1] Processing target={tname}...", flush=True)
        with np.load(tdir / "train.npz", allow_pickle=False) as d:
            tokens_full = d["tokens"]
            tokens_128 = tokens_full[:, :128]  # note: expt_v2 train.npz has shape (103123, 129); verify both 129 and 128!
            domain = d["domain"]
            bucket = d["bucket"]
            frozen_doc_score = d["score"]
            doc_ids = d["doc_id"]
        with np.load(tdir / "dev.npz", allow_pickle=False) as d:
            dev_tokens_full = d["tokens"]

        # Note: Exp 17 & Exp 18 decoded full row (129 tokens = 128 next-token predictions). Match Exp 17/18 exactly!
        dev_bytes_chunk = [tok.decode(row.tolist()).encode("utf-8", errors="ignore") for row in dev_tokens_full]

        # ---------------- H24-B1: Deployed Argmax-Selector Partial Correlation (n=2,449 x 64) ----------------
        rng18 = np.random.default_rng(seed18)
        cells = sorted(set(zip(domain.tolist(), bucket.tolist())))
        per_cell = max(1, 2800 // max(len(cells), 1))
        idx_list = []
        for dom_id, b_id in cells:
            cell_idx = np.where((domain == dom_id) & (bucket == b_id))[0]
            take = min(len(cell_idx), per_cell)
            if take > 0:
                idx_list.append(rng18.choice(cell_idx, size=take, replace=False))
        sample_idx = np.sort(np.concatenate(idx_list))
        sample_bytes = [tok.decode(tokens_full[i].tolist()).encode("utf-8", errors="ignore") for i in sample_idx]

        cy_def = np.array([deflate_len(v, wbits=15) for v in dev_bytes_chunk], dtype=np.float64)
        n_s = len(sample_idx)
        s_max = np.empty(n_s, dtype=np.float64)
        s_mean = np.empty(n_s, dtype=np.float64)
        cx_arr = np.empty(n_s, dtype=np.float64)
        ic_star = np.empty(n_s, dtype=np.float64)
        ic_max = np.empty(n_s, dtype=np.float64)
        ic_mean = np.empty(n_s, dtype=np.float64)
        cy_star = np.empty(n_s, dtype=np.float64)

        for i, xb in enumerate(sample_bytes):
            cx = float(deflate_len(xb, wbits=15))
            cx_arr[i] = cx
            ics = np.array([cx + cy_def[j] - deflate_len(xb + dev_bytes_chunk[j], wbits=15) for j in range(len(dev_bytes_chunk))], dtype=np.float64)
            sims = ics / np.maximum(cx, cy_def)
            j_star = int(np.argmax(sims))
            s_max[i] = float(sims[j_star])
            s_mean[i] = float(sims.mean())
            ic_star[i] = float(ics[j_star])
            ic_max[i] = float(ics.max())
            ic_mean[i] = float(ics.mean())
            cy_star[i] = float(cy_def[j_star])

        res_b1_star = bootstrap_and_perm_partial_spearman(s_max, cx_arr, ic_star, n_draws=10000, rng_seed=20261229 + seed18)
        res_b1_max = bootstrap_and_perm_partial_spearman(s_max, cx_arr, ic_max, n_draws=10000, rng_seed=20261329 + seed18)
        active_mask = cx_arr > cy_star
        res_b1_active_star = bootstrap_and_perm_partial_spearman(
            s_max[active_mask], cx_arr[active_mask], ic_star[active_mask], n_draws=10000, rng_seed=20261729 + seed18
        )
        res_b1_active_max = bootstrap_and_perm_partial_spearman(
            s_max[active_mask], cx_arr[active_mask], ic_max[active_mask], n_draws=10000, rng_seed=20261829 + seed18
        )
        part_b1[tname] = {
            "n_sample_chunks": int(n_s),
            "n_pairs": int(n_s * len(dev_bytes_chunk)),
            "frac_cx_gt_cy_star": round(float(np.mean(active_mask)), 4),
            "mean_selector_partial_rho_reference": round(partial_spearman(s_mean, cx_arr, ic_mean), 5),
            "argmax_selector_given_ic_star": res_b1_star,
            "argmax_selector_given_ic_max": res_b1_max,
            "active_branch_cx_gt_cy_star_partial_rho_given_ic_star": res_b1_active_star["estimate"],
            "active_branch_cx_gt_cy_star_given_ic_star": res_b1_active_star,
            "active_branch_cx_gt_cy_star_given_ic_max": res_b1_active_max,
        }
        raw_pvals_labels.append((f"B1:{tname}:ic_star", res_b1_star["p_perm_twosided"]))
        raw_pvals_labels.append((f"B1:{tname}:ic_max", res_b1_max["p_perm_twosided"]))

        # ---------------- H24-B2: RFC-1951 Z_FIXED vs Z_HUFFMAN_ONLY vs Full DEFLATE (500 pairs/target) ----------------
        n_pairs = 500
        c_idx = rng_b2.choice(len(tokens_full), size=n_pairs, replace=False)
        d_idx = rng_b2.integers(0, len(dev_bytes_chunk), size=n_pairs)

        def ic_raw(x: bytes, y: bytes, strat: int) -> int:
            return (
                deflate_len(x, wbits=-15, strategy=strat)
                + deflate_len(y, wbits=-15, strategy=strat)
                - deflate_len(x + y, wbits=-15, strategy=strat)
            )

        ic_real_fix, ic_real_huf, ic_real_def = [], [], []
        ic_perm_fix, ic_perm_huf, ic_perm_def = [], [], []
        ic_iid_fix, ic_iid_huf, ic_iid_def = [], [], []
        ic_u256_fix, ic_u256_huf = [], []
        js_penalty_bytes = []

        for ci, di in zip(c_idx, d_idx):
            xb = tok.decode(tokens_full[ci].tolist()).encode("utf-8", errors="ignore")
            yb = dev_bytes_chunk[di]

            xa = np.frombuffer(xb, dtype=np.uint8).copy()
            ya = np.frombuffer(yb, dtype=np.uint8).copy()
            rng_b2.shuffle(xa)
            rng_b2.shuffle(ya)
            xp, yp = xa.tobytes(), ya.tobytes()

            xi = rng_b2.choice(alphabet, size=len(xb)).tobytes()
            yi = rng_b2.choice(alphabet, size=len(yb)).tobytes()
            xu = rng_b2.integers(0, 256, size=len(xb), dtype=np.uint8).tobytes()
            yu = rng_b2.integers(0, 256, size=len(yb), dtype=np.uint8).tobytes()

            ic_real_fix.append(ic_raw(xb, yb, zlib.Z_FIXED))
            ic_real_huf.append(ic_raw(xb, yb, zlib.Z_HUFFMAN_ONLY))
            ic_real_def.append(ic_raw(xb, yb, zlib.Z_DEFAULT_STRATEGY))

            ic_perm_fix.append(ic_raw(xp, yp, zlib.Z_FIXED))
            ic_perm_huf.append(ic_raw(xp, yp, zlib.Z_HUFFMAN_ONLY))
            ic_perm_def.append(ic_raw(xp, yp, zlib.Z_DEFAULT_STRATEGY))

            ic_iid_fix.append(ic_raw(xi, yi, zlib.Z_FIXED))
            ic_iid_huf.append(ic_raw(xi, yi, zlib.Z_HUFFMAN_ONLY))
            ic_iid_def.append(ic_raw(xi, yi, zlib.Z_DEFAULT_STRATEGY))

            ic_u256_fix.append(ic_raw(xu, yu, zlib.Z_FIXED))
            ic_u256_huf.append(ic_raw(xu, yu, zlib.Z_HUFFMAN_ONLY))

            js_bits = byte_js_divergence_bits(xb, yb)
            js_penalty_bytes.append(-((len(xb) + len(yb)) / 8.0) * js_bits)

        rf, rh, rd = np.array(ic_real_fix, float), np.array(ic_real_huf, float), np.array(ic_real_def, float)
        pf, ph, pd_arr = np.array(ic_perm_fix, float), np.array(ic_perm_huf, float), np.array(ic_perm_def, float)
        if_arr, ih, id_arr = np.array(ic_iid_fix, float), np.array(ic_iid_huf, float), np.array(ic_iid_def, float)
        uf_arr, uh_arr = np.array(ic_u256_fix, float), np.array(ic_u256_huf, float)
        js_pen = np.array(js_penalty_bytes, float)

        delta_tree = paired_diff_boot_and_signflip(ih - if_arr, n_draws=10000, rng_seed=20261429 + seed18,
                                                  margin=18.0 if args.margin_diagnostic else None)
        delta_lz77_fixed = paired_diff_boot_and_signflip(rf - pf, n_draws=10000, rng_seed=20261529 + seed18)
        delta_lz77_dyn = paired_diff_boot_and_signflip(rd - pd_arr, n_draws=10000, rng_seed=20261629 + seed18)
        real_huf_excess = rh - float(ih.mean())

        part_b2[tname] = {
            "n_pairs": n_pairs,
            "raw_deflate_wbits_neg15_means_bytes": {
                "real_Z_FIXED": round(float(rf.mean()), 3),
                "real_Z_HUFFMAN_ONLY": round(float(rh.mean()), 3),
                "real_Z_DEFAULT_STRATEGY": round(float(rd.mean()), 3),
                "byte_permuted_Z_FIXED": round(float(pf.mean()), 3),
                "byte_permuted_Z_HUFFMAN_ONLY": round(float(ph.mean()), 3),
                "byte_permuted_Z_DEFAULT_STRATEGY": round(float(pd_arr.mean()), 3),
                "iid_ascii_Z_FIXED": round(float(if_arr.mean()), 3),
                "iid_ascii_Z_HUFFMAN_ONLY": round(float(ih.mean()), 3),
                "iid_ascii_Z_DEFAULT_STRATEGY": round(float(id_arr.mean()), 3),
                "iid_bytes256_Z_FIXED_diagnostic": round(float(uf_arr.mean()), 3),
                "iid_bytes256_Z_HUFFMAN_ONLY_diagnostic": round(float(uh_arr.mean()), 3),
            },
            "real_minus_permuted_Z_HUFFMAN_ONLY_max_abs_diff_mean": round(float(np.mean(np.abs(rh - ph))), 4),
            "delta_tree_amortization_iid_HufOnly_minus_Fixed": delta_tree,
            "delta_lz77_static_huffman_Real_minus_Permuted_Fixed": delta_lz77_fixed,
            "delta_lz77_dynamic_huffman_Real_minus_Permuted_Default": delta_lz77_dyn,
            "js_divergence_theory_vs_real_huf_excess_agreement": agreement_metrics(js_pen, real_huf_excess),
        }
        raw_pvals_labels.append((f"B2:{tname}:delta_tree", delta_tree["p_perm_twosided"]))
        raw_pvals_labels.append((f"B2:{tname}:delta_lz77_fixed", delta_lz77_fixed["p_perm_twosided"]))

        # ---------------- H24-C1: 2x2 Span x Wrapper Factorial Across All 103,123 Chunks ----------------
        # 1) Parent-doc 1,024-B prefixes (14,341 unique parent docs -> mapped to 103,123 chunks)
        uniq_doc_ids = list(dict.fromkeys(doc_ids.tolist()))
        doc_prefix_bytes = [by_id[did].encode("utf-8")[:1024] for did in uniq_doc_ids]
        dev_doc_prefixes = [r["text"].encode("utf-8")[:1024] for r in dev_rows if r["domain"] in set(target_dom_names)][:64]
        u_doc_zlib, u_doc_gzip = score_both_wrappers_parallel(doc_prefix_bytes, dev_doc_prefixes, workers=args.workers)
        did_to_pos = {did: k for k, did in enumerate(uniq_doc_ids)}
        map_idx = np.array([did_to_pos[did] for did in doc_ids.tolist()], dtype=np.int32)
        doc1024_zlib = u_doc_zlib[map_idx]
        doc1024_gzip = u_doc_gzip[map_idx]

        max_frozen_err = float(np.max(np.abs(doc1024_gzip - frozen_doc_score)))
        assert max_frozen_err < 1e-6, f"{tname}: doc1024_gzip diverged from frozen train.npz['score']: {max_frozen_err}"

        # 2) Decoded 128-token chunks (all 103,123 chunks) against 64 decoded dev blocks
        all_chunk_bytes = [tok.decode(row.tolist()).encode("utf-8", errors="ignore") for row in tokens_full]
        chunk128_zlib, chunk128_gzip = score_both_wrappers_parallel(all_chunk_bytes, dev_bytes_chunk, workers=args.workers)

        tgt_dom_ids = [domains_map[n] for n in target_dom_names]
        in_tgt = np.isin(domain, tgt_dom_ids)
        d0, d1 = tgt_dom_ids[0], tgt_dom_ids[1]
        base0, base1 = float(np.mean(domain[in_tgt] == d0)), float(np.mean(domain[in_tgt] == d1))

        def subdom_enr(sc: np.ndarray) -> dict:
            st_sub = sc[in_tgt]
            dt_sub = domain[in_tgt]
            top = st_sub >= np.quantile(st_sub, 0.90)
            s0 = float(np.mean(dt_sub[top] == d0))
            s1 = float(np.mean(dt_sub[top] == d1))
            e0, e1 = s0 / max(base0, 1e-12), s1 / max(base1, 1e-12)
            return {
                f"top10_{id_to_dom[d0]}_share": round(s0, 4),
                f"top10_{id_to_dom[d1]}_share": round(s1, 4),
                "enrichment_ratio": round(max(e0, e1) / max(min(e0, e1), 1e-12), 3),
            }

        part_c1[tname] = {
            "n_chunks": int(len(tokens_full)),
            "n_unique_parent_docs": int(len(uniq_doc_ids)),
            "doc1024_gzip_vs_frozen_train_npz_max_abs_diff": max_frozen_err,
            "pure_wrapper_effect_on_chunk128_zlib_vs_gzip": {
                **within_domain_median_corr(chunk128_zlib, chunk128_gzip, domain),
                "within_target_top10_jaccard": round(top_decile_jaccard(chunk128_zlib[in_tgt], chunk128_gzip[in_tgt]), 5),
                "agreement": agreement_metrics(chunk128_zlib, chunk128_gzip),
            },
            "pure_wrapper_effect_on_doc1024_zlib_vs_gzip": {
                **within_domain_median_corr(doc1024_zlib, doc1024_gzip, domain),
                "within_target_top10_jaccard": round(top_decile_jaccard(doc1024_zlib[in_tgt], doc1024_gzip[in_tgt]), 5),
            },
            "pure_span_effect_fixed_zlib_doc1024_vs_chunk128": {
                **within_domain_median_corr(doc1024_zlib, chunk128_zlib, domain),
                "within_target_top10_jaccard": round(top_decile_jaccard(doc1024_zlib[in_tgt], chunk128_zlib[in_tgt]), 5),
            },
            "pure_span_effect_fixed_gzip_doc1024_vs_chunk128": {
                **within_domain_median_corr(doc1024_gzip, chunk128_gzip, domain),
                "within_target_top10_jaccard": round(top_decile_jaccard(doc1024_gzip[in_tgt], chunk128_gzip[in_tgt]), 5),
            },
            "joint_exp17_m3_doc1024_gzip_vs_chunk128_zlib": {
                **within_domain_median_corr(doc1024_gzip, chunk128_zlib, domain),
                "within_target_top10_jaccard": round(top_decile_jaccard(doc1024_gzip[in_tgt], chunk128_zlib[in_tgt]), 5),
            },
            "subdomain_enrichment": {
                "doc1024_gzip": subdom_enr(doc1024_gzip),
                "doc1024_zlib": subdom_enr(doc1024_zlib),
                "chunk128_gzip": subdom_enr(chunk128_gzip),
                "chunk128_zlib": subdom_enr(chunk128_zlib),
            },
        }

    # Replay the historical zero-null tests. The 18-byte bound is a separate
    # interval criterion. An optional centered test never replaces these numbers.
    holm_map, holm_subfamily6_map = adjust_mechanistic_tests(raw_pvals_labels)
    tree_key = "delta_tree_amortization_iid_HufOnly_minus_Fixed"  # historical receipt key
    for tname in part_b1:
        for label, entry in (
            (f"B1:{tname}:ic_star", part_b1[tname]["argmax_selector_given_ic_star"]),
            (f"B1:{tname}:ic_max", part_b1[tname]["argmax_selector_given_ic_max"]),
            (f"B2:{tname}:delta_tree", part_b2[tname][tree_key]),
            (f"B2:{tname}:delta_lz77_fixed", part_b2[tname]["delta_lz77_static_huffman_Real_minus_Permuted_Fixed"]),
        ):
            entry["p_holm_joint12"] = holm_map[label]
            entry["p_holm_subfamily6"] = holm_subfamily6_map[label]

    h24_b1_pass = all(
        part_b1[t]["argmax_selector_given_ic_star"]["estimate"] < -0.40
        and part_b1[t]["argmax_selector_given_ic_max"]["estimate"] < -0.40
        and part_b1[t]["argmax_selector_given_ic_star"]["ci95_boot"][1] < 0
        and part_b1[t]["argmax_selector_given_ic_max"]["ci95_boot"][1] < 0
        and part_b1[t]["argmax_selector_given_ic_star"]["p_holm_joint12"] < 0.01
        and part_b1[t]["argmax_selector_given_ic_max"]["p_holm_joint12"] < 0.01
        for t in part_b1
    )
    h24_b2_pass = all(
        part_b2[t]["delta_tree_amortization_iid_HufOnly_minus_Fixed"]["ci95_boot"][0] > 18.0
        and abs(part_b2[t]["raw_deflate_wbits_neg15_means_bytes"]["iid_ascii_Z_FIXED"]) < 3.0
        and part_b2[t]["delta_tree_amortization_iid_HufOnly_minus_Fixed"]["p_holm_joint12"] < 0.01
        and part_b2[t]["delta_lz77_static_huffman_Real_minus_Permuted_Fixed"]["ci95_boot"][0] > 0.0
        and part_b2[t]["delta_lz77_static_huffman_Real_minus_Permuted_Fixed"]["p_holm_joint12"] < 0.01
        for t in part_b2
    )
    h24_c1_pass = all(
        part_c1[t]["pure_wrapper_effect_on_chunk128_zlib_vs_gzip"]["within_domain_median_spearman"] > 0.98
        and part_c1[t]["pure_wrapper_effect_on_chunk128_zlib_vs_gzip"]["within_domain_median_kendall_tau"] > 0.90
        and part_c1[t]["pure_wrapper_effect_on_chunk128_zlib_vs_gzip"]["within_domain_median_pearson"] > 0.99
        and part_c1[t]["pure_wrapper_effect_on_chunk128_zlib_vs_gzip"]["within_target_top10_jaccard"] > 0.90
        and part_c1[t]["pure_span_effect_fixed_zlib_doc1024_vs_chunk128"]["within_domain_median_spearman"] < 0.35
        for t in part_c1
    )

    out_doc = {
        "experiment": "24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026",
        "part": "B1_B2_C1_compact",
        "prereg_commit": "7d6fe21",
        "verdicts": {
            "H24_B1_argmax_selector_denominator_bias": h24_b1_pass,
            "H24_B2_static_vs_dynamic_huffman_and_lz77": h24_b2_pass,
            "H24_C1_span_dominates_wrapper": h24_c1_pass,
        },
        "joint_holm_m12_null": "Zero for all 12 tests, including the HUFFMAN_ONLY minus FIXED contrast",
        "active_branch_scope": "Descriptive only, outside the 12-test family",
        "joint_holm_m12_adjusted_pvals": holm_map,
        "subfamily_holm_m6_adjusted_pvals": holm_subfamily6_map,
        "H24_B1_argmax_selector": part_b1,
        "H24_B2_rfc1951_static_vs_dynamic_huffman": part_b2,
        "H24_C1_2x2_span_x_wrapper": part_c1,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if args.margin_diagnostic:
        # Replace ONLY the three strategy nulls with 18 bytes, keeping the other
        # nine comparisons in this exploratory two-sided family.
        centered_ps = [
            (k, part_b2[k.split(":")[1]][tree_key]["p_perm_twosided_vs_margin"]
             if k.endswith(":delta_tree") else p)
            for k, p in raw_pvals_labels
        ]
        out_doc["exploratory_two_sided_18B_strategy_null_joint_holm_m12"] = adjust_mechanistic_tests(centered_ps)[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"[Exp24 B/C1] Saved {args.out} in {out_doc['elapsed_sec']}s | verdicts={out_doc['verdicts']}", flush=True)


if __name__ == "__main__":
    main()
