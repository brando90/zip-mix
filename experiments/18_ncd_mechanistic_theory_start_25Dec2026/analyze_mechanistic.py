#!/usr/bin/env python3
"""Experiment 18: Mechanistic & theoretical decomposition of gzip NCD alignment.

Verifies:
1. Theorem 1 (exact algebraic identity): 1 - NCD_C(d, v) == I_C(d; v) / max(C(d), C(v))
   where I_C(d; v) = C(d) + C(v) - C(d || v).
2. DEFLATE Huffman-only (Z_HUFFMAN_ONLY) vs LZ77+Huffman decomposition on B1..B7 CR bins,
   plus denominator-debiased I_C(d; v) / C(v) and bz2/lzma ablations.
3. Within-domain rank correlation & residual compressibility bias across matched 128-token
   chunk scorers: gzip_max, gzip_mean, huffman_only_max, mi_gzip_max, bz2_max, lzma_max,
   char_tfidf_max, bpe_tfidf_centroid, bpe_tfidf_max, dsir_ngram.
4. Sub-domain concentration mechanism (FreeLaw vs USPTO; Github vs StackExchange;
   PubMed Abstracts vs PubMed Central) comparing centroid vs max pooling.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import lzma
from pathlib import Path
import time
import zlib

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer


def compress_deflate(data: bytes, level: int = 6, huffman_only: bool = False) -> int:
    strategy = zlib.Z_HUFFMAN_ONLY if huffman_only else zlib.Z_DEFAULT_STRATEGY
    comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=15, strategy=strategy)
    return len(comp.compress(data) + comp.flush())


def compress_bz2(data: bytes) -> int:
    return len(bz2.compress(data, compresslevel=6))


def compress_lzma(data: bytes) -> int:
    return len(lzma.compress(data, preset=1))


def one_minus_ncd(cx: int, cy: int, cxy: int) -> float:
    return 1.0 - (cxy - min(cx, cy)) / max(cx, cy)


def mutual_info_bytes(cx: int, cy: int, cxy: int) -> float:
    return float(cx + cy - cxy)


def verify_theorem1_pair(cx: int, cy: int, cxy: int) -> tuple[float, float, float]:
    lhs = one_minus_ncd(cx, cy, cxy)
    ic = mutual_info_bytes(cx, cy, cxy)
    rhs = ic / max(cx, cy)
    return lhs, rhs, abs(lhs - rhs)


def bpe_tfidf_scores(train_tokens: np.ndarray, dev_tokens: np.ndarray, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute both centroid-cosine and max-cosine BPE TF-IDF scores on identical 128-token chunks."""
    n = len(train_tokens)
    df = np.zeros(vocab_size, dtype=np.float64)
    for row in train_tokens:
        df[np.unique(row)] += 1.0
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0

    # Build sparse L2-normalized train TF-IDF matrix
    rows, cols, vals = [], [], []
    for i, row in enumerate(train_tokens):
        uniq, cnt = np.unique(row, return_counts=True)
        w = cnt.astype(np.float64) * idf[uniq]
        norm = np.linalg.norm(w)
        if norm > 0:
            w /= norm
        rows.extend([i] * len(uniq))
        cols.extend(uniq.tolist())
        vals.extend(w.tolist())
    X_train = csr_matrix((vals, (rows, cols)), shape=(n, vocab_size), dtype=np.float64)

    # Centroid query (matching Exp 09/11/13/15/16)
    dev_tf = np.bincount(dev_tokens.reshape(-1), minlength=vocab_size).astype(np.float64)
    q_cent = dev_tf * idf
    q_cent /= max(np.linalg.norm(q_cent), 1e-12)
    centroid_scores = np.asarray(X_train @ q_cent).reshape(-1)

    # Per-dev-block matrix for max pooling
    d_rows, d_cols, d_vals = [], [], []
    for j, row in enumerate(dev_tokens):
        uniq, cnt = np.unique(row, return_counts=True)
        w = cnt.astype(np.float64) * idf[uniq]
        norm = np.linalg.norm(w)
        if norm > 0:
            w /= norm
        d_rows.extend([j] * len(uniq))
        d_cols.extend(uniq.tolist())
        d_vals.extend(w.tolist())
    X_dev = csr_matrix((d_vals, (d_rows, d_cols)), shape=(len(dev_tokens), vocab_size), dtype=np.float64)
    sim_mat = (X_train @ X_dev.T).toarray()
    max_scores = sim_mat.max(axis=1)
    return centroid_scores, max_scores


def dsir_ngram_scores(train_tokens: np.ndarray, dev_tokens: np.ndarray, n_buckets: int = 10000) -> np.ndarray:
    """Hashed 1+2-gram log-importance weights (DSIR, Xie et al. 2023) on BPE tokens."""
    def hash_ngrams(row: np.ndarray) -> np.ndarray:
        u = row.astype(np.uint64) % n_buckets
        b = ((row[:-1].astype(np.uint64) * np.uint64(1315423911) + row[1:].astype(np.uint64)) % n_buckets)
        return np.concatenate([u, b])

    pool_counts = np.ones(n_buckets, dtype=np.float64)
    for row in train_tokens:
        np.add.at(pool_counts, hash_ngrams(row), 1.0)
    dev_counts = np.ones(n_buckets, dtype=np.float64)
    for row in dev_tokens:
        np.add.at(dev_counts, hash_ngrams(row), 1.0)

    log_ratio = np.log(dev_counts / dev_counts.sum()) - np.log(pool_counts / pool_counts.sum())
    out = np.empty(len(train_tokens), dtype=np.float64)
    for i, row in enumerate(train_tokens):
        out[i] = float(log_ratio[hash_ngrams(row)].mean())
    return out


def char_ngram_tfidf_scores(train_texts: list[str], dev_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=50000, sublinear_tf=True)
    X_train = vec.fit_transform(train_texts)
    X_dev = vec.transform(dev_texts)
    sim = (X_train @ X_dev.T).toarray()
    max_s = sim.max(axis=1)
    mean_s = sim.mean(axis=1)
    return max_s, mean_s


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman correlation between x and y controlling for z via rank residualization."""
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rz = np.argsort(np.argsort(z)).astype(np.float64)
    rz = rz - rz.mean()
    denom = float(np.dot(rz, rz)) + 1e-12
    rx_res = rx - rx.mean() - (np.dot(rx - rx.mean(), rz) / denom) * rz
    ry_res = ry - ry.mean() - (np.dot(ry - ry.mean(), rz) / denom) * rz
    return float(np.corrcoef(rx_res, ry_res)[0, 1])


def analyze_target(
    name: str,
    data_dir: Path,
    tokenizer_path: Path,
    manifest_path: Path,
    sample_size: int,
    seed: int,
    run_slow_compressors: bool = True,
) -> dict:
    t0 = time.time()
    tok = Tokenizer.from_file(str(tokenizer_path))
    manifest = json.loads(manifest_path.read_text())
    domains_map = manifest["domains"]
    id_to_dom = {v: k for k, v in domains_map.items()}
    target_domains = manifest.get("target_domains", [])

    with np.load(data_dir / "train.npz", allow_pickle=False) as d:
        tokens = d["tokens"]
        domain = d["domain"]
        bucket = d["bucket"]
        doc_score = d["score"]
        doc_cr = d["cr"]
    with np.load(data_dir / "dev.npz", allow_pickle=False) as d:
        dev_tokens = d["tokens"]

    # Infer target domain IDs from dev.npz if available
    with np.load(data_dir / "dev.npz", allow_pickle=False) as d:
        dev_doms = np.unique(d["domain"]).tolist() if "domain" in d else []
    target_dom_ids = dev_doms if dev_doms else [domains_map[t] for t in target_domains if t in domains_map]
    target_dom_names = [id_to_dom[i] for i in target_dom_ids]

    n_total = len(tokens)
    vocab_size = tok.get_vocab_size()

    # Full-pool BPE TF-IDF (exact match to Exp 09/11/13/15/16) and DSIR
    bpe_cent_all, bpe_max_all = bpe_tfidf_scores(tokens, dev_tokens, vocab_size)
    dsir_all = dsir_ngram_scores(tokens, dev_tokens)

    # Deterministic stratified sample across (domain, bucket) for compression decomposition
    rng = np.random.default_rng(seed)
    idx_list = []
    cells = sorted(set(zip(domain.tolist(), bucket.tolist())))
    per_cell = max(1, sample_size // max(len(cells), 1))
    for dom_id, b_id in cells:
        cell_idx = np.where((domain == dom_id) & (bucket == b_id))[0]
        take = min(len(cell_idx), per_cell)
        if take > 0:
            idx_list.append(rng.choice(cell_idx, size=take, replace=False))
    sample_idx = np.sort(np.concatenate(idx_list))

    # Decode chunks & dev blocks to exact UTF-8 bytes
    dev_texts = [tok.decode(row.tolist()) for row in dev_tokens]
    dev_bytes = [t.encode("utf-8", errors="ignore") for t in dev_texts]
    sample_texts = [tok.decode(tokens[i].tolist()) for i in sample_idx]
    sample_bytes = [t.encode("utf-8", errors="ignore") for t in sample_texts]

    # Char n-gram TF-IDF on sample
    char_max, char_mean = char_ngram_tfidf_scores(sample_texts, dev_texts)

    # Precompute dev compressed sizes
    cy_def = [compress_deflate(v, huffman_only=False) for v in dev_bytes]
    cy_huf = [compress_deflate(v, huffman_only=True) for v in dev_bytes]

    n_s = len(sample_idx)
    gzip_max = np.empty(n_s, dtype=np.float64)
    gzip_mean = np.empty(n_s, dtype=np.float64)
    huf_max = np.empty(n_s, dtype=np.float64)
    huf_mean = np.empty(n_s, dtype=np.float64)
    mi_max = np.empty(n_s, dtype=np.float64)
    mi_mean = np.empty(n_s, dtype=np.float64)
    debiased_max = np.empty(n_s, dtype=np.float64)
    debiased_mean = np.empty(n_s, dtype=np.float64)
    cx_def_arr = np.empty(n_s, dtype=np.float64)
    cx_huf_arr = np.empty(n_s, dtype=np.float64)
    raw_len_arr = np.empty(n_s, dtype=np.float64)
    lz77_frac_arr = np.empty(n_s, dtype=np.float64)

    max_thm1_err = 0.0
    for i, xb in enumerate(sample_bytes):
        cx_d = compress_deflate(xb, huffman_only=False)
        cx_h = compress_deflate(xb, huffman_only=True)
        cx_def_arr[i] = cx_d
        cx_huf_arr[i] = cx_h
        raw_len_arr[i] = len(xb)

        s_def = np.empty(len(dev_bytes), dtype=np.float64)
        s_huf = np.empty(len(dev_bytes), dtype=np.float64)
        s_mi = np.empty(len(dev_bytes), dtype=np.float64)
        s_deb = np.empty(len(dev_bytes), dtype=np.float64)
        s_mi_huf = np.empty(len(dev_bytes), dtype=np.float64)

        for j, yb in enumerate(dev_bytes):
            cxy_d = compress_deflate(xb + yb, huffman_only=False)
            cxy_h = compress_deflate(xb + yb, huffman_only=True)
            lhs, rhs, err = verify_theorem1_pair(cx_d, cy_def[j], cxy_d)
            if err > max_thm1_err:
                max_thm1_err = err
            s_def[j] = lhs
            ic_d = mutual_info_bytes(cx_d, cy_def[j], cxy_d)
            ic_h = mutual_info_bytes(cx_h, cy_huf[j], cxy_h)
            s_mi[j] = ic_d
            s_deb[j] = ic_d / max(cy_def[j], 1)
            s_huf[j] = one_minus_ncd(cx_h, cy_huf[j], cxy_h)
            s_mi_huf[j] = ic_h

        gzip_max[i] = float(s_def.max())
        gzip_mean[i] = float(s_def.mean())
        huf_max[i] = float(s_huf.max())
        huf_mean[i] = float(s_huf.mean())
        mi_max[i] = float(s_mi.max())
        mi_mean[i] = float(s_mi.mean())
        debiased_max[i] = float(s_deb.max())
        debiased_mean[i] = float(s_deb.mean())
        mean_ic_d = float(s_mi.mean())
        mean_ic_h = float(s_mi_huf.mean())
        lz77_frac_arr[i] = (mean_ic_d - mean_ic_h) / max(abs(mean_ic_d), 1e-9)

    # Optional bz2 / lzma check on a 600-chunk sub-sample for multi-compressor generality
    bz2_gap = None
    lzma_gap = None
    bz2_rho = None
    lzma_rho = None
    if run_slow_compressors:
        sub_n = min(600, n_s)
        sub_idx = np.linspace(0, n_s - 1, sub_n, dtype=int)
        cy_bz2 = [compress_bz2(v) for v in dev_bytes]
        cy_lz = [compress_lzma(v) for v in dev_bytes]
        bz2_mean_s = np.empty(sub_n, dtype=np.float64)
        lz_mean_s = np.empty(sub_n, dtype=np.float64)
        for k, si in enumerate(sub_idx):
            xb = sample_bytes[si]
            cxb = compress_bz2(xb)
            cxl = compress_lzma(xb)
            bz2_mean_s[k] = float(np.mean([one_minus_ncd(cxb, cy_bz2[j], compress_bz2(xb + dev_bytes[j])) for j in range(len(dev_bytes))]))
            lz_mean_s[k] = float(np.mean([one_minus_ncd(cxl, cy_lz[j], compress_lzma(xb + dev_bytes[j])) for j in range(len(dev_bytes))]))
        sub_b = bucket[sample_idx[sub_idx]]
        m45 = np.isin(sub_b, [3, 4])  # B4-B5 (0-indexed: B1=0..B7=6)
        m67 = np.isin(sub_b, [5, 6])  # B6-B7
        if m45.any() and m67.any():
            bz2_gap = float(bz2_mean_s[m45].mean() - bz2_mean_s[m67].mean())
            lzma_gap = float(lz_mean_s[m45].mean() - lz_mean_s[m67].mean())
        bz2_rho = float(spearmanr(bz2_mean_s, gzip_mean[sub_idx]).statistic)
        lzma_rho = float(spearmanr(lz_mean_s, gzip_mean[sub_idx]).statistic)

    # CR-bin profile (B1=0 .. B7=6)
    s_bucket = bucket[sample_idx]
    s_domain = domain[sample_idx]
    bin_profile = {}
    for b in range(7):
        m = s_bucket == b
        if m.sum() == 0:
            continue
        bin_profile[f"B{b+1}"] = {
            "n": int(m.sum()),
            "mean_cx_deflate": float(cx_def_arr[m].mean()),
            "mean_raw_bytes": float(raw_len_arr[m].mean()),
            "gzip_mean": float(gzip_mean[m].mean()),
            "gzip_max": float(gzip_max[m].mean()),
            "huf_mean": float(huf_mean[m].mean()),
            "huf_max": float(huf_max[m].mean()),
            "debiased_ic_over_cv_mean": float(debiased_mean[m].mean()),
            "debiased_ic_over_cv_max": float(debiased_max[m].mean()),
            "bpe_tfidf_centroid": float(bpe_cent_all[sample_idx[m]].mean()),
            "bpe_tfidf_max": float(bpe_max_all[sample_idx[m]].mean()),
        }

    # Goldilocks B4-B5 (indices 3,4) vs B6-B7 (indices 5,6) gaps
    m45 = np.isin(s_bucket, [3, 4])
    m67 = np.isin(s_bucket, [5, 6])
    def gap_45_67(arr: np.ndarray) -> float:
        return float(arr[m45].mean() - arr[m67].mean()) if (m45.any() and m67.any()) else float("nan")

    gaps = {
        "gzip_mean": gap_45_67(gzip_mean),
        "gzip_max": gap_45_67(gzip_max),
        "huf_mean": gap_45_67(huf_mean),
        "huf_max": gap_45_67(huf_max),
        "debiased_mean": gap_45_67(debiased_mean),
        "debiased_max": gap_45_67(debiased_max),
        "bpe_tfidf_centroid": gap_45_67(bpe_cent_all[sample_idx]),
        "bpe_tfidf_max": gap_45_67(bpe_max_all[sample_idx]),
        "bz2_mean": bz2_gap,
        "lzma_mean": lzma_gap,
        "huf_over_gzip_mean_ratio": float(gap_45_67(huf_mean) / gap_45_67(gzip_mean)) if abs(gap_45_67(gzip_mean)) > 1e-12 else float("nan"),
        "debiased_over_gzip_mean_ratio": float(gap_45_67(debiased_mean) / gap_45_67(gzip_mean)) if abs(gap_45_67(gzip_mean)) > 1e-12 else float("nan"),
    }

    # Scorer correlation matrix (pooled + within-domain median)
    scorers = {
        "doc_gzip_max": doc_score[sample_idx],
        "chunk_gzip_max": gzip_max,
        "chunk_gzip_mean": gzip_mean,
        "huf_only_max": huf_max,
        "mi_gzip_max": mi_max,
        "debiased_max": debiased_max,
        "char_tfidf_max": char_max,
        "bpe_tfidf_centroid": bpe_cent_all[sample_idx],
        "bpe_tfidf_max": bpe_max_all[sample_idx],
        "dsir_ngram": dsir_all[sample_idx],
        "cx_deflate": cx_def_arr,
    }
    keys = list(scorers.keys())
    pooled_corr = {}
    within_dom_corr = {}
    for k1 in keys:
        pooled_corr[k1] = {}
        within_dom_corr[k1] = {}
        for k2 in keys:
            pooled_corr[k1][k2] = float(spearmanr(scorers[k1], scorers[k2]).statistic)
            dom_rhos = []
            for d_id in np.unique(s_domain):
                dm = s_domain == d_id
                if dm.sum() >= 20:
                    r = spearmanr(scorers[k1][dm], scorers[k2][dm]).statistic
                    if np.isfinite(r):
                        dom_rhos.append(float(r))
            within_dom_corr[k1][k2] = float(np.median(dom_rhos)) if dom_rhos else float("nan")

    # Partial Spearman of 1-NCD with C(d) controlling for I_C(d; v) (Theorem 1 direct signature)
    partial_ncd_cx_given_mi = partial_spearman(gzip_mean, cx_def_arr, mi_mean)
    partial_ncd_cx_given_bpe = partial_spearman(gzip_max, cx_def_arr, bpe_max_all[sample_idx])
    mean_cy_def = float(np.mean(cy_def))
    frac_cx_gt_cy = float(np.mean(cx_def_arr > mean_cy_def))

    # Sub-domain concentration analysis on full pool (for target domains)
    subdomain_analysis = {}
    if len(target_dom_ids) == 2:
        d0, d1 = target_dom_ids[0], target_dom_ids[1]
        n0, n1 = id_to_dom[d0], id_to_dom[d1]
        in_tgt = np.isin(domain, [d0, d1])
        dom_t = domain[in_tgt]
        base_share_0 = float(np.mean(dom_t == d0))
        base_share_1 = float(np.mean(dom_t == d1))

        def top_decile_shares(scores_arr: np.ndarray, mask: np.ndarray, dom_arr: np.ndarray) -> dict:
            st = scores_arr[mask]
            dt = dom_arr[mask]
            thresh = np.quantile(st, 0.90)
            top = st >= thresh
            s0 = float(np.mean(dt[top] == d0))
            s1 = float(np.mean(dt[top] == d1))
            enr0 = s0 / max(base_share_0, 1e-12)
            enr1 = s1 / max(base_share_1, 1e-12)
            imbalance = max(enr0, enr1) / max(min(enr0, enr1), 1e-12)
            return {
                f"top10_{n0}_share": s0,
                f"top10_{n1}_share": s1,
                f"enrichment_{n0}": enr0,
                f"enrichment_{n1}": enr1,
                "enrichment_ratio": imbalance,
                f"mean_score_{n0}": float(st[dt == d0].mean()),
                f"mean_score_{n1}": float(st[dt == d1].mean()),
            }

        subdomain_analysis = {
            "subdomains": [n0, n1],
            "base_shares": {n0: base_share_0, n1: base_share_1},
            "full_pool_bpe_tfidf_centroid": top_decile_shares(bpe_cent_all, in_tgt, domain),
            "full_pool_bpe_tfidf_max": top_decile_shares(bpe_max_all, in_tgt, domain),
            "full_pool_doc_gzip_max": top_decile_shares(doc_score, in_tgt, domain),
            "full_pool_dsir_ngram": top_decile_shares(dsir_all, in_tgt, domain),
            "sample_chunk_gzip_max": top_decile_shares(gzip_max, np.isin(s_domain, [d0, d1]), s_domain),
        }

    return {
        "target": name,
        "target_domains": target_dom_names,
        "n_total_chunks": int(n_total),
        "n_sample_chunks": int(n_s),
        "n_dev_blocks": int(len(dev_tokens)),
        "mean_cy_deflate_bytes": mean_cy_def,
        "frac_sample_cx_gt_mean_cy": frac_cx_gt_cy,
        "theorem1_max_abs_error": float(max_thm1_err),
        "partial_spearman_ncd_vs_cx_given_mi": partial_ncd_cx_given_mi,
        "partial_spearman_ncd_vs_cx_given_bpe_max": partial_ncd_cx_given_bpe,
        "median_lz77_fraction_of_ic": float(np.median(lz77_frac_arr)),
        "mean_huffman_fraction_of_ic": float(1.0 - np.mean(lz77_frac_arr)),
        "bz2_vs_gzip_spearman": bz2_rho,
        "lzma_vs_gzip_spearman": lzma_rho,
        "goldilocks_b45_minus_b67_gaps": gaps,
        "bin_profile": bin_profile,
        "pooled_spearman": pooled_corr,
        "within_domain_median_spearman": within_dom_corr,
        "subdomain_concentration": subdomain_analysis,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubmed-dir", type=Path, required=True)
    ap.add_argument("--legal-dir", type=Path, required=True)
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample-size", type=int, default=2800)
    ap.add_argument("--seed", type=int, default=1801)
    ap.add_argument("--skip-slow", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tok_path = args.pubmed_dir / "tokenizer.json"
    manifest_path = args.pubmed_dir / "manifest.json"

    targets = [
        ("pubmed", args.pubmed_dir),
        ("legal_patent", args.legal_dir),
        ("code_qa", args.code_dir),
    ]
    all_res = {}
    for idx, (tname, tdir) in enumerate(targets):
        print(f"[Exp18] Analyzing {tname} from {tdir} (sample_size={args.sample_size})...", flush=True)
        res = analyze_target(
            name=tname,
            data_dir=tdir,
            tokenizer_path=tok_path,
            manifest_path=manifest_path,
            sample_size=args.sample_size,
            seed=args.seed + idx,
            run_slow_compressors=not args.skip_slow,
        )
        all_res[tname] = res
        print(
            f"  done in {res['elapsed_sec']}s | thm1_err={res['theorem1_max_abs_error']:.2e} "
            f"| partial(ncd,cx|mi)={res['partial_spearman_ncd_vs_cx_given_mi']:.4f} "
            f"| gap_gzip={res['goldilocks_b45_minus_b67_gaps']['gzip_mean']:+.5f} "
            f"| gap_huf={res['goldilocks_b45_minus_b67_gaps']['huf_mean']:+.5f} "
            f"| gap_debiased={res['goldilocks_b45_minus_b67_gaps']['debiased_mean']:+.5f}",
            flush=True,
        )

    # Evaluate pre-registered decision rules
    t1_ok = all(
        r["theorem1_max_abs_error"] < 1e-12 and r["partial_spearman_ncd_vs_cx_given_mi"] < -0.50
        for r in all_res.values()
    )
    huf_pos = sum(1 for r in all_res.values() if r["goldilocks_b45_minus_b67_gaps"]["huf_mean"] > 0)
    deb_red = sum(
        1 for r in all_res.values()
        if (
            r["goldilocks_b45_minus_b67_gaps"]["debiased_mean"] <= 0.5 * r["goldilocks_b45_minus_b67_gaps"]["gzip_mean"]
            if r["goldilocks_b45_minus_b67_gaps"]["gzip_mean"] > 0 else True
        )
    )
    t2_ok = (huf_pos >= 2) and (deb_red >= 2)

    leg_sub = all_res["legal_patent"]["subdomain_concentration"]
    p4_ok = (
        leg_sub["full_pool_bpe_tfidf_centroid"]["enrichment_ratio"]
        > leg_sub["full_pool_bpe_tfidf_max"]["enrichment_ratio"]
        and leg_sub["full_pool_bpe_tfidf_centroid"]["enrichment_ratio"]
        > leg_sub["sample_chunk_gzip_max"]["enrichment_ratio"]
    )

    summary = {
        "experiment": "18_ncd_mechanistic_theory_start_25Dec2026",
        "sample_size_target": args.sample_size,
        "seed": args.seed,
        "verdicts": {
            "T1_denominator_bias_verified": bool(t1_ok),
            "T2_huffman_and_debiased_verified": bool(t2_ok),
            "T2_huf_positive_targets": int(huf_pos),
            "T2_debiased_reduced_targets": int(deb_red),
            "P4_centroid_concentration_verified": bool(p4_ok),
        },
        "targets": all_res,
    }
    out_json = args.out / "mechanistic_analysis.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[Exp18] Saved {out_json}", flush=True)
    print(f"[Exp18] Verdicts: {json.dumps(summary['verdicts'])}", flush=True)


if __name__ == "__main__":
    main()
