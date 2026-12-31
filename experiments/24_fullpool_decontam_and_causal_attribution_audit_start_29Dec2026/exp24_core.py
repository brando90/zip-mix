#!/usr/bin/env python3
"""Core unit-tested statistical, decontamination, mechanistic, and DSIR functions for Experiment 24."""
from __future__ import annotations

import gzip
import hashlib
import re
import zlib

import numpy as np
from scipy import stats

WORD_RE = re.compile(r"\w+")


def norm_words(text: str) -> list[str]:
    return WORD_RE.findall(text.casefold())


def extract_word_ngrams_bytes(words: list[str], n: int) -> set[bytes]:
    if len(words) < n:
        return set()
    h = hashlib.blake2b
    return {
        h(" ".join(words[i : i + n]).encode("utf-8"), digest_size=8).digest()
        for i in range(len(words) - n + 1)
    }


def extract_13grams(text: str) -> set[bytes]:
    return extract_word_ngrams_bytes(norm_words(text), 13)


def build_strict_mcq_item_index(benches: dict[str, list[dict]]) -> dict:
    """Build per-item reverse index mapping 13-grams, 8-grams, and short (<8-word, >=3-char) question tuples to (bench, item_idx)."""
    gram13_to_items: dict[bytes, set[tuple[str, int]]] = {}
    gram8_to_items: dict[bytes, set[tuple[str, int]]] = {}
    short_q_to_items: dict[tuple[str, ...], set[tuple[str, int]]] = {}
    short_q_lengths: set[int] = set()

    for bname, items in benches.items():
        for idx, it in enumerate(items):
            key = (bname, idx)
            prompt = it["prompt"]
            choices_txt = " ".join(it["choices"])
            p_words = norm_words(prompt)
            pc_words = norm_words(prompt + " " + choices_txt)
            for g in extract_word_ngrams_bytes(p_words, 13) | extract_word_ngrams_bytes(pc_words, 13):
                gram13_to_items.setdefault(g, set()).add(key)

            qpart = prompt
            if "Question:" in prompt:
                qpart = prompt.split("Question:", 1)[1].split("\nAnswer:", 1)[0]
                if "Abstract:" in prompt:
                    ctx_part = prompt.split("Abstract:", 1)[1].split("\nQuestion:", 1)[0]
                    for g in extract_word_ngrams_bytes(norm_words(ctx_part), 13):
                        gram13_to_items.setdefault(g, set()).add(key)

            q_words = norm_words(qpart)
            qc_words = norm_words(qpart + " " + choices_txt)
            for g in extract_word_ngrams_bytes(q_words, 13) | extract_word_ngrams_bytes(qc_words, 13):
                gram13_to_items.setdefault(g, set()).add(key)
            for g in extract_word_ngrams_bytes(q_words, 8) | extract_word_ngrams_bytes(qc_words, 8):
                gram8_to_items.setdefault(g, set()).add(key)

            if 1 <= len(q_words) < 8 and len(" ".join(q_words)) >= 3:
                qt = tuple(q_words)
                short_q_to_items.setdefault(qt, set()).add(key)
                short_q_lengths.add(len(qt))

    return {
        "gram13_to_items": {k: tuple(sorted(v)) for k, v in gram13_to_items.items()},
        "gram8_to_items": {k: tuple(sorted(v)) for k, v in gram8_to_items.items()},
        "short_q_to_items": {k: tuple(sorted(v)) for k, v in short_q_to_items.items()},
        "short_q_lengths": sorted(short_q_lengths),
    }


def scan_text_against_mcq_index(text: str, mcq_index: dict) -> set[tuple[str, int]]:
    """Return set of (bench_name, item_idx) overlapped by text under the union 13-gram / 8-gram / short-question predicate."""
    hits: set[tuple[str, int]] = set()
    words = norm_words(text)
    if not words:
        return hits
    g13_map = mcq_index["gram13_to_items"]
    g8_map = mcq_index["gram8_to_items"]
    sq_map = mcq_index["short_q_to_items"]

    if len(words) >= 13 and g13_map:
        for g in extract_word_ngrams_bytes(words, 13):
            if g in g13_map:
                hits.update(g13_map[g])
    if len(words) >= 8 and g8_map:
        for g in extract_word_ngrams_bytes(words, 8):
            if g in g8_map:
                hits.update(g8_map[g])
    if sq_map:
        for klen in mcq_index["short_q_lengths"]:
            if len(words) >= klen:
                for i in range(len(words) - klen + 1):
                    tup = tuple(words[i : i + klen])
                    if tup in sq_map:
                        hits.update(sq_map[tup])
    return hits


def deflate_len(data: bytes, *, wbits: int = 15, strategy: int = zlib.Z_DEFAULT_STRATEGY, level: int = 6) -> int:
    comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=wbits, strategy=strategy)
    return len(comp.compress(data) + comp.flush())


def gzip_18b_len(data: bytes, *, level: int = 6) -> int:
    return deflate_len(data, wbits=31, strategy=zlib.Z_DEFAULT_STRATEGY, level=level)


def byte_js_divergence_bits(xb: bytes, yb: bytes) -> float:
    """Length-weighted Jensen-Shannon divergence JS_pi(P_x || P_y) in bits per byte."""
    nx, ny = len(xb), len(yb)
    if nx == 0 or ny == 0:
        return 0.0
    cx = np.bincount(np.frombuffer(xb, dtype=np.uint8), minlength=256).astype(np.float64)
    cy = np.bincount(np.frombuffer(yb, dtype=np.uint8), minlength=256).astype(np.float64)
    px = cx / nx
    py = cy / ny
    pi_x = nx / (nx + ny)
    pi_y = ny / (nx + ny)
    m = pi_x * px + pi_y * py

    def h_bits(p: np.ndarray) -> float:
        nz = p > 0
        return float(-np.sum(p[nz] * np.log2(p[nz])))

    return max(0.0, h_bits(m) - (pi_x * h_bits(px) + pi_y * h_bits(py)))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman rank correlation rho(x, y | z) via residualized rank correlation."""
    rx = stats.rankdata(x).astype(np.float64)
    ry = stats.rankdata(y).astype(np.float64)
    rz = stats.rankdata(z).astype(np.float64)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    rz_c = rz - rz.mean()
    zz = float(np.dot(rz_c, rz_c))
    if zz <= 1e-12:
        return float("nan")
    res_x = rx_c - (np.dot(rx_c, rz_c) / zz) * rz_c
    res_y = ry_c - (np.dot(ry_c, rz_c) / zz) * rz_c
    denom = float(np.linalg.norm(res_x) * np.linalg.norm(res_y))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(res_x, res_y) / denom)


def bootstrap_and_perm_partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    n_draws: int = 10000,
    rng_seed: int = 20261229,
) -> dict:
    """Return estimate, 10,000-draw chunk-bootstrap 95% CI, and two-sided 10,000-draw residual-permutation p-value."""
    est = partial_spearman(x, y, z)
    rng = np.random.default_rng(rng_seed)
    n = len(x)

    # Bootstrap CI over independent chunks
    boot = np.empty(n_draws, dtype=np.float64)
    for b in range(n_draws):
        idx = rng.integers(0, n, size=n)
        boot[b] = partial_spearman(x[idx], y[idx], z[idx])
    lo, hi = np.quantile(boot, [0.025, 0.975])

    # Freedman-Lane / rank-residual permutation test of H0: rho(x, y | z) = 0
    rx = stats.rankdata(x).astype(np.float64)
    ry = stats.rankdata(y).astype(np.float64)
    rz = stats.rankdata(z).astype(np.float64)
    rx_c, ry_c, rz_c = rx - rx.mean(), ry - ry.mean(), rz - rz.mean()
    zz = float(np.dot(rz_c, rz_c))
    res_x = rx_c - (np.dot(rx_c, rz_c) / zz) * rz_c
    res_y = ry_c - (np.dot(ry_c, rz_c) / zz) * rz_c
    res_x_u = res_x / max(np.linalg.norm(res_x), 1e-12)
    res_y_u = res_y / max(np.linalg.norm(res_y), 1e-12)
    obs_abs = abs(float(np.dot(res_x_u, res_y_u)))
    exceed = 0
    for _ in range(n_draws):
        perm_y = rng.permutation(res_y_u)
        if abs(float(np.dot(res_x_u, perm_y))) >= obs_abs - 1e-15:
            exceed += 1
    pval = float((exceed + 1) / (n_draws + 1))
    return {
        "estimate": round(est, 5),
        "ci95_boot": [round(float(lo), 5), round(float(hi), 5)],
        "p_perm_twosided": round(pval, 6),
        "n_obs": int(n),
    }


def paired_diff_boot_and_signflip(
    diff: np.ndarray,
    n_draws: int = 10000,
    rng_seed: int = 20261229,
    margin: float | None = None,
) -> dict:
    """Paired mean difference, 10,000-draw pair-bootstrap 95% CI, and two-sided sign-flip permutation p-value against H0: mu = 0 (plus optional threshold test H0: mu <= margin)."""
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    est = float(diff.mean())
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])

    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_draws, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    exceed = int(np.sum(np.abs(perm_means) >= abs(est) - 1e-15))
    pval = float((exceed + 1) / (n_draws + 1))
    res = {
        "mean": round(est, 4),
        "median": round(float(np.median(diff)), 4),
        "sd": round(float(np.std(diff, ddof=1)), 4) if n > 1 else 0.0,
        "ci95_boot": [round(float(lo), 4), round(float(hi), 4)],
        "p_perm_twosided": round(pval, 6),
        "n_pairs": int(n),
    }
    if margin is not None:
        centered = diff - float(margin)
        est_m = float(centered.mean())
        perm_m = (signs * centered[None, :]).mean(axis=1)
        exc_two = int(np.sum(np.abs(perm_m) >= abs(est_m) - 1e-15))
        exc_one = int(np.sum(perm_m >= est_m - 1e-15))
        res["margin_tested"] = float(margin)
        res["p_perm_twosided_vs_margin"] = round(float((exc_two + 1) / (n_draws + 1)), 6)
        res["p_perm_onesided_gt_margin"] = round(float((exc_one + 1) / (n_draws + 1)), 6)
    return res


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def agreement_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Hard Rule 11 full agreement suite: Pearson r, Spearman rho, Kendall tau-b, MAE, and mean bias (pred - ref)."""
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return {
        "pearson_r": round(float(stats.pearsonr(pred, ref).statistic), 4),
        "spearman_rho": round(float(stats.spearmanr(pred, ref).statistic), 4),
        "kendall_tau_b": round(float(stats.kendalltau(pred, ref).statistic), 4),
        "mae": round(float(np.mean(np.abs(pred - ref))), 4),
        "mean_bias_pred_minus_ref": round(float(np.mean(pred - ref)), 4),
        "mean_pred": round(float(np.mean(pred)), 4),
        "mean_ref": round(float(np.mean(ref)), 4),
    }


def top_decile_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    ta = a >= np.quantile(a, 0.90)
    tb = b >= np.quantile(b, 0.90)
    union = int(np.sum(ta | tb))
    return float(np.sum(ta & tb) / max(union, 1))


def compute_dsir_shared_10k(
    train_tokens: np.ndarray,
    dev_tokens: np.ndarray,
    n_buckets: int = 10000,
    alpha: float = 1.0,
    batch_size: int = 50000,
) -> np.ndarray:
    """Exp 19 shared-bucket DSIR: unigrams and bigrams hashed into one shared n_buckets table."""
    n = len(train_tokens)
    nb = np.uint64(n_buckets)
    pool_c = np.full(n_buckets, alpha, dtype=np.float64)
    for start in range(0, n, batch_size):
        blk = np.asarray(train_tokens[start : min(n, start + batch_size)], dtype=np.uint64)
        u = (blk % nb).reshape(-1)
        bi = ((blk[:, :-1] * np.uint64(1315423911) + blk[:, 1:]) % nb).reshape(-1)
        pool_c += np.bincount(u, minlength=n_buckets)
        pool_c += np.bincount(bi, minlength=n_buckets)

    dev_u = np.asarray(dev_tokens, dtype=np.uint64)
    du = (dev_u % nb).reshape(-1)
    dbi = ((dev_u[:, :-1] * np.uint64(1315423911) + dev_u[:, 1:]) % nb).reshape(-1)
    dev_c = (
        np.full(n_buckets, alpha, dtype=np.float64)
        + np.bincount(du, minlength=n_buckets)
        + np.bincount(dbi, minlength=n_buckets)
    )
    lr = np.log(dev_c / dev_c.sum()) - np.log(pool_c / pool_c.sum())

    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        blk = np.asarray(train_tokens[start:end], dtype=np.uint64)
        u = blk % nb
        bi = (blk[:, :-1] * np.uint64(1315423911) + blk[:, 1:]) % nb
        out[start:end] = ((lr[u].sum(axis=1) + lr[bi].sum(axis=1)) / (blk.shape[1] + bi.shape[1])).astype(np.float32)
    return out


def compute_dsir_50k_131k(
    train_tokens: np.ndarray,
    dev_tokens: np.ndarray,
    vocab_size: int = 50257,
    bigram_buckets: int = 131072,
    alpha: float = 0.01,
    batch_size: int = 50000,
) -> np.ndarray:
    """Exp 21 DSIR: exact vocab_size unigrams + power-of-2 bigram_buckets hashed bigrams."""
    n = len(train_tokens)
    mask = np.uint64(bigram_buckets - 1)
    pool_uni = np.full(vocab_size, alpha, dtype=np.float64)
    pool_bi = np.full(bigram_buckets, alpha, dtype=np.float64)
    for start in range(0, n, batch_size):
        blk = np.asarray(train_tokens[start : min(n, start + batch_size)], dtype=np.uint64)
        pool_uni += np.bincount(blk.reshape(-1), minlength=vocab_size)
        bi = ((blk[:, :-1] * np.uint64(1315423911) + blk[:, 1:]) & mask).reshape(-1)
        pool_bi += np.bincount(bi, minlength=bigram_buckets)

    dev_u = np.asarray(dev_tokens, dtype=np.uint64)
    dev_uni = np.full(vocab_size, alpha, dtype=np.float64) + np.bincount(dev_u.reshape(-1), minlength=vocab_size)
    dev_bi_idx = ((dev_u[:, :-1] * np.uint64(1315423911) + dev_u[:, 1:]) & mask).reshape(-1)
    dev_bi = np.full(bigram_buckets, alpha, dtype=np.float64) + np.bincount(dev_bi_idx, minlength=bigram_buckets)

    lr_uni = np.log(dev_uni / dev_uni.sum()) - np.log(pool_uni / pool_uni.sum())
    lr_bi = np.log(dev_bi / dev_bi.sum()) - np.log(pool_bi / pool_bi.sum())

    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        blk = np.asarray(train_tokens[start:end], dtype=np.uint64)
        bi = (blk[:, :-1] * np.uint64(1315423911) + blk[:, 1:]) & mask
        out[start:end] = ((lr_uni[blk].sum(axis=1) + lr_bi[bi].sum(axis=1)) / (blk.shape[1] + bi.shape[1])).astype(np.float32)
    return out


def compute_dsir_exact_zero_collision(
    train_tokens: np.ndarray,
    dev_tokens: np.ndarray,
    vocab_size: int = 50257,
    alphas: tuple[float, ...] = (1.0, 0.01),
    batch_size: int = 50000,
) -> tuple[dict[float, np.ndarray], dict]:
    """100% zero-collision exact DSIR over all vocab_size unigrams and exact uint32 (u * V + v) bigrams.

    Allocates one flat uint32 pool bigram table of size V^2 (~9.41 GiB for V=50,257) when V^2 <= 2.6e9,
    or sparse sorted unique keys for small unit tests, returning scores for every alpha in alphas in a single pass.
    """
    n = len(train_tokens)
    v2 = int(vocab_size) * int(vocab_size)
    v_u64 = np.uint64(vocab_size)

    pool_uni_raw = np.zeros(vocab_size, dtype=np.uint64)
    pool_bi_raw = np.zeros(v2, dtype=np.uint32)
    n_pool_uni = 0
    n_pool_bi = 0
    for start in range(0, n, batch_size):
        blk = np.asarray(train_tokens[start : min(n, start + batch_size)], dtype=np.uint64)
        pool_uni_raw += np.bincount(blk.reshape(-1), minlength=vocab_size).astype(np.uint64)
        bi = (blk[:, :-1] * v_u64 + blk[:, 1:]).reshape(-1)
        np.add.at(pool_bi_raw, bi, 1)
        n_pool_uni += int(blk.size)
        n_pool_bi += int(bi.size)

    dev_u = np.asarray(dev_tokens, dtype=np.uint64)
    dev_uni_raw = np.bincount(dev_u.reshape(-1), minlength=vocab_size).astype(np.uint64)
    dev_bi_keys = (dev_u[:, :-1] * v_u64 + dev_u[:, 1:]).reshape(-1)
    dev_uniq_bi, dev_uniq_cnt = np.unique(dev_bi_keys, return_counts=True)
    n_dev_uni = int(dev_u.size)
    n_dev_bi = int(dev_bi_keys.size)

    n_observed_pool_bigrams = int(np.count_nonzero(pool_bi_raw))
    n_observed_dev_bigrams = int(len(dev_uniq_bi))

    # Build sparse dev lookup map only on dev_uniq_bi (<= 32,704 keys for 64x512 dev blocks!)
    dev_bi_full = np.zeros(v2, dtype=np.uint32)
    dev_bi_full[dev_uniq_bi] = dev_uniq_cnt.astype(np.uint32)

    results_by_alpha: dict[float, np.ndarray] = {}
    for alpha in alphas:
        lr_uni = (
            np.log((dev_uni_raw.astype(np.float64) + alpha) / (n_dev_uni + vocab_size * alpha))
            - np.log((pool_uni_raw.astype(np.float64) + alpha) / (n_pool_uni + vocab_size * alpha))
        )
        const_bi_shift = float(
            np.log(n_dev_bi + v2 * alpha) - np.log(n_pool_bi + v2 * alpha)
        )
        out = np.empty(n, dtype=np.float32)
        denom_len = float(train_tokens.shape[1] + (train_tokens.shape[1] - 1))
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            blk = np.asarray(train_tokens[start:end], dtype=np.uint64)
            bi = blk[:, :-1] * v_u64 + blk[:, 1:]
            u_sum = lr_uni[blk].sum(axis=1)
            # Exact log((c_dev + alpha) / (c_pool + alpha)) - const_bi_shift
            c_p = pool_bi_raw[bi].astype(np.float64)
            c_d = dev_bi_full[bi].astype(np.float64)
            b_sum = (np.log(c_d + alpha) - np.log(c_p + alpha)).sum(axis=1) - bi.shape[1] * const_bi_shift
            out[start:end] = ((u_sum + b_sum) / denom_len).astype(np.float32)
        results_by_alpha[alpha] = out

    meta = {
        "vocab_size": int(vocab_size),
        "total_possible_bigrams_V2": int(v2),
        "observed_distinct_pool_bigrams": n_observed_pool_bigrams,
        "observed_distinct_dev_bigrams": n_observed_dev_bigrams,
    }
    return results_by_alpha, meta
