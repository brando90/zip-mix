#!/usr/bin/env python3
"""Pure functions for Experiment 02 Phase 3 and Phase 4.

Zip-Mix is maximum similarity over alignment-reference items.
ZIP-FIT (arXiv:2410.18194) is mean similarity over those items.
The two aggregations are never combined.

Compression ratio (CR) is compressed bytes divided by raw bytes.
Normalized compression distance (NCD) uses gzip, matching the ZIP-FIT setup
in experiments/02_alignment_prior_analysis/README.md. Similarity is 1 - NCD.
LZ4 CR is the bucket axis (Compel / Phase 1). Gzip CR is recorded only so the
two compressors can be compared.

The proposal P7 buckets are left-closed and right-open, and the last bucket
is open on the right:

    B1 [0, 0.50), B2 [0.50, 0.60), B3 [0.60, 0.67), B4 [0.67, 0.73),
    B5 [0.73, 0.80), B6 [0.80, 0.90), B7 [0.90, infinity).

Mid band is B4+B5. High band is B6+B7.
"""
from __future__ import annotations

import gzip
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

P7_EDGES = np.array([0.50, 0.60, 0.67, 0.73, 0.80, 0.90], dtype=float)
P7_NAMES = ("B1", "B2", "B3", "B4", "B5", "B6", "B7")
P7_INTERVALS = (
    "[0, 0.50)",
    "[0.50, 0.60)",
    "[0.60, 0.67)",
    "[0.67, 0.73)",
    "[0.73, 0.80)",
    "[0.80, 0.90)",
    "[0.90, inf)",
)
N_BUCKETS = 7
MID_INDEX = (3, 4)  # B4, B5
HIGH_INDEX = (5, 6)  # B6, B7
TAU = 1e-3
GZIP_LEVEL = 9
PERMUTATIONS = 10_000
BOOTSTRAP = 1_000
PERM_SEED = 42
BOOT_SEED = 43
ALPHA_LEVEL = 0.05
QUARTILE_MIN_N = 30
# A corpus x suite x aggregation passes a criterion only if at least this
# many independent corpus-sample seeds pass it, out of the locked seed count.
SEED_MAJORITY = 2
N_SEEDS_REQUIRED = 3

SUITES = ("mmlu", "gsm8k", "arc")
AGGREGATIONS = ("zipmix_max", "zipfit_mean")
AGG_COLUMN = {"zipmix_max": "s_max", "zipfit_mean": "s_mean"}


def gzip_len(data: bytes, level: int = GZIP_LEVEL) -> int:
    """Byte length of a gzip member. mtime is fixed so the header is stable.

    The header width does not depend on mtime, so the length matches
    gzip.compress(..., mtime=None) as well. mtime=0 keeps repeats identical.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("gzip_len expects bytes")
    return len(gzip.compress(bytes(data), compresslevel=level, mtime=0))


def ncd_from_lengths(cx: float, cy: float, cxy: float) -> float:
    denom = cx if cx >= cy else cy
    if denom <= 0:
        raise ValueError("NCD denominator must be positive")
    numer = cxy - (cy if cy < cx else cx)
    return float(numer / denom)


def similarity_from_lengths(cx: float, cy: float, cxy: float) -> float:
    return 1.0 - ncd_from_lengths(cx, cy, cxy)


def assign_p7(cr: float) -> int:
    """Return 0..6 for one compression ratio. CR below 0 lands in B1."""
    value = float(cr)
    for i, edge in enumerate(P7_EDGES):
        if value < edge:
            return i
    return N_BUCKETS - 1


def assign_p7_array(cr) -> np.ndarray:
    values = np.asarray(cr, dtype=float)
    # np.digitize right=False: index i with edges[i-1] <= x < edges[i].
    return np.digitize(values, P7_EDGES, right=False).astype(int)


def bucket_counts(buckets, n_buckets: int = N_BUCKETS) -> np.ndarray:
    return np.bincount(np.asarray(buckets, dtype=int), minlength=n_buckets).astype(float)


def population_share(buckets, n_buckets: int = N_BUCKETS) -> np.ndarray:
    counts = bucket_counts(buckets, n_buckets)
    total = counts.sum()
    if total <= 0:
        raise ValueError("no documents")
    return counts / total


def alignment_prior(scores, buckets, n_buckets: int = N_BUCKETS, tau: float = TAU) -> np.ndarray:
    """Sum-score prior with Laplace smoothing tau on every bucket, including empty ones.

    alpha_m = (sum_{d in B_m} s(d) + tau) / (sum_j sum_{d in B_j} s(d) + M * tau)
    """
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    if scores.shape != buckets.shape:
        raise ValueError("scores and buckets must have the same shape")
    sums = np.bincount(buckets, weights=scores, minlength=n_buckets).astype(float)
    numer = sums + tau
    denom = float(numer.sum())
    if denom <= 0:
        raise ValueError("prior denominator is non-positive")
    return numer / denom


def excess_weight(alpha, share) -> np.ndarray:
    return np.asarray(alpha, dtype=float) - np.asarray(share, dtype=float)


def mean_by_bucket(scores, buckets, n_buckets: int = N_BUCKETS):
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    counts = np.bincount(buckets, minlength=n_buckets).astype(float)
    sums = np.bincount(buckets, weights=scores, minlength=n_buckets).astype(float)
    means = np.full(n_buckets, np.nan)
    nz = counts > 0
    means[nz] = sums[nz] / counts[nz]
    return means, counts


def band_mask(buckets, indexes: Sequence[int]) -> np.ndarray:
    buckets = np.asarray(buckets, dtype=int)
    return np.isin(buckets, np.asarray(list(indexes), dtype=int))


def band_mean(scores, buckets, indexes: Sequence[int]):
    mask = band_mask(buckets, indexes)
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    return float(np.asarray(scores, dtype=float)[mask].mean()), n


def band_alpha(alpha, indexes: Sequence[int]) -> float:
    alpha = np.asarray(alpha, dtype=float)
    return float(sum(alpha[i] for i in indexes))


def entropy(p) -> float:
    values = np.asarray(p, dtype=float)
    values = values[values > 0]
    return float(-(values * np.log(values)).sum())


def _residuals(a: np.ndarray, z: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(design, a, rcond=None)
    return a - design @ beta


def partial_pearson(x, y, z):
    """Pearson partial correlation of x and y controlling for z (one covariate, with intercept).

    The p-value uses a two-sided t test with n - 3 degrees of freedom.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    if len(x) < 5:
        return float("nan"), float("nan")
    rx = _residuals(x, z)
    ry = _residuals(y, z)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan"), float("nan")
    r = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    df = n - 3
    if abs(r) >= 1.0:
        return r, 0.0
    tstat = r * np.sqrt(df / (1.0 - r * r))
    p = float(2 * stats.t.sf(abs(tstat), df))
    return r, p


def partial_spearman(x, y, z):
    """Pearson partial correlation of the ranks of x, y, and z."""
    return partial_pearson(stats.rankdata(x), stats.rankdata(y), stats.rankdata(z))


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def length_quartile_ids(byte_length) -> tuple[np.ndarray, np.ndarray]:
    """Quartile ids 0..3 from the sample's own 25/50/75 percent cut points.

    Ties at a cut point go to the higher quartile (np.digitize right=False).
    """
    length = np.asarray(byte_length, dtype=float)
    cuts = np.quantile(length, [0.25, 0.5, 0.75])
    return np.digitize(length, cuts, right=False).astype(int), cuts


def _mid_excess(scores, buckets, tau: float, pop_mid: float) -> float:
    sums = np.bincount(np.asarray(buckets, dtype=int), weights=np.asarray(scores, dtype=float), minlength=N_BUCKETS)
    numer = sums + tau
    return float((numer[MID_INDEX[0]] + numer[MID_INDEX[1]]) / numer.sum() - pop_mid)


def _mean_diff(scores, buckets) -> float:
    mid, n_mid = band_mean(scores, buckets, MID_INDEX)
    high, n_high = band_mean(scores, buckets, HIGH_INDEX)
    if n_mid == 0 or n_high == 0:
        return float("nan")
    return float(mid - high)


def permutation_tests(scores, buckets, n_perm: int = PERMUTATIONS, seed: int = PERM_SEED, tau: float = TAU):
    """One-sided permutation tests. Buckets stay fixed. Scores are shuffled.

    Null for excess: scores are exchangeable across documents, so mid-band
    sum-score weight matches the mid-band document share (up to smoothing).
    The comparison is not to a uniform 1/M share.

    Null for the mean gap: the same exchangeability null. Statistic is
    mean(score | B4+B5) - mean(score | B6+B7). Positive means the mid band
    has the higher mean similarity.

    Shuffling scores onto a fixed bucket pattern is a random subset of the
    same size, so the mid-band sum and the high-band mean are computed from
    a shuffled copy without rebuilding the histogram. p = (count of null
    statistics >= observed + 1) / (n_perm + 1).
    """
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    share = population_share(buckets)
    pop_mid = float(share[MID_INDEX[0]] + share[MID_INDEX[1]])
    mid = band_mask(buckets, MID_INDEX)
    high = band_mask(buckets, HIGH_INDEX)
    n_mid = int(mid.sum())
    n_high = int(high.sum())
    sum_all = float(scores.sum())
    denom = sum_all + N_BUCKETS * tau
    obs_sum_mid = float(scores[mid].sum()) if n_mid else 0.0
    obs_excess = (obs_sum_mid + 2.0 * tau) / denom - pop_mid
    if n_mid and n_high:
        obs_diff = float(scores[mid].mean() - scores[high].mean())
    else:
        obs_diff = float("nan")
    rng = np.random.default_rng(seed)
    work = scores.copy()
    ge_excess = 0
    ge_diff = 0
    null_excess_sum = 0.0
    for _ in range(n_perm):
        rng.shuffle(work)
        sum_mid = float(work[:n_mid].sum()) if n_mid else 0.0
        ex = (sum_mid + 2.0 * tau) / denom - pop_mid
        null_excess_sum += ex
        if ex >= obs_excess - 1e-12:
            ge_excess += 1
        if n_mid and n_high and not np.isnan(obs_diff):
            diff = float(work[:n_mid].mean() - work[n_mid:n_mid + n_high].mean())
            if diff >= obs_diff - 1e-12:
                ge_diff += 1
    p_excess = (ge_excess + 1) / (n_perm + 1)
    p_diff = float("nan") if not (n_mid and n_high) else (ge_diff + 1) / (n_perm + 1)
    return {
        "excess_mid": obs_excess,
        "pop_mid": pop_mid,
        "perm_excess_ge": ge_excess,
        "perm_excess_p": p_excess,
        "perm_excess_null_mean": null_excess_sum / n_perm,
        "mean_diff": obs_diff,
        "perm_diff_ge": ge_diff,
        "perm_diff_p": p_diff,
        "n_perm": n_perm,
        "perm_seed": seed,
    }


def bootstrap_intervals(scores, buckets, n_boot: int = BOOTSTRAP, seed: int = BOOT_SEED, tau: float = TAU):
    """Percentile 95 percent intervals from resampling documents with replacement.

    The resampling unit is the document inside one corpus draw. This is not
    an interval across corpus seeds.
    """
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    n = len(scores)
    rng = np.random.default_rng(seed)
    excess = np.empty(n_boot)
    diff = np.empty(n_boot)
    for i in range(n_boot):
        take = rng.integers(0, n, n)
        s = scores[take]
        b = buckets[take]
        share = population_share(b)
        pop_mid = float(share[MID_INDEX[0]] + share[MID_INDEX[1]])
        excess[i] = _mid_excess(s, b, tau, pop_mid)
        diff[i] = _mean_diff(s, b)
    def pct(a):
        ok = a[np.isfinite(a)]
        if len(ok) == 0:
            return float("nan"), float("nan")
        lo, hi = np.quantile(ok, [0.025, 0.975])
        return float(lo), float(hi)
    ex_lo, ex_hi = pct(excess)
    df_lo, df_hi = pct(diff)
    return {
        "boot_excess_lo": ex_lo,
        "boot_excess_hi": ex_hi,
        "boot_diff_lo": df_lo,
        "boot_diff_hi": df_hi,
        "n_boot": n_boot,
        "boot_seed": seed,
        "boot_diff_finite": int(np.isfinite(diff).sum()),
    }


def quartile_table(scores, buckets, byte_length, tau: float = TAU):
    qid, cuts = length_quartile_ids(byte_length)
    rows = []
    for q in range(4):
        mask = qid == q
        n = int(mask.sum())
        if n == 0:
            rows.append({"quartile": q, "n": 0, "eligible": False})
            continue
        s = np.asarray(scores, dtype=float)[mask]
        b = np.asarray(buckets, dtype=int)[mask]
        share = population_share(b)
        alpha = alignment_prior(s, b, tau=tau)
        mean_mid, n_mid = band_mean(s, b, MID_INDEX)
        mean_high, n_high = band_mean(s, b, HIGH_INDEX)
        eligible = n_mid >= QUARTILE_MIN_N and n_high >= QUARTILE_MIN_N
        diff = float(mean_mid - mean_high) if eligible or (n_mid and n_high) else float("nan")
        rows.append({
            "quartile": q,
            "n": n,
            "byte_lo": float(np.asarray(byte_length)[mask].min()),
            "byte_hi": float(np.asarray(byte_length)[mask].max()),
            "n_mid": n_mid,
            "n_high": n_high,
            "mean_mid": mean_mid,
            "mean_high": mean_high,
            "mean_diff": diff,
            "excess_mid": float(band_alpha(alpha, MID_INDEX) - (share[3] + share[4])),
            "eligible": bool(eligible),
            "mid_higher": bool(eligible and diff > 0),
        })
    return {"cuts": [float(c) for c in cuts], "rows": rows}


def length_control_flag(qrows: list[dict]) -> str:
    """Return pass, fail, or not_estimable for the pre-registered length split.

    Pass means the mid-band mean similarity exceeds the high-band mean
    similarity in at least 3 quartiles that each have at least 30 documents
    in both bands. A mid-band peak need not be a monotone function of CR, so
    this flag does not use the partial correlation. The partial correlation
    is reported beside it.
    """
    eligible = [r for r in qrows if r.get("eligible")]
    if len(eligible) < 3:
        return "not_estimable"
    n_pos = sum(1 for r in eligible if r.get("mid_higher"))
    return "pass" if n_pos >= 3 else "fail"


def summarize_scores(scores, buckets, byte_length, cr, cr_gzip=None,
                     n_perm: int = PERMUTATIONS, n_boot: int = BOOTSTRAP,
                     perm_seed: int = PERM_SEED, boot_seed: int = BOOT_SEED,
                     tau: float = TAU) -> dict:
    scores = np.asarray(scores, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    byte_length = np.asarray(byte_length, dtype=float)
    cr = np.asarray(cr, dtype=float)
    share = population_share(buckets)
    alpha = alignment_prior(scores, buckets, tau=tau)
    means, counts = mean_by_bucket(scores, buckets)
    mean_mid, n_mid = band_mean(scores, buckets, MID_INDEX)
    mean_high, n_high = band_mean(scores, buckets, HIGH_INDEX)
    perm = permutation_tests(scores, buckets, n_perm=n_perm, seed=perm_seed, tau=tau)
    boot = bootstrap_intervals(scores, buckets, n_boot=n_boot, seed=boot_seed, tau=tau)
    qtab = quartile_table(scores, buckets, byte_length, tau=tau)
    sp_cr, sp_cr_p = spearman(scores, cr)
    sp_len_cr, sp_len_cr_p = spearman(byte_length, cr)
    sp_len_s, sp_len_s_p = spearman(byte_length, scores)
    part_r, part_p = partial_pearson(scores, cr, byte_length)
    rank_r, rank_p = partial_spearman(scores, cr, byte_length)
    gzip_r, gzip_p = (float("nan"), float("nan"))
    if cr_gzip is not None:
        gzip_r, gzip_p = spearman(cr, cr_gzip)
    out = {
        "n": int(len(scores)),
        "tau": tau,
        "counts": counts.tolist(),
        "pop": share.tolist(),
        "alpha": alpha.tolist(),
        "excess": excess_weight(alpha, share).tolist(),
        "mean_score": means.tolist(),
        "alpha_mid": band_alpha(alpha, MID_INDEX),
        "alpha_high": band_alpha(alpha, HIGH_INDEX),
        "pop_mid": float(share[3] + share[4]),
        "pop_high": float(share[5] + share[6]),
        "mean_mid": mean_mid,
        "mean_high": mean_high,
        "n_mid": n_mid,
        "n_high": n_high,
        "entropy_alpha": entropy(alpha),
        "entropy_pop": entropy(share),
        "spearman_score_cr": sp_cr,
        "spearman_score_cr_p": sp_cr_p,
        "spearman_length_cr": sp_len_cr,
        "spearman_length_cr_p": sp_len_cr_p,
        "spearman_length_score": sp_len_s,
        "spearman_length_score_p": sp_len_s_p,
        "partial_pearson_score_cr_length": part_r,
        "partial_pearson_p": part_p,
        "partial_spearman_score_cr_length": rank_r,
        "partial_spearman_p": rank_p,
        "spearman_lz4_gzip": gzip_r,
        "spearman_lz4_gzip_p": gzip_p,
        "length_control": length_control_flag(qtab["rows"]),
        "quartiles": qtab,
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else float("nan"),
    }
    out.update(perm)
    out.update(boot)
    out["pass_A"] = bool(out["excess_mid"] > 0 and out["perm_excess_p"] < ALPHA_LEVEL)
    out["pass_B"] = bool(
        np.isfinite(out["mean_diff"]) and out["mean_diff"] > 0 and out["perm_diff_p"] < ALPHA_LEVEL
    )
    out["pass_C"] = out["length_control"] == "pass"
    return out


def criterion_majority(flags: Iterable[bool], n_required: int = N_SEEDS_REQUIRED, need: int = SEED_MAJORITY) -> str:
    flags = list(flags)
    if len(flags) != n_required:
        return "missing_seed"
    return "pass" if sum(bool(f) for f in flags) >= need else "fail"


def score_one(raw: bytes, prepared: Sequence[tuple], level: int = GZIP_LEVEL, ks: Sequence[int] = (50, 100)) -> dict:
    """Score one document against prepared suites.

    prepared items are (name, list[bytes], list[cy]).
    Returns Zip-Mix max and ZIP-FIT mean at the full suite and at each prefix k.
    """
    if len(raw) == 0:
        raise ValueError("empty document")
    cx = gzip_len(raw, level)
    row = {"gzip_clen": cx, "cr_gzip": cx / len(raw)}
    for name, items, cy in prepared:
        sims = np.empty(len(items), dtype=float)
        for i, (item, cy_i) in enumerate(zip(items, cy)):
            cxy = gzip_len(raw + item, level)
            sims[i] = similarity_from_lengths(cx, cy_i, cxy)
        row[f"s_max_{name}"] = float(sims.max()) if len(sims) else float("nan")
        row[f"s_mean_{name}"] = float(sims.mean()) if len(sims) else float("nan")
        row[f"n_neg_{name}"] = int((sims < 0).sum())
        row[f"n_sim_{name}"] = int(len(sims))
        for k in ks:
            if len(sims) >= k:
                row[f"s_max_{name}_k{k}"] = float(sims[:k].max())
                row[f"s_mean_{name}_k{k}"] = float(sims[:k].mean())
    return row


def prepare_suites(suites: dict, level: int = GZIP_LEVEL):
    prepared = []
    for name, items in suites.items():
        blobs = []
        for item in items:
            blobs.append(item if isinstance(item, (bytes, bytearray)) else str(item).encode("utf-8"))
        cy = [gzip_len(blob, level) for blob in blobs]
        prepared.append((name, blobs, cy))
    return prepared


def positive_control_document(val_item: bytes, min_bytes: int = 512) -> bytes:
    doc = bytes(val_item)
    if len(doc) == 0:
        raise ValueError("empty validation item")
    while len(doc) < min_bytes:
        doc = doc + b"\n" + bytes(val_item)
    return doc


def control_gap(val_item: bytes, other_items: Sequence[bytes], level: int = GZIP_LEVEL) -> dict:
    """Positive control: a document that repeats one reference item.

    Zip-Mix max similarity must exceed ZIP-FIT mean similarity, and must
    exceed the max similarity of an equal-length random-byte document.
    """
    doc = positive_control_document(val_item)
    items = [bytes(val_item)] + [bytes(x) for x in other_items]
    prepared = prepare_suites({"probe": items}, level=level)
    pos = score_one(doc, prepared, level=level, ks=())
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=len(doc), dtype=np.uint8).tobytes()
    neg = score_one(noise, prepared, level=level, ks=())
    return {
        "pos_max": pos["s_max_probe"],
        "pos_mean": pos["s_mean_probe"],
        "neg_max": neg["s_max_probe"],
        "doc_bytes": len(doc),
        "n_items": len(items),
        "max_beats_mean": pos["s_max_probe"] > pos["s_mean_probe"],
        "copy_beats_noise": pos["s_max_probe"] > neg["s_max_probe"],
    }


def largest_remainder_quotas(sizes: Sequence[int], n: int) -> np.ndarray:
    sizes = np.asarray(sizes, dtype=int)
    if sizes.sum() <= 0:
        raise ValueError("empty groups")
    n = int(min(n, int(sizes.sum())))
    raw = sizes / sizes.sum() * n
    base = np.minimum(np.floor(raw).astype(int), sizes)
    remaining = n - int(base.sum())
    order = np.argsort(-(raw - np.floor(raw)))
    for j in order:
        if remaining <= 0:
            break
        if base[j] < sizes[j]:
            base[j] += 1
            remaining -= 1
    # If rounding caps left a deficit, fill groups that still have room.
    if remaining > 0:
        for j in np.argsort(-sizes):
            room = int(sizes[j] - base[j])
            if room <= 0:
                continue
            take = min(room, remaining)
            base[j] += take
            remaining -= take
            if remaining <= 0:
                break
    return base


def stratified_indices(groups: Sequence[Sequence[int]], n: int, seed: int) -> np.ndarray:
    """Sample n indices, quotas proportional to group size, then shuffle the order.

    The returned order is the prefix order: the first k entries are the k-item
    reference used for the |V| sensitivity.
    """
    sizes = [len(g) for g in groups]
    quotas = largest_remainder_quotas(sizes, n)
    rng = np.random.default_rng(seed)
    chosen = []
    for group, take in zip(groups, quotas):
        group = np.asarray(list(group), dtype=int)
        if take <= 0:
            continue
        pick = rng.choice(group, size=int(take), replace=False)
        chosen.extend(int(x) for x in np.atleast_1d(pick))
    order = np.asarray(chosen, dtype=int)
    rng.shuffle(order)
    return order


def random_order(n_total: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = min(int(n), int(n_total))
    chosen = rng.choice(int(n_total), size=n, replace=False)
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=int)
