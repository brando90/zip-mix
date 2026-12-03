#!/usr/bin/env python3
"""Score conditions L3, L4, and L4b on the length-controlled document draws.

The decision rule and the predicted calls are in PREREG.md. This script does
not edit the locked Phase 3-4 report or the length-controlled report.

From the repository root, after the tests:

    python3 experiments/02_alignment_prior_analysis/phase3_4_compressed_length_l3/run_compressed_length.py --workers 4

``--references-only`` builds blocks, checks hashes against the length-controlled
manifest, and runs the positive control. It does not score corpus documents.
``--analyze-only`` rebuilds the tables from the score CSVs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import lz4.frame
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase3_4_length_controlled"))
sys.path.insert(0, str(HERE.parent / "scripts"))

import compressed_length as cl  # noqa: E402
import length_controlled as lc  # noqa: E402
import prior_core as pc  # noqa: E402
import run_length_controlled as base  # noqa: E402

RESULTS = HERE / "results"
REPLICATE_ATOL = 1e-6
_STATE = {}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")


def ckpt(line: str) -> None:
    path = HERE / "CKPT_l3_compressed_length.md"
    stamp = time.strftime("%m-%d-%Y %H:%M:%S UTC", time.gmtime())
    with path.open("a") as handle:
        handle.write(f"- {stamp}: {line}\n")


def assert_published_block_hashes(blocks: dict) -> None:
    manifest = json.loads(cl.PUBLISHED_MANIFEST.read_text())
    for name, items in blocks.items():
        recorded = manifest["blocks"][name]
        if len(recorded) != len(items):
            raise RuntimeError(f"{name} has {len(items)} blocks, manifest has {len(recorded)}")
        for rec, block in zip(recorded, items):
            digest = sha256_bytes(block)
            if digest != rec["sha256"]:
                raise RuntimeError(f"block hash mismatch for {name} order {rec['order']}")
            got = pc.gzip_len(block)
            if int(got) != int(rec["gzip_clen"]):
                raise RuntimeError(f"block gzip length mismatch for {name} order {rec['order']}")
            if int(rec["nbytes"]) != len(block):
                raise RuntimeError(f"block byte length mismatch for {name} order {rec['order']}")


def positive_control(anchors: dict, blocks: dict) -> dict:
    """Gate. Corpus scoring does not start when ``ok`` is false.

    A reference block compressed against itself has 1 - NCD above 0.5, above
    an equal-length byte shuffle, and above equal-length random bytes.
    Sum-normalized similarity and min-normalized similarity of that copy also
    beat the shuffle. The length-controlled control on the fixed blocks must
    pass as well.
    """
    fixed = lc.run_controls(blocks)
    block = bytes(blocks["l2_code"][0])
    own = pc.gzip_len(block)
    joint = pc.gzip_len(block + block)
    self_ncd = pc.similarity_from_lengths(own, own, joint)
    self_sum = cl.sim_sum(own, own, joint)
    self_min = cl.sim_min(own, own, joint)
    shuf = lc.shuffled_block(block, seed=0)
    shuf_c = pc.gzip_len(shuf)
    shuf_joint = pc.gzip_len(block + shuf)
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=len(block), dtype=np.uint8).tobytes()
    noise_c = pc.gzip_len(noise)
    noise_joint = pc.gzip_len(block + noise)
    # One L3 window: the first 2,048 bytes of the code blob, scored with the
    # curve check on. This does not use a corpus document.
    code_span = anchors["l2_code"][0]["span"]
    probe = (code_span * (cl.WINDOW_BYTES // len(code_span) + 1))[: cl.WINDOW_BYTES]
    l3_probe = cl.score_l3(probe, anchors["l2_code"], verify_curve=True)
    ok = bool(
        fixed["ok"]
        and self_ncd > 0.5
        and self_ncd > pc.similarity_from_lengths(own, shuf_c, shuf_joint)
        and self_ncd > pc.similarity_from_lengths(own, noise_c, noise_joint)
        and self_sum > cl.sim_sum(own, shuf_c, shuf_joint)
        and self_min > 0.5
        and self_min > cl.sim_min(own, shuf_c, shuf_joint)
        and l3_probe["n"] == cl.N_BLOCKS
        and np.isfinite(l3_probe["s_mean"])
    )
    return {
        "fixed_block_control": fixed,
        "self_similarity_ncd": self_ncd,
        "self_similarity_sum": self_sum,
        "self_similarity_min": self_min,
        "shuffled_similarity_ncd": pc.similarity_from_lengths(own, shuf_c, shuf_joint),
        "noise_similarity_ncd": pc.similarity_from_lengths(own, noise_c, noise_joint),
        "l3_probe_match_abs_max": l3_probe["match_abs_max"],
        "l3_probe_similarity_mean": l3_probe["s_mean"],
        "ok": ok,
    }


def anchor_summary(anchors: dict) -> dict:
    out = {}
    for name, items in anchors.items():
        out[name] = {
            "n_blocks": len(items),
            "span_len": int(items[0]["span_len"]),
            "min_clen_across_blocks": int(min(a["min_clen"] for a in items)),
            "max_clen_across_blocks": int(min(a["max_clen"] for a in items)),
            "max_clen_best_block": int(max(a["max_clen"] for a in items)),
            "blocks": [
                {
                    "order": int(a["order"]),
                    "start": int(a["start"]),
                    "span_len": int(a["span_len"]),
                    "min_clen": int(a["min_clen"]),
                    "max_clen": int(a["max_clen"]),
                    "sha256_span": sha256_bytes(a["span"]),
                }
                for a in items
            ],
        }
    return out


def _init_worker(anchors, fixed):
    _STATE["anchors"] = anchors
    _STATE["fixed"] = fixed


def _score_window(window: bytes) -> dict:
    if len(window) != cl.WINDOW_BYTES:
        raise ValueError(f"window is {len(window)} bytes")
    row = {}
    hists = {}
    cx = None
    for suite in cl.ALL_SUITES:
        scored = cl.score_l3(window, _STATE["anchors"][suite])
        cx = scored["cx"]
        hists[suite] = scored["miss_hist"]
        row[f"s_mean_l3_{suite}"] = scored["s_mean"]
        row[f"s_max_l3_{suite}"] = scored["s_max"]
        row[f"cy_mean_{suite}"] = scored["cy_mean"]
        row[f"raw_mean_{suite}"] = scored["raw_mean"]
        row[f"match_abs_mean_{suite}"] = scored["match_abs_mean"]
        row[f"match_abs_max_{suite}"] = scored["match_abs_max"]
        row[f"n_within_8_{suite}"] = scored["n_within_8"]
        row[f"n_within_16_{suite}"] = scored["n_within_16"]
        for k in cl.K_PREFIXES:
            row[f"s_mean_l3_{suite}_k{k}"] = scored[f"s_mean_k{k}"]
            row[f"s_max_l3_{suite}_k{k}"] = scored[f"s_max_k{k}"]
        blocks, cys = _STATE["fixed"][suite]
        fixed_scores = cl.score_fixed(window, blocks, cys)
        for kind in ("rep", "l4", "l4b"):
            row[f"s_mean_{kind}_{suite}"] = fixed_scores[f"s_mean_{kind}"]
            row[f"s_max_{kind}_{suite}"] = fixed_scores[f"s_max_{kind}"]
            for k in cl.K_PREFIXES:
                row[f"s_mean_{kind}_{suite}_k{k}"] = fixed_scores[f"s_mean_{kind}_k{k}"]
                row[f"s_max_{kind}_{suite}_k{k}"] = fixed_scores[f"s_max_{kind}_k{k}"]
    row["gzip_clen"] = int(cx)
    row["cr_gzip_win"] = float(cx) / float(cl.WINDOW_BYTES)
    row["cr_lz4_win"] = len(lz4.frame.compress(window)) / float(cl.WINDOW_BYTES)
    row["_hists"] = hists
    return row


def _pair_mean(windows, anchors, suite: str, shuffle: bool) -> np.ndarray:
    means = np.empty(len(windows), dtype=float)
    for i, window in enumerate(windows):
        cx = pc.gzip_len(window)
        sims = np.empty(len(anchors), dtype=float)
        for b, anchor in enumerate(anchors):
            block, _raw, cy = cl.block_for_target(anchor, cx)
            if shuffle:
                block = lc.shuffled_block(block, seed=1000 + i * 100 + b)
                cy = pc.gzip_len(block)
            cxy = pc.gzip_len(window + block)
            sims[b] = pc.similarity_from_lengths(cx, cy, cxy)
        means[i] = float(sims.mean())
    return means


def shuffled_reference_control(windows: list[bytes], anchors: dict, fixed: dict) -> dict:
    """First 200 FineWeb-EDU windows. Real blocks versus an equal-length byte shuffle.

    L3 shuffles the compressed-length-matched block and recomputes its gzip
    length. L4 shuffles the original 2,048-byte block. The sign-flip null
    uses 2,000 flips and seed 42, matching the length-controlled control.
    """
    take = windows[:200]
    out = {"n_windows": len(take), "L3": {}, "L4": {}}
    for suite in cl.L2_SUITES:
        real = _pair_mean(take, anchors[suite], suite, shuffle=False)
        shuf = _pair_mean(take, anchors[suite], suite, shuffle=True)
        out["L3"][suite] = base.paired_diff(real, shuf)
        blocks, _cys = fixed[suite]
        l4_real = np.empty(len(take))
        l4_shuf = np.empty(len(take))
        shuf_blocks = [lc.shuffled_block(block, seed=i + 1) for i, block in enumerate(blocks)]
        real_cy = [pc.gzip_len(b) for b in blocks]
        shuf_cy = [pc.gzip_len(b) for b in shuf_blocks]
        for i, window in enumerate(take):
            cx = pc.gzip_len(window)
            real_sims = []
            shuf_sims = []
            for block, cy, sblock, scy in zip(blocks, real_cy, shuf_blocks, shuf_cy):
                real_sims.append(cl.sim_sum(cx, cy, pc.gzip_len(window + block)))
                shuf_sims.append(cl.sim_sum(cx, scy, pc.gzip_len(window + sblock)))
            l4_real[i] = float(np.mean(real_sims))
            l4_shuf[i] = float(np.mean(shuf_sims))
        out["L4"][suite] = base.paired_diff(l4_real, l4_shuf)
        out["L3"][suite]["note"] = "ZIP-FIT mean of 1 - NCD on compressed-length-matched blocks"
        out["L4"][suite]["note"] = "ZIP-FIT mean of sum-normalized similarity on the original blocks"
    out["all_real_higher"] = all(
        item["real_higher"] for part in ("L3", "L4") for item in out[part].values()
    )
    return out


def published_csv(corpus: str, seed: int) -> Path:
    return cl.PUBLISHED_RESULTS / f"scores_{corpus}_seed{seed}.csv"


def published_meta(corpus: str, seed: int) -> Path:
    return cl.PUBLISHED_RESULTS / f"scores_{corpus}_seed{seed}_meta.json"


def check_draw_identity(rows: list[dict], corpus: str, seed: int, stream_meta: dict) -> None:
    meta = json.loads(published_meta(corpus, seed).read_text())
    if int(meta["n_kept"]) != len(rows):
        raise RuntimeError(f"{corpus} seed {seed} kept {len(rows)}, published kept {meta['n_kept']}")
    if int(stream_meta["n_seen"]) != int(meta["n_seen"]) or int(stream_meta["n_short_dropped"]) != int(meta["n_short_dropped"]):
        raise RuntimeError(
            f"{corpus} seed {seed} stream counts {stream_meta['n_seen']}/{stream_meta['n_short_dropped']} "
            f"do not match published {meta['n_seen']}/{meta['n_short_dropped']}"
        )
    frame = pd.read_csv(published_csv(corpus, seed), usecols=["window_sha256", "doc_id"])
    got = [row["window_sha256"] for row in rows]
    if frame["window_sha256"].tolist() != got:
        raise RuntimeError(f"{corpus} seed {seed} window hashes do not match the length-controlled draw")
    if frame["doc_id"].tolist() != [row["doc_id"] for row in rows]:
        raise RuntimeError(f"{corpus} seed {seed} document ids do not match")


def check_replication(frame: pd.DataFrame, corpus: str, seed: int) -> dict:
    usecols = ["gzip_clen", "cr_lz4_win"]
    for suite in cl.ALL_SUITES:
        usecols.extend([f"s_mean_{suite}", f"s_max_{suite}"])
    published = pd.read_csv(published_csv(corpus, seed), usecols=usecols)
    report = {"corpus": corpus, "seed": seed, "max_abs": {}}
    gzip_diff = int(np.max(np.abs(frame["gzip_clen"].to_numpy(dtype=int) - published["gzip_clen"].to_numpy(dtype=int))))
    cr_diff = float(np.max(np.abs(frame["cr_lz4_win"].to_numpy(dtype=float) - published["cr_lz4_win"].to_numpy(dtype=float))))
    report["max_abs"]["gzip_clen"] = gzip_diff
    report["max_abs"]["cr_lz4_win"] = cr_diff
    worst = 0.0
    if gzip_diff != 0 or cr_diff > 1e-12:
        raise RuntimeError(f"{corpus} seed {seed} window compression does not match the published draw")
    for suite in cl.ALL_SUITES:
        for kind in ("s_mean", "s_max"):
            diff = float(np.max(np.abs(
                frame[f"{kind}_rep_{suite}"].to_numpy(dtype=float) - published[f"{kind}_{suite}"].to_numpy(dtype=float)
            )))
            report["max_abs"][f"{kind}_{suite}"] = diff
            worst = max(worst, diff)
            if diff > REPLICATE_ATOL:
                raise RuntimeError(
                    f"{corpus} seed {seed} {kind} {suite} replication diff {diff} exceeds {REPLICATE_ATOL}"
                )
    report["max_abs_similarity"] = worst
    return report


def score_windows(windows: list[bytes], anchors, fixed, workers: int) -> tuple[list[dict], dict, float]:
    t0 = time.perf_counter()
    hists = {suite: np.zeros(cl.MISS_HIST_CAP + 1, dtype=np.int64) for suite in cl.ALL_SUITES}
    scored = []
    if workers <= 1:
        _init_worker(anchors, fixed)
        iterator = map(_score_window, windows)
        total_workers = 1
    else:
        pool = Pool(processes=workers, initializer=_init_worker, initargs=(anchors, fixed))
        iterator = pool.imap(_score_window, windows, chunksize=max(1, len(windows) // (workers * 8)))
        total_workers = workers
    try:
        for row in iterator:
            hist_map = row.pop("_hists")
            for suite, hist in hist_map.items():
                hists[suite] += np.asarray(hist, dtype=np.int64)
            scored.append(row)
            if len(scored) % 500 == 0:
                print(f"  scored {len(scored)}/{len(windows)}", flush=True)
    finally:
        if workers > 1:
            pool.close()
            pool.join()
    if len(scored) != len(windows):
        raise RuntimeError(f"scored {len(scored)} windows, expected {len(windows)}")
    del total_workers
    return scored, hists, time.perf_counter() - t0


def one_corpus(corpus, seed, workers, anchors, fixed) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS / f"scores_{corpus}_seed{seed}.csv"
    out_meta = RESULTS / f"scores_{corpus}_seed{seed}_meta.json"
    if out_csv.exists() and out_meta.exists():
        print(f"skip existing {out_csv}", flush=True)
        return
    t0 = time.time()
    rows = None
    stream_meta = None
    last_error = None
    for attempt in range(3):
        try:
            rows, stream_meta = base.stream_documents(
                corpus, cl.N_DOCS, seed, lc.SHUFFLE_BUFFER, max_seen=200_000
            )
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            print(f"stream attempt {attempt + 1} failed for {corpus} seed {seed}: {exc}", flush=True)
            time.sleep(10 * (attempt + 1))
    if last_error is not None:
        failed = {
            "corpus": corpus,
            "seed": seed,
            "error": f"{type(last_error).__name__}: {last_error}",
            "traceback": traceback.format_exc(),
        }
        write_json(RESULTS / f"scores_{corpus}_seed{seed}_FAILED.json", failed)
        raise last_error
    if len(rows) < cl.N_DOCS:
        raise RuntimeError(f"{corpus} seed {seed} kept {len(rows)} documents, wanted {cl.N_DOCS}")
    check_draw_identity(rows, corpus, seed, stream_meta)
    windows = [row["window"] for row in rows]
    control = None
    if corpus == "fineweb_edu" and seed == cl.CORPUS_SEEDS[0]:
        print("shuffled-reference control on the first 200 FineWeb-EDU windows", flush=True)
        control = shuffled_reference_control(windows, anchors, fixed)
        write_json(RESULTS / "shuffled_reference_control.json", control)
        print(json.dumps(jsonable({k: control[k] for k in ("all_real_higher",)}), indent=2), flush=True)
    scored, hists, score_seconds = score_windows(windows, anchors, fixed, workers)
    records = []
    for row, sc in zip(rows, scored):
        rec = {k: v for k, v in row.items() if k != "window"}
        rec.update(sc)
        records.append(rec)
    frame = pd.DataFrame(records)
    replication = check_replication(frame, corpus, seed)
    frame.to_csv(out_csv, index=False)
    failed_path = RESULTS / f"scores_{corpus}_seed{seed}_FAILED.json"
    if failed_path.exists():
        failed_path.unlink()
    match = {}
    for suite, hist in hists.items():
        match[suite] = {
            "median_abs_miss": cl.median_from_histogram(hist),
            "frac_within_16": float(hist[: cl.MATCH_WIDE + 1].sum() / hist.sum()),
            "frac_within_8": float(hist[: cl.MATCH_TIGHT + 1].sum() / hist.sum()),
            "n_pairs": int(hist.sum()),
            "label": cl.match_label_from_histogram(hist),
        }
        np.save(RESULTS / f"miss_hist_{corpus}_seed{seed}_{suite}.npy", hist)
    meta = {
        "corpus": corpus,
        "seed": int(seed),
        "n_kept": int(len(frame)),
        "stream": stream_meta,
        "published_meta": json.loads(published_meta(corpus, seed).read_text()),
        "replication": replication,
        "match": match,
        "score_seconds": score_seconds,
        "wall_seconds": time.time() - t0,
        "workers": workers,
        "shuffled_control_all_real_higher": None if control is None else bool(control["all_real_higher"]),
    }
    # The published meta contains a wall clock, not a secret. Keep the draw counts only.
    meta["published_draw"] = {
        "n_seen": meta["published_meta"].get("n_seen"),
        "n_short_dropped": meta["published_meta"].get("n_short_dropped"),
        "n_kept": meta["published_meta"].get("n_kept"),
    }
    meta.pop("published_meta")
    write_json(out_meta, meta)
    print(
        f"[{corpus} seed={seed}] replication max abs {replication['max_abs_similarity']:.3e} "
        f"score {score_seconds:.1f}s",
        flush=True,
    )
    ckpt(f"scored {corpus} seed {seed}; replication max abs {replication['max_abs_similarity']:.3e}")


def load_frames() -> list[pd.DataFrame]:
    frames = []
    for corpus in lc.CORPORA:
        for seed in cl.CORPUS_SEEDS:
            path = RESULTS / f"scores_{corpus}_seed{seed}.csv"
            if not path.exists():
                continue
            frames.append(pd.read_csv(path))
    return frames


def similarity_frame(frame: pd.DataFrame, condition: str, suite: str) -> pd.DataFrame:
    prefix = {"L3": "l3", "L4": "l4", "L4b": "l4b"}[condition]
    return pd.DataFrame({
        "full_byte_length": frame["full_byte_length"].to_numpy(),
        "window_bytes": frame["window_bytes"].to_numpy(),
        "cr_lz4_win": frame["cr_lz4_win"].to_numpy(dtype=float),
        "cr_lz4_full": frame["cr_lz4_full"].to_numpy(dtype=float),
        "cr_gzip_win": frame["cr_gzip_win"].to_numpy(dtype=float),
        f"s_mean_{suite}": frame[f"s_mean_{prefix}_{suite}"].to_numpy(dtype=float),
        f"s_max_{suite}": frame[f"s_max_{prefix}_{suite}"].to_numpy(dtype=float),
    })


def analyze() -> dict:
    frames = load_frames()
    if len(frames) != 9:
        raise RuntimeError(f"need 9 score files, found {len(frames)}")
    seed_rows = []
    bucket_rows = []
    pair_rows = []
    n_done = 0
    for frame in frames:
        corpus = str(frame["corpus"].iloc[0])
        seed = int(frame["seed"].iloc[0])
        for condition in cl.SIMILARITY_CONDITIONS:
            wide = pd.DataFrame({
                "cr_lz4_win": frame["cr_lz4_win"].to_numpy(dtype=float),
            })
            prefix = {"L3": "l3", "L4": "l4", "L4b": "l4b"}[condition]
            for suite in cl.ALL_SUITES:
                wide[f"s_mean_{suite}"] = frame[f"s_mean_{prefix}_{suite}"].to_numpy(dtype=float)
                wide[f"s_max_{suite}"] = frame[f"s_max_{prefix}_{suite}"].to_numpy(dtype=float)
            for family, suites in (("L1", cl.L1_SUITES), ("L2", cl.L2_SUITES)):
                for aggregation in ("zipfit_mean", "zipmix_max"):
                    for row in lc.pairwise_spearman(wide, suites, aggregation=aggregation):
                        row.update({
                            "corpus": corpus,
                            "seed": seed,
                            "similarity_condition": condition,
                            "source_family": family,
                        })
                        pair_rows.append(row)
            for suite in cl.ALL_SUITES:
                view = similarity_frame(frame, condition, suite)
                for axis in ("cr_lz4_win", "cr_lz4_full"):
                    for aggregation in ("zipfit_mean", "zipmix_max"):
                        summary = lc.summarize_draw(view, axis, suite, aggregation)
                        summary.update({
                            "corpus": corpus,
                            "seed": seed,
                            "similarity_condition": condition,
                            "source_family": summary["condition"],
                        })
                        seed_rows.append(summary)
                        if axis == "cr_lz4_win":
                            for brow in lc.bucket_rows(view, axis, suite, aggregation):
                                brow.update({
                                    "corpus": corpus,
                                    "seed": seed,
                                    "similarity_condition": condition,
                                    "source_family": cl.SOURCE_FAMILY[suite],
                                })
                                bucket_rows.append(brow)
                        n_done += 1
                        if n_done % 24 == 0:
                            print(f"  summarized {n_done}", flush=True)
    flat = []
    for row in seed_rows:
        flat.append({
            "similarity_condition": row["similarity_condition"],
            "source_family": row["source_family"],
            "cr_axis": row["cr_axis"],
            "corpus": row["corpus"],
            "seed": row["seed"],
            "suite": row["suite"],
            "aggregation": row["aggregation"],
            "excess_mid": row["excess_mid"],
            "mean_diff": row["mean_diff"],
            "perm_excess_p": row["perm_excess_p"],
            "perm_diff_p": row["perm_diff_p"],
            "pass_A": row["pass_A"],
            "pass_B": row["pass_B"],
            "goldilocks_seed": row["goldilocks_seed"],
            "monotone_seed": row["monotone_seed"],
            "spearman_score_cr": row["spearman_score_cr"],
            "spearman_length_score": row["spearman_length_score"],
            "mean_mid": row["mean_mid"],
            "mean_high": row["mean_high"],
            "mean_low": row["mean_low"],
            "mid_minus_low": row["mid_minus_low"],
            "n_mid": row["n_mid"],
            "n_high": row["n_high"],
            "n_low": row["n_low"],
            "pop_mid": row["pop_mid"],
            "boot_diff_lo": row["boot_diff_lo"],
            "boot_diff_hi": row["boot_diff_hi"],
            "boot_excess_lo": row["boot_excess_lo"],
            "boot_excess_hi": row["boot_excess_hi"],
            "window_std": row["window_std"],
            "score_mean": row["score_mean"],
        })
    tests = pd.DataFrame(flat)
    tests.to_csv(RESULTS / "tests.csv", index=False)
    pd.DataFrame(bucket_rows).to_csv(RESULTS / "bucket_table.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(RESULTS / "cross_suite.csv", index=False)

    calls = {}
    for condition in cl.SIMILARITY_CONDITIONS:
        calls[condition] = {}
        for family, suites in (("L1", cl.L1_SUITES), ("L2", cl.L2_SUITES)):
            calls[condition][family] = {}
            for aggregation in ("zipfit_mean", "zipmix_max"):
                for axis in ("cr_lz4_win", "cr_lz4_full"):
                    subset = [
                        r for r in seed_rows
                        if r["similarity_condition"] == condition
                        and r["source_family"] == family
                        and r["aggregation"] == aggregation
                        and r["cr_axis"] == axis
                    ]
                    collapsed = lc.collapse_settings(subset, suites=suites)
                    key = f"{aggregation}__{axis}"
                    calls[condition][family][key] = lc.q2_call(collapsed, suites=suites)
    observed = {}
    for condition, family_map in calls.items():
        for family, axis_map in family_map.items():
            for key, call in axis_map.items():
                aggregation, axis = key.split("__")
                observed[(condition, family, aggregation, axis)] = call
    pred_rows = cl.prediction_rows(observed)

    labels = {}
    for condition in cl.SIMILARITY_CONDITIONS:
        zipfit_window = [
            r for r in seed_rows
            if r["similarity_condition"] == condition
            and r["aggregation"] == "zipfit_mean"
            and r["cr_axis"] == "cr_lz4_win"
        ]
        labels[condition] = {"length": lc.length_call(zipfit_window)}
        for family, suites in (("L1", cl.L1_SUITES), ("L2", cl.L2_SUITES)):
            vals = [
                r["spearman"] for r in pair_rows
                if r["similarity_condition"] == condition
                and r["source_family"] == family
                and r["aggregation"] == "zipfit_mean"
            ]
            labels[condition][f"retarget_{family}"] = lc.retarget_call(vals)

    hist = np.zeros(cl.MISS_HIST_CAP + 1, dtype=np.int64)
    for path in sorted(RESULTS.glob("miss_hist_*_*.npy")):
        hist += np.load(path)
    labels["L3"]["match"] = cl.match_label_from_histogram(hist) if int(hist.sum()) else "match_failed"
    labels["L3"]["match_median_abs_miss"] = cl.median_from_histogram(hist) if int(hist.sum()) else None
    labels["L3"]["match_frac_within_16"] = (
        float(hist[: cl.MATCH_WIDE + 1].sum() / hist.sum()) if int(hist.sum()) else None
    )
    labels["L3"]["match_n_pairs"] = int(hist.sum())

    label_rows = []
    expected_labels = {
        ("L3", "length"): "length_decoupled",
        ("L4", "length"): "length_decoupled",
        ("L4b", "length"): "length_decoupled",
        ("L3", "retarget_L1"): "partial_retarget",
        ("L3", "retarget_L2"): "retargets",
        ("L4", "retarget_L1"): "partial_retarget",
        ("L4", "retarget_L2"): "retargets",
        ("L4b", "retarget_L1"): "partial_retarget",
        ("L4b", "retarget_L2"): "retargets",
        ("L3", "match"): "match_ok",
    }
    for (condition, quantity), predicted in expected_labels.items():
        actual = labels[condition].get(quantity)
        label_rows.append({
            "condition": condition,
            "quantity": quantity,
            "predicted": predicted,
            "observed": actual,
            "match": actual == predicted,
        })

    def zipfit_window(condition, suite=None):
        rows = [
            r for r in seed_rows
            if r["similarity_condition"] == condition
            and r["aggregation"] == "zipfit_mean"
            and r["cr_axis"] == "cr_lz4_win"
            and (suite is None or r["suite"] == suite)
        ]
        return rows

    numeric = []
    l3_sp = [r["spearman_score_cr"] for r in zipfit_window("L3")]
    sp_lo, sp_hi = cl.finite_range(l3_sp)
    numeric.append({
        "quantity": "L3_zipfit_spearman_band",
        "predicted": list(cl.L3_SPEARMAN_BAND),
        "observed": [sp_lo, sp_hi],
        "match": cl.within_closed_band(l3_sp, *cl.L3_SPEARMAN_BAND),
    })
    l3_gaps = [r["mean_diff"] for r in zipfit_window("L3")]
    numeric.append({
        "quantity": "L3_abs_mean_gap_under_0.005_majority",
        "predicted": True,
        "observed_fraction": float(np.mean([abs(v) < cl.L3_ABS_GAP_MAJORITY for v in l3_gaps])),
        "observed_range": list(cl.finite_range(l3_gaps)),
        "match": cl.majority_under(l3_gaps, cl.L3_ABS_GAP_MAJORITY),
    })
    code_sp = [r["spearman_score_cr"] for r in zipfit_window("L4", "l2_code")]
    numeric.append({
        "quantity": "L4_l2_code_spearman_at_most_-0.40",
        "predicted_max": cl.L4_CODE_SPEARMAN_MAX,
        "observed_range": list(cl.finite_range(code_sp)),
        "match": bool(code_sp) and max(code_sp) <= cl.L4_CODE_SPEARMAN_MAX,
    })
    for suite in ("l2_code", "l2_gsm8k_solutions"):
        vals = [r["spearman_score_cr"] for r in zipfit_window("L4b", suite)]
        numeric.append({
            "quantity": f"L4b_{suite}_spearman_band",
            "predicted": list(cl.L4B_FLAT_BAND),
            "observed": list(cl.finite_range(vals)),
            "match": cl.within_closed_band(vals, *cl.L4B_FLAT_BAND),
        })

    ranges = {}
    for condition in cl.SIMILARITY_CONDITIONS:
        for family in ("L1", "L2"):
            rows = [
                r for r in zipfit_window(condition)
                if r["source_family"] == family
            ]
            gap_lo, gap_hi = cl.finite_range([r["mean_diff"] for r in rows])
            ex_lo, ex_hi = cl.finite_range([r["excess_mid"] for r in rows])
            sp_a, sp_b = cl.finite_range([r["spearman_score_cr"] for r in rows])
            n_b = sum(bool(r["pass_B"]) for r in rows)
            ranges[f"{condition}_{family}"] = {
                "n": len(rows),
                "n_pass_B": n_b,
                "mean_gap": [gap_lo, gap_hi],
                "excess": [ex_lo, ex_hi],
                "spearman": [sp_a, sp_b],
            }

    decision = {
        "calls": calls,
        "labels": labels,
        "prediction_rows": pred_rows,
        "label_rows": label_rows,
        "numeric_predictions": numeric,
        "ranges_zipfit_window": ranges,
        "n_seed_rows": len(seed_rows),
        "n_draws": len(frames),
    }
    write_json(RESULTS / "decision.json", decision)
    make_figures(bucket_rows)
    write_examples(frames)
    print(json.dumps(jsonable({"calls": calls, "labels": {k: labels[k].get("match", labels[k].get("length")) for k in labels}}), indent=2))
    return decision


def write_examples(frames: list[pd.DataFrame]) -> None:
    frame = next(f for f in frames if str(f["corpus"].iloc[0]) == "fineweb_edu" and int(f["seed"].iloc[0]) == 42)
    examples = {}
    for column in ("s_mean_l3_l2_code", "s_mean_l4_l2_code", "s_mean_l4b_l2_code", "s_mean_l3_l1_mmlu"):
        ordered = frame.sort_values(column)
        keep = ["doc_id", "text_prefix", "cr_lz4_win", "gzip_clen", column, "match_abs_mean_l2_code"]
        examples[column] = {
            "lowest": ordered.head(5)[keep].to_dict(orient="records"),
            "highest": ordered.tail(5)[keep].to_dict(orient="records"),
        }
    write_json(RESULTS / "examples_fineweb_seed42.json", examples)


def make_figures(bucket_rows_in: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(bucket_rows_in)
    # Average the three seeds. Thin buckets stay visible as points; the report names their counts.
    grouped = (
        frame.groupby(
            ["similarity_condition", "aggregation", "corpus", "suite", "bucket_index", "bucket"],
            as_index=False,
        )
        .agg(mean_similarity=("mean_similarity", "mean"), n=("n", "sum"))
    )

    def draw(condition, aggregation, path, ylabel):
        sub = grouped[(grouped["similarity_condition"] == condition) & (grouped["aggregation"] == aggregation)]
        corpora = list(lc.CORPORA)
        fig, axes = plt.subplots(1, len(corpora), figsize=(12, 3.6), sharey=True)
        for ax, corpus in zip(axes, corpora):
            part = sub[sub["corpus"] == corpus]
            for suite in cl.ALL_SUITES:
                one = part[part["suite"] == suite].sort_values("bucket_index")
                y = one["mean_similarity"].to_numpy(dtype=float)
                n = one["n"].to_numpy(dtype=float)
                y = np.where(n >= 30, y, np.nan)
                ax.plot(one["bucket_index"], y, marker="o", label=suite)
            ax.set_xticks(range(7))
            ax.set_xticklabels(list(pc.P7_NAMES))
            ax.set_title(corpus)
            ax.set_xlabel("P7 bucket of window LZ4 compression ratio")
            ax.grid(True)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)

    draw(
        "L3",
        "zipfit_mean",
        fig_dir / "l3_zipfit_mean_by_bucket.png",
        "ZIP-FIT mean similarity, 1 − NCD",
    )
    # Code and solution slope under the three similarities, FineWeb-EDU / DCLM / Pile.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, corpus in zip(axes, lc.CORPORA):
        for condition, style in (("L3", "-"), ("L4", "--"), ("L4b", ":")):
            one = grouped[
                (grouped["similarity_condition"] == condition)
                & (grouped["aggregation"] == "zipfit_mean")
                & (grouped["corpus"] == corpus)
                & (grouped["suite"] == "l2_code")
            ].sort_values("bucket_index")
            y = one["mean_similarity"].to_numpy(dtype=float)
            n = one["n"].to_numpy(dtype=float)
            ax.plot(one["bucket_index"], np.where(n >= 30, y, np.nan), linestyle=style, marker="o", label=condition)
        ax.set_xticks(range(7))
        ax.set_xticklabels(list(pc.P7_NAMES))
        ax.set_title(corpus)
        ax.set_xlabel("P7 bucket of window LZ4 compression ratio")
        ax.grid(True)
    axes[0].set_ylabel("ZIP-FIT mean similarity\n(L3: 1 − NCD; L4: sum-normalized; L4b: min-normalized)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "l2_code_zipfit_by_condition.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        analyze()
        return
    print("loading alignment-reference sources", flush=True)
    sources, notes = base.load_source_texts(cl.REFERENCE_SEED)
    blocks = base.blocks_from_sources(sources)
    assert_published_block_hashes(blocks)
    print("published reference-block hashes match", flush=True)
    anchors = {}
    for name, texts in sources.items():
        blob = cl.source_blob(texts)
        joined = b"".join(blocks[name])
        if blob[: len(joined)] != joined:
            raise RuntimeError(f"{name} concatenation prefix is not the fixed 2,048-byte blocks")
        print(f"building compressed-length curves for {name} ({len(blob)} bytes)", flush=True)
        anchors[name] = cl.build_anchors(blob)
    fixed = {}
    for name, items in blocks.items():
        fixed[name] = (items, [pc.gzip_len(block) for block in items])
    control = positive_control(anchors, blocks)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / "positive_control.json", control)
    write_json(RESULTS / "anchor_summary.json", {"anchors": anchor_summary(anchors), "sources": notes})
    print(json.dumps(jsonable({"positive_control_ok": control["ok"]}), indent=2), flush=True)
    if not control["ok"]:
        raise SystemExit("positive control failed; corpus documents were not scored")
    ckpt("positive control passed; corpus scoring has not been started by a failed control")
    if args.references_only:
        print("references-only: no corpus document was scored", flush=True)
        return
    ckpt("corpus scoring started")
    for corpus in lc.CORPORA:
        for seed in cl.CORPUS_SEEDS:
            one_corpus(corpus, seed, args.workers, anchors, fixed)
    analyze()
    ckpt("analyze finished")


if __name__ == "__main__":
    main()
