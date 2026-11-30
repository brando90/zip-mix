#!/usr/bin/env python3
"""Score condition L1 and condition L2 for the Experiment 02 length-controlled follow-up.

The locked Phase 3–4 files under ../results/ are not written by this script.
Raw document text stays in ../data_cache/ (gitignored). Score tables are the record.

From the repository root, after the unit tests pass:

  python3 experiments/02_alignment_prior_analysis/phase3_4_length_controlled/run_length_controlled.py \
      --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import lz4.frame
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP02 = HERE.parent
SCRIPTS = EXP02 / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

import length_controlled as lc  # noqa: E402
import prior_core as pc  # noqa: E402

RESULTS = HERE / "results"
CACHE = EXP02 / "data_cache"
REPORT_DIR = EXP02 / "results"

CORPORA = {
    "fineweb_edu": {"path": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train"},
    "dclm": {"path": "mlfoundations/dclm-baseline-1.0", "name": None, "split": "train"},
    "pile": {"path": "monology/pile-uncopyrighted", "name": None, "split": "train"},
}

_PREPARED = None


def _init_worker(prepared):
    global _PREPARED
    _PREPARED = prepared


def _score_window(item):
    window = item
    if len(window) != lc.WINDOW_BYTES:
        raise ValueError(f"window is {len(window)} bytes, expected {lc.WINDOW_BYTES}")
    scored = pc.score_one(window, _PREPARED, level=pc.GZIP_LEVEL, ks=lc.K_PREFIXES)
    scored["cr_lz4_win"] = len(lz4.frame.compress(window)) / float(lc.WINDOW_BYTES)
    scored["cr_gzip_win"] = scored["cr_gzip"]
    return scored


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")


def package_versions() -> dict:
    import importlib.metadata as md
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "scipy", "datasets", "lz4", "pyarrow", "zstandard", "matplotlib"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "missing"
    return out


def mmlu_text(example: dict) -> str:
    letters = "ABCDEFGHIJ"
    lines = [str(example["question"]).strip()]
    for i, choice in enumerate(example["choices"]):
        lines.append(f"{letters[i]}. {choice}")
    return "\n".join(lines)


def gsm8k_question(example: dict) -> str:
    return str(example["question"]).strip()


def gsm8k_solution(example: dict) -> str:
    # L2 includes the worked solution. L1 does not.
    return str(example["question"]).strip() + "\n" + str(example["answer"]).strip()


def arc_text(example: dict) -> str:
    letters = example["choices"]["label"]
    texts = example["choices"]["text"]
    lines = [str(example["question"]).strip()]
    for letter, choice in zip(letters, texts):
        lines.append(f"{letter}. {choice}")
    return "\n".join(lines)


def dataset_revision(path: str) -> str:
    try:
        from huggingface_hub import dataset_info
        return str(dataset_info(path).sha)
    except Exception as exc:  # revision is provenance, not a score
        return f"unavailable:{type(exc).__name__}:{exc}"[:300]


def load_source_texts(reference_seed: int) -> tuple[dict, dict]:
    """Build the six source strings. No document from a corpus is read here."""
    from datasets import load_dataset

    print("loading alignment-reference sources", flush=True)
    mmlu = load_dataset("cais/mmlu", "all", split="validation")
    by_subject = {}
    for i, example in enumerate(mmlu):
        by_subject.setdefault(example["subject"], []).append(i)
    missing = [name for name in lc.MMLU_STEM_BIO_SUBJECTS if name not in by_subject]
    if missing:
        raise SystemExit(f"MMLU subjects missing: {missing}. Have {sorted(by_subject)}")

    def take_stratified(subjects):
        groups = [by_subject[name] for name in subjects]
        order = pc.stratified_indices(groups, int(sum(len(g) for g in groups)), reference_seed)
        texts = []
        for idx in order.tolist():
            texts.append(mmlu_text(mmlu[int(idx)]))
        return texts

    subjects_all = sorted(by_subject)
    mmlu_all = take_stratified(subjects_all)
    mmlu_stem = take_stratified(list(lc.MMLU_STEM_BIO_SUBJECTS))

    gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_order = pc.random_order(len(gsm), len(gsm), reference_seed)
    gsm_q = []
    gsm_sol = []
    for idx in gsm_order.tolist():
        example = gsm[int(idx)]
        gsm_q.append(gsm8k_question(example))
        gsm_sol.append(gsm8k_solution(example))

    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_order = pc.random_order(len(arc), len(arc), reference_seed)
    arc_items = [arc_text(arc[int(idx)]) for idx in arc_order.tolist()]

    humaneval = load_dataset("openai/openai_humaneval", split="test")
    he_texts = []
    for example in humaneval:
        he_texts.append(str(example["prompt"]).rstrip() + "\n" + str(example["canonical_solution"]).strip())
    mbpp = load_dataset("google-research-datasets/mbpp", split="train")
    mbpp_texts = []
    for example in mbpp:
        mbpp_texts.append(str(example["text"]).strip() + "\n" + str(example["code"]).strip())
    code_texts = he_texts + mbpp_texts
    code_order = pc.random_order(len(code_texts), len(code_texts), reference_seed)
    code_texts = [code_texts[int(i)] for i in code_order.tolist()]

    sources = {
        "l1_mmlu": mmlu_all,
        "l1_gsm8k": gsm_q,
        "l1_arc": arc_items,
        "l2_mmlu_stem_bio": mmlu_stem,
        "l2_gsm8k_solutions": gsm_sol,
        "l2_code": code_texts,
    }
    notes = {
        "l1_mmlu": "cais/mmlu all validation; question and choices; answer index excluded; stratified by subject",
        "l1_gsm8k": "openai/gsm8k main train; question only; worked solution excluded",
        "l1_arc": "allenai/ai2_arc ARC-Challenge validation; question and choices; answerKey excluded",
        "l2_mmlu_stem_bio": "cais/mmlu validation restricted to MMLU_STEM_BIO_SUBJECTS; answer index excluded",
        "l2_gsm8k_solutions": "openai/gsm8k main train; question plus worked solution, including the final line",
        "l2_code": "openai/openai_humaneval test prompt plus canonical_solution, then google-research-datasets/mbpp train instruction plus code; unit tests excluded",
        "revisions": {
            "cais/mmlu": dataset_revision("cais/mmlu"),
            "openai/gsm8k": dataset_revision("openai/gsm8k"),
            "allenai/ai2_arc": dataset_revision("allenai/ai2_arc"),
            "openai/openai_humaneval": dataset_revision("openai/openai_humaneval"),
            "google-research-datasets/mbpp": dataset_revision("google-research-datasets/mbpp"),
        },
        "reference_seed": reference_seed,
        "n_source_strings": {name: len(items) for name, items in sources.items()},
        "source_utf8_bytes": {
            name: len("\n".join(items).encode("utf-8")) for name, items in sources.items()
        },
    }
    return sources, notes


def blocks_from_sources(sources: dict) -> dict:
    blocks = {}
    for name, texts in sources.items():
        blocks[name] = lc.build_blocks(texts, lc.WINDOW_BYTES, lc.N_BLOCKS)
    return blocks


def manifest_from_blocks(blocks: dict, notes: dict) -> dict:
    suites = {}
    for name, items in blocks.items():
        suites[name] = []
        for order, block in enumerate(items):
            suites[name].append({
                "order": order,
                "nbytes": len(block),
                "sha256": sha256_bytes(block),
                "gzip_clen": pc.gzip_len(block),
                "prefix_utf8_replace": block.decode("utf-8", errors="replace")[:80],
            })
    return {
        "window_bytes": lc.WINDOW_BYTES,
        "n_blocks": lc.N_BLOCKS,
        "gzip_level": pc.GZIP_LEVEL,
        "note": (
            "Reference blocks are alignment references V inside gzip NCD. "
            "They are not a held-out model test and were not used to train a model."
        ),
        "sources": notes,
        "blocks": suites,
    }


def domain_of(example: dict, corpus: str) -> str:
    if corpus != "pile":
        return corpus
    meta = example.get("meta") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            meta = {}
    if isinstance(meta, dict):
        return str(meta.get("pile_set_name", "unknown"))
    return "unknown"


def stream_documents(corpus: str, n: int, seed: int, buffer: int, max_seen: int):
    from datasets import load_dataset

    cfg = CORPORA[corpus]
    kwargs = {"split": cfg["split"], "streaming": True}
    if cfg["name"]:
        ds = load_dataset(cfg["path"], cfg["name"], **kwargs)
    else:
        ds = load_dataset(cfg["path"], **kwargs)
    ds = ds.shuffle(seed=seed, buffer_size=buffer)
    rows = []
    seen = short = 0
    t_cr = 0.0
    for example in ds:
        seen += 1
        text = example.get("text") or ""
        raw = text.encode("utf-8")
        if len(raw) < lc.MIN_RAW_BYTES:
            short += 1
        else:
            window = lc.fixed_window(raw, lc.WINDOW_BYTES)
            t1 = time.perf_counter()
            cr_full = len(lz4.frame.compress(raw)) / float(len(raw))
            t_cr += time.perf_counter() - t1
            rows.append({
                "doc_id": f"{corpus}_seed{seed}_{len(rows):06d}",
                "corpus": corpus,
                "seed": seed,
                "domain": domain_of(example, corpus),
                "full_byte_length": len(raw),
                "window_bytes": len(window),
                "cr_lz4_full": cr_full,
                "window_sha256": sha256_bytes(window),
                "text_prefix": " ".join(window.decode("utf-8", errors="replace").split())[:240],
                "window": window,
            })
            if len(rows) % 1000 == 0:
                print(f"[{corpus} seed={seed}] kept={len(rows)} seen={seen}", flush=True)
        if len(rows) >= n or seen >= max_seen:
            break
    return rows, {"n_seen": seen, "n_short_dropped": short, "lz4_full_seconds": t_cr}


def score_windows(windows: list[bytes], prepared, workers: int) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    if workers <= 1:
        _init_worker(prepared)
        scored = [_score_window(w) for w in windows]
    else:
        chunksize = max(1, len(windows) // (workers * 8))
        scored = []
        with Pool(processes=workers, initializer=_init_worker, initargs=(prepared,)) as pool:
            for row in pool.imap(_score_window, windows, chunksize=chunksize):
                scored.append(row)
                if len(scored) % 500 == 0:
                    print(f"  scored {len(scored)}/{len(windows)}", flush=True)
    if len(scored) != len(windows):
        raise RuntimeError(f"scored {len(scored)} windows, expected {len(windows)}")
    return scored, time.perf_counter() - t0


def paired_diff(real: np.ndarray, shuf: np.ndarray, n_perm: int = 2000, seed: int = 42) -> dict:
    diff = np.asarray(real, dtype=float) - np.asarray(shuf, dtype=float)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(diff))
        if float((signs * diff).mean()) >= obs - 1e-12:
            ge += 1
    return {
        "n": int(len(diff)),
        "mean_real": float(np.mean(real)),
        "mean_shuffled": float(np.mean(shuf)),
        "mean_real_minus_shuffled": obs,
        "paired_signflip_p": (ge + 1) / (n_perm + 1),
        "n_perm": n_perm,
        "perm_seed": seed,
        "real_higher": bool(obs > 0 and ((ge + 1) / (n_perm + 1)) < pc.ALPHA_LEVEL),
    }


def shuffled_corpus_control(windows: list[bytes], blocks: dict, workers: int) -> dict:
    """First 200 FineWeb-EDU windows against real L2 blocks and equal-length byte shuffles."""
    take = windows[:200]
    shuf = {}
    for name in lc.L2_SUITES:
        shuf[name] = [lc.shuffled_block(block, seed=i + 1) for i, block in enumerate(blocks[name])]
    prepared_real = pc.prepare_suites({name: blocks[name] for name in lc.L2_SUITES})
    prepared_shuf = pc.prepare_suites(shuf)
    real_rows, _ = score_windows(take, prepared_real, workers)
    shuf_rows, _ = score_windows(take, prepared_shuf, workers)
    out = {"n_windows": len(take), "suites": {}}
    for name in lc.L2_SUITES:
        real = np.array([row[f"s_mean_{name}"] for row in real_rows], dtype=float)
        shuffled = np.array([row[f"s_mean_{name}"] for row in shuf_rows], dtype=float)
        out["suites"][name] = paired_diff(real, shuffled)
    out["all_real_higher"] = all(item["real_higher"] for item in out["suites"].values())
    return out


def one_corpus(corpus, seed, n, buffer, max_seen, workers, prepared, blocks) -> tuple[str, dict | None]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS / f"scores_{corpus}_seed{seed}.csv"
    out_meta = RESULTS / f"scores_{corpus}_seed{seed}_meta.json"
    control = None
    if out_csv.exists() and out_meta.exists():
        print(f"skip existing {out_csv}", flush=True)
        return str(out_csv), None
    t0 = time.time()
    rows, stream_meta = None, None
    last_error = None
    for attempt in range(3):
        try:
            rows, stream_meta = stream_documents(corpus, n, seed, buffer, max_seen)
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            print(f"stream attempt {attempt + 1} failed for {corpus} seed {seed}: {exc}", flush=True)
            time.sleep(10 * (attempt + 1))
    if last_error is not None:
        raise last_error
    if len(rows) < n:
        raise RuntimeError(f"{corpus} seed {seed} kept {len(rows)} documents, wanted {n}")
    if any(row["window_bytes"] != lc.WINDOW_BYTES for row in rows):
        raise RuntimeError("a window is not the locked byte length")
    if corpus == "fineweb_edu" and seed == lc.CORPUS_SEEDS[0]:
        print("shuffled-reference control on the first 200 FineWeb-EDU windows", flush=True)
        control = shuffled_corpus_control([row["window"] for row in rows], blocks, workers)
        write_json(RESULTS / "shuffled_reference_control.json", control)
        print(json.dumps(jsonable(control), indent=2), flush=True)
    scored, score_seconds = score_windows([row["window"] for row in rows], prepared, workers)
    records = []
    for row, sc in zip(rows, scored):
        rec = {k: v for k, v in row.items() if k != "window"}
        rec.update(sc)
        records.append(rec)
    frame = pd.DataFrame(records)
    if float(frame["window_bytes"].std()) != 0.0:
        raise RuntimeError("window length variance is not 0")
    frame.to_csv(out_csv, index=False)
    failed = RESULTS / f"scores_{corpus}_seed{seed}_FAILED.json"
    if failed.exists():
        failed.unlink()
    meta = {
        "corpus": corpus,
        "hf": CORPORA[corpus],
        "seed": seed,
        "n_kept": int(len(frame)),
        "min_raw_bytes": lc.MIN_RAW_BYTES,
        "window_bytes": lc.WINDOW_BYTES,
        "window_std": float(frame["window_bytes"].std()),
        "shuffle_buffer": buffer,
        "max_seen": max_seen,
        "gzip_level": pc.GZIP_LEVEL,
        "workers": workers,
        "n_blocks": lc.N_BLOCKS,
        "sampling": (
            "HF streaming IterableDataset.shuffle(seed, buffer_size) then the first N "
            f"documents with at least {lc.WINDOW_BYTES} UTF-8 bytes. The scored string is "
            "the first window_bytes of that document. This is not the Phase 3-4 512-byte draw."
        ),
        "wall_seconds": time.time() - t0,
        "score_seconds": score_seconds,
        "versions": package_versions(),
        "output": out_csv.name,
    }
    meta.update(stream_meta)
    write_json(out_meta, meta)
    print(json.dumps(jsonable(meta), indent=2), flush=True)
    return str(out_csv), control


def load_frames() -> list[pd.DataFrame]:
    frames = []
    for corpus in lc.CORPORA:
        for seed in lc.CORPUS_SEEDS:
            path = RESULTS / f"scores_{corpus}_seed{seed}.csv"
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            frames.append(frame)
    return frames


def analyze(n_perm: int, n_boot: int) -> dict:
    frames = load_frames()
    expected = {(c, s) for c in lc.CORPORA for s in lc.CORPUS_SEEDS}
    found = {(str(f["corpus"].iloc[0]), int(f["seed"].iloc[0])) for f in frames}
    missing = sorted(expected - found)
    seed_rows = []
    bucket = []
    pairs = []
    domains = []
    examples = []
    for frame in frames:
        corpus = str(frame["corpus"].iloc[0])
        seed = int(frame["seed"].iloc[0])
        for cr_axis in ("cr_lz4_win", "cr_lz4_full"):
            for suite in lc.ALL_SUITES:
                for aggregation in pc.AGGREGATIONS:
                    row = lc.summarize_draw(
                        frame, cr_axis, suite, aggregation, n_perm=n_perm, n_boot=n_boot, k=None,
                    )
                    row["corpus"] = corpus
                    row["seed"] = seed
                    seed_rows.append(row)
                    if cr_axis == "cr_lz4_win" and aggregation == "zipfit_mean":
                        for b in lc.bucket_rows(frame, cr_axis, suite, aggregation):
                            b["corpus"] = corpus
                            b["seed"] = seed
                            bucket.append(b)
                    if cr_axis == "cr_lz4_win":
                        for k in lc.K_PREFIXES:
                            krow = lc.summarize_draw(
                                frame, cr_axis, suite, aggregation, n_perm=n_perm, n_boot=n_boot, k=k,
                            )
                            krow["corpus"] = corpus
                            krow["seed"] = seed
                            seed_rows.append(krow)
        for aggregation in pc.AGGREGATIONS:
            for condition, suites in (("L1", lc.L1_SUITES), ("L2", lc.L2_SUITES)):
                for pair in lc.pairwise_spearman(frame, suites, aggregation):
                    pair["corpus"] = corpus
                    pair["seed"] = seed
                    pair["condition"] = condition
                    pairs.append(pair)
        if corpus == "pile":
            for suite in lc.ALL_SUITES:
                col = lc.score_column("zipfit_mean", suite)
                grouped = frame.groupby("domain")[col]
                for domain, series in grouped:
                    domains.append({
                        "corpus": corpus,
                        "seed": seed,
                        "domain": domain,
                        "suite": suite,
                        "condition": lc.CONDITION_OF[suite],
                        "n": int(series.shape[0]),
                        "mean_similarity": float(series.mean()),
                    })
        if corpus == "fineweb_edu" and seed == 42:
            for suite in lc.L2_SUITES:
                col = lc.score_column("zipfit_mean", suite)
                ordered = frame.sort_values(col)
                mid = len(ordered) // 2
                parts = (
                    ("lowest", ordered.head(5)),
                    ("middle", ordered.iloc[mid - 2: mid + 3]),
                    ("highest", ordered.tail(5)),
                )
                for stratum, part in parts:
                    for _, rec in part.iterrows():
                        examples.append({
                            "stratum": stratum,
                            "suite": suite,
                            "doc_id": rec["doc_id"],
                            "domain": rec["domain"],
                            "cr_lz4_win": float(rec["cr_lz4_win"]),
                            "full_byte_length": int(rec["full_byte_length"]),
                            "similarity": float(rec[col]),
                            "text_prefix": str(rec["text_prefix"])[:240],
                        })

    decision_rows = [r for r in seed_rows if r["k"] == lc.N_BLOCKS]
    flat_seed = []
    for row in decision_rows:
        flat = {k: v for k, v in row.items() if k not in ("counts", "mean_score_by_bucket", "excess_by_bucket", "pop")}
        flat_seed.append(flat)
    pd.DataFrame(flat_seed).to_csv(RESULTS / "tests.csv", index=False)
    pd.DataFrame(bucket).to_csv(RESULTS / "bucket_table.csv", index=False)
    pd.DataFrame(pairs).to_csv(RESULTS / "cross_suite.csv", index=False)
    if domains:
        pd.DataFrame(domains).to_csv(RESULTS / "pile_domain_means.csv", index=False)
    write_json(RESULTS / "examples_fineweb_seed42.json", examples)

    collapsed = lc.collapse_settings(decision_rows)
    calls = {}
    length_calls = {}
    retarget_calls = {}
    ranges = {}
    for condition, suites in (("L1", lc.L1_SUITES), ("L2", lc.L2_SUITES)):
        calls[condition] = {}
        for aggregation in pc.AGGREGATIONS:
            for cr_axis in ("cr_lz4_win", "cr_lz4_full"):
                subset = [
                    r for r in collapsed
                    if r["condition"] == condition and r["aggregation"] == aggregation and r["cr_axis"] == cr_axis
                ]
                key = f"{aggregation}__{cr_axis}"
                calls[condition][key] = lc.q2_call(subset, lc.CORPORA, suites)
        length_rows = [
            r for r in decision_rows
            if r["condition"] == condition and r["aggregation"] == "zipfit_mean" and r["cr_axis"] == "cr_lz4_win"
        ]
        length_calls[condition] = lc.length_call(length_rows)
        retarget_calls[condition] = {
            aggregation: lc.retarget_call([
                p["spearman"] for p in pairs
                if p["condition"] == condition and p["aggregation"] == aggregation
            ])
            for aggregation in pc.AGGREGATIONS
        }
        ranges[condition] = {}
        for aggregation in pc.AGGREGATIONS:
            subset = [
                r for r in decision_rows
                if r["condition"] == condition and r["aggregation"] == aggregation and r["cr_axis"] == "cr_lz4_win"
            ]
            diff_lo, diff_hi = lc.finite_range([r["mean_diff"] for r in subset])
            ex_lo, ex_hi = lc.finite_range([r["excess_mid"] for r in subset])
            len_lo, len_hi = lc.finite_range([r["spearman_length_score"] for r in subset])
            cr_lo, cr_hi = lc.finite_range([r["spearman_score_cr"] for r in subset])
            ranges[condition][aggregation] = {
                "n_draws": len(subset),
                "mean_diff_min": diff_lo,
                "mean_diff_max": diff_hi,
                "excess_min": ex_lo,
                "excess_max": ex_hi,
                "spearman_length_min": len_lo,
                "spearman_length_max": len_hi,
                "spearman_cr_min": cr_lo,
                "spearman_cr_max": cr_hi,
                "n_pass_A": int(sum(bool(r["pass_A"]) for r in subset)),
                "n_pass_B": int(sum(bool(r["pass_B"]) for r in subset)),
                "n_pass_A_and_B": int(sum(bool(r["pass_A"] and r["pass_B"]) for r in subset)),
            }
    observed_for_prediction = {}
    for condition in ("L1", "L2"):
        observed_for_prediction[condition] = {
            "q2_zipfit": calls[condition]["zipfit_mean__cr_lz4_win"],
            "q2_zipmix": calls[condition]["zipmix_max__cr_lz4_win"],
            "length": length_calls[condition],
            "retarget": retarget_calls[condition]["zipfit_mean"],
        }
    k_ranges = {}
    for condition, suites in (("L1", lc.L1_SUITES), ("L2", lc.L2_SUITES)):
        k_ranges[condition] = {}
        for k in lc.K_PREFIXES:
            subset = [
                r for r in seed_rows
                if r["k"] == k and r["condition"] == condition
                and r["aggregation"] == "zipfit_mean" and r["cr_axis"] == "cr_lz4_win"
            ]
            lo, hi = lc.finite_range([r["mean_diff"] for r in subset])
            k_ranges[condition][str(k)] = {
                "n_draws": len(subset),
                "mean_diff_min": lo,
                "mean_diff_max": hi,
                "n_pass_B": int(sum(bool(r["pass_B"]) for r in subset)),
            }

    cross_ranges = {}
    for condition in ("L1", "L2"):
        cross_ranges[condition] = {}
        for aggregation in pc.AGGREGATIONS:
            vals = [
                p["spearman"] for p in pairs
                if p["condition"] == condition and p["aggregation"] == aggregation
            ]
            lo, hi = lc.finite_range(vals)
            cross_ranges[condition][aggregation] = {"min": lo, "max": hi, "n": len(vals)}

    decision = {
        "primary_cr_axis": "cr_lz4_win",
        "headline_aggregation": "zipfit_mean",
        "missing_draws": missing,
        "calls": calls,
        "length_calls": length_calls,
        "retarget_calls": retarget_calls,
        "ranges": ranges,
        "k_prefix_zipfit_cr_lz4_win": k_ranges,
        "cross_suite_spearman": cross_ranges,
        "prediction_check": lc.prediction_rows(observed_for_prediction),
        "n_perm": n_perm,
        "n_boot": n_boot,
        "perm_seed": pc.PERM_SEED,
        "boot_seed": pc.BOOT_SEED,
    }
    write_json(RESULTS / "decision.json", decision)
    make_figures(bucket, pairs)
    return decision


def make_figures(bucket_rows_in: list[dict], pairs: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(bucket_rows_in)
    # Mean across the three corpus seeds of ZIP-FIT mean similarity.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for row_i, condition in enumerate(("L1", "L2")):
        suites = lc.L1_SUITES if condition == "L1" else lc.L2_SUITES
        for col_i, corpus in enumerate(lc.CORPORA):
            ax = axes[row_i, col_i]
            sub = frame[(frame["condition"] == condition) & (frame["corpus"] == corpus)]
            for suite in suites:
                one = sub[sub["suite"] == suite]
                xs = []
                means = []
                for bucket_index in range(pc.N_BUCKETS):
                    sl = one[one["bucket_index"] == bucket_index]
                    # A mean over fewer than 30 documents in a draw is not plotted.
                    if sl.empty or float(sl["n"].mean()) < 30:
                        continue
                    vals = sl["mean_similarity"].to_numpy(dtype=float)
                    xs.append(bucket_index)
                    means.append(float(np.nanmean(vals)))
                ax.plot(xs, means, marker="o", label=lc.SUITE_LABEL[suite].split(",")[0])
            ax.set_xticks(range(pc.N_BUCKETS), list(pc.P7_NAMES))
            ax.grid(True)
            ax.set_title(f"{condition}, {corpus}")
            ax.set_xlabel("P7 bucket of LZ4 CR on the 2,048-byte window")
            if col_i == 0:
                ax.set_ylabel("ZIP-FIT mean similarity (1 − gzip NCD)")
            ax.legend(fontsize=7)
    fig.suptitle("Document-window ZIP-FIT mean similarity by compression-ratio bucket")
    fig.tight_layout()
    fig.savefig(fig_dir / "zipfit_mean_by_bucket.png", dpi=120)
    plt.close(fig)

    # Mid minus high, one point per corpus seed. Primary axis is already in tests.csv;
    # this figure reads bucket means so it stays tied to the plotted curves.
    # The gap itself is plotted from tests if present.
    tests_path = RESULTS / "tests.csv"
    if tests_path.exists():
        tests = pd.read_csv(tests_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, condition in zip(axes, ("L1", "L2")):
            sub = tests[
                (tests["condition"] == condition)
                & (tests["aggregation"] == "zipfit_mean")
                & (tests["cr_axis"] == "cr_lz4_win")
                & (tests["k"] == lc.N_BLOCKS)
            ]
            for suite in (lc.L1_SUITES if condition == "L1" else lc.L2_SUITES):
                one = sub[sub["suite"] == suite]
                ax.scatter(one["corpus"], one["mean_diff"], label=suite, alpha=0.85)
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.grid(True)
            ax.set_title(condition)
            ax.set_xlabel("Corpus (3 seeds, 5,000 document windows each)")
            ax.set_ylabel("B4+B5 mean similarity minus B6+B7 mean similarity")
            ax.legend(fontsize=7)
        fig.suptitle("ZIP-FIT mid-band minus high-band similarity (1 − gzip NCD)")
        fig.tight_layout()
        fig.savefig(fig_dir / "zipfit_mid_minus_high.png", dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    pair_frame = pd.DataFrame(pairs)
    pair_frame = pair_frame[pair_frame["aggregation"] == "zipfit_mean"]
    labels = []
    mins = []
    maxs = []
    for condition in ("L1", "L2"):
        sub = pair_frame[pair_frame["condition"] == condition]
        for (a, b), group in sub.groupby(["suite_a", "suite_b"]):
            labels.append(f"{condition}\n{a.split('_', 1)[-1][:12]} vs {b.split('_', 1)[-1][:12]}")
            mins.append(float(group["spearman"].min()))
            maxs.append(float(group["spearman"].max()))
    x = np.arange(len(labels))
    ax.vlines(x, mins, maxs, color="C0")
    ax.scatter(x, mins, color="C0", label="min over 3 corpora × 3 seeds")
    ax.scatter(x, maxs, color="C0")
    ax.axhline(0.99, color="black", linestyle="--", linewidth=0.8, label="0.99")
    ax.axhline(0.90, color="gray", linestyle=":", linewidth=0.8, label="0.90")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("Spearman correlation of document ZIP-FIT similarity")
    ax.set_xlabel("Alignment-reference pair")
    ax.grid(True)
    ax.legend(fontsize=8)
    ax.set_title("Cross-reference rank correlation on the 2,048-byte windows")
    fig.tight_layout()
    fig.savefig(fig_dir / "cross_suite_spearman.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora", default="fineweb_edu,dclm,pile")
    parser.add_argument("--seeds", default="42,123,456")
    parser.add_argument("--n", type=int, default=lc.N_DOCS)
    parser.add_argument("--reference-seed", type=int, default=lc.REFERENCE_SEED)
    parser.add_argument("--buffer", type=int, default=lc.SHUFFLE_BUFFER)
    parser.add_argument("--max-seen", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-perm", type=int, default=pc.PERMUTATIONS)
    parser.add_argument("--n-boot", type=int, default=pc.BOOTSTRAP)
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.n != lc.N_DOCS and not args.references_only:
        # A shorter draw is a different condition. Refuse it on the decision path.
        if not args.analyze_only:
            raise SystemExit(f"document count is locked at {lc.N_DOCS} in the procedure")
    if tuple(int(s) for s in args.seeds.split(",")) != lc.CORPUS_SEEDS and not args.analyze_only:
        raise SystemExit(f"corpus seeds are locked at {lc.CORPUS_SEEDS}")
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        import zstandard  # noqa: F401  registers the zstd codec used by DCLM
    except ImportError as exc:
        raise SystemExit(f"zstandard is required for DCLM streaming: {exc}") from exc

    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.force:
        for path in RESULTS.glob("scores_*.csv"):
            path.unlink()
        for path in RESULTS.glob("scores_*_meta.json"):
            path.unlink()

    if args.analyze_only:
        decision = analyze(args.n_perm, args.n_boot)
        decision["wall_seconds_analyze"] = time.time() - t0
        write_json(RESULTS / "decision.json", decision)
        print(json.dumps(jsonable(decision["calls"]), indent=2), flush=True)
        return 0

    sources, notes = load_source_texts(args.reference_seed)
    blocks = blocks_from_sources(sources)
    manifest = manifest_from_blocks(blocks, notes)
    write_json(RESULTS / "reference_blocks_manifest.json", manifest)
    print("reference source bytes", json.dumps(notes["source_utf8_bytes"]), flush=True)
    controls = lc.run_controls(blocks)
    write_json(RESULTS / "positive_control.json", controls)
    print("positive control", json.dumps(jsonable(controls)), flush=True)
    if not controls["ok"]:
        raise SystemExit("positive control failed; refusing to score corpora")
    if args.references_only:
        print("references only; no corpus documents scored", flush=True)
        return 0

    prepared = pc.prepare_suites(blocks, level=pc.GZIP_LEVEL)
    failures = []
    written = []
    shuffled = None
    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for corpus in corpora:
        for seed in seeds:
            try:
                path, control = one_corpus(
                    corpus, seed, args.n, args.buffer, args.max_seen, args.workers, prepared, blocks,
                )
                written.append(path)
                if control is not None:
                    shuffled = control
            except Exception as exc:
                err = {"corpus": corpus, "seed": seed, "error": str(exc), "trace": traceback.format_exc()}
                failures.append(err)
                write_json(RESULTS / f"scores_{corpus}_seed{seed}_FAILED.json", err)
                print(f"FAILED {corpus} seed {seed}: {exc}", flush=True)

    decision = {}
    if not failures and len(written) == len(corpora) * len(seeds):
        print("analyzing", flush=True)
        decision = analyze(args.n_perm, args.n_boot)
    summary = {
        "wall_seconds": time.time() - t0,
        "written": written,
        "failures": [{k: v for k, v in f.items() if k != "trace"} for f in failures],
        "positive_control_ok": controls["ok"],
        "shuffled_reference_control": shuffled,
        "versions": package_versions(),
        "command": " ".join(sys.argv),
        "window_bytes": lc.WINDOW_BYTES,
        "n_blocks": lc.N_BLOCKS,
        "n_docs": args.n,
        "seeds": seeds,
        "corpora": corpora,
        "calls": decision.get("calls"),
        "prediction_check": decision.get("prediction_check"),
    }
    write_json(RESULTS / "run_summary.json", summary)
    print(json.dumps(jsonable(summary), indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
