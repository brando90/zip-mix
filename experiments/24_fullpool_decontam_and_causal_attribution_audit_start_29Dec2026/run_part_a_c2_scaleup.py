#!/usr/bin/env python3
"""Execute Experiment 24 Parts A and C2 on the 1.5M-chunk GPT-2 pool and 493k-chunk native Qwen2.5 pool.

  - H24-A: Exhaustive full-chunk (0 truncation) decontamination scan of:
           (1) ALL 1,500,000 Exp 21 512-token GPT-2 training chunks against pubmed, legal_patent,
               and code_qa dev (64), eval_target (1,024), and eval_broad (2,048) blocks (plus dev vs eval);
           (2) ALL 493,141 Exp 22 512-token native Qwen2.5 training chunks + 64 dev blocks against
               eval_target (1,024), eval_broad (1,913), AND all 5,261 held-out MCQ items;
           followed by clean-subset re-analysis of every primary contrast (U1-U7 on Exp 21; P0-P3c on clean Exp 22).
  - H24-C2: Full 2x3 DSIR Hashing x Smoothing factorial ({shared_10k, uni50k_bi131k, exact_zero_collision V^2} x
            {alpha=1.0, alpha=0.01}) across all 1,500,000 chunks x 3 targets + global 65.1% vs stratified 26.0% ES audit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import stats

from exp24_core import (
    agreement_metrics,
    build_strict_mcq_item_index,
    compute_dsir_50k_131k,
    compute_dsir_exact_zero_collision,
    compute_dsir_shared_10k,
    extract_13grams,
    scan_text_against_mcq_index,
    top_decile_jaccard,
)

REPO = Path(__file__).resolve().parents[2]
E20_DIR = REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026"
E21_DIR = REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026"
E22_DIR = REPO / "experiments/22_powered_cpt_positive_control_start_26Dec2026"


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e21_analyze = _load_mod("_e21_analyze_24", E21_DIR / "analyze.py")
e22_analyze = _load_mod("_e22_analyze_24", E22_DIR / "analyze.py")

_W_TOK = None
_W_GRAM_MAP: dict[bytes, tuple[int, ...]] = {}
_W_EXACT_MAP: dict[bytes, tuple[int, ...]] = {}
_W_MCQ_INDEX: dict | None = None


def _init_scan_worker(
    model_id: str,
    gram_map: dict[bytes, tuple[int, ...]],
    exact_map: dict[bytes, tuple[int, ...]],
    mcq_index: dict | None,
) -> None:
    from transformers import AutoTokenizer

    global _W_TOK, _W_GRAM_MAP, _W_EXACT_MAP, _W_MCQ_INDEX
    _W_TOK = AutoTokenizer.from_pretrained(model_id)
    _W_GRAM_MAP = gram_map
    _W_EXACT_MAP = exact_map
    _W_MCQ_INDEX = mcq_index


def _scan_pool_slice(task: tuple[str, int, int, str]) -> tuple[set[int], set[int], set[tuple[str, int]]]:
    arr_path, start, end, dtype_name = task
    arr = np.load(arr_path, mmap_mode="r")
    exact_hits: set[int] = set()
    gram_hits: set[int] = set()
    mcq_hits: set[tuple[str, int]] = set()
    tok = _W_TOK
    gmap = _W_GRAM_MAP
    emap = _W_EXACT_MAP
    midx = _W_MCQ_INDEX

    for i in range(start, end):
        row = np.asarray(arr[i], dtype=dtype_name)
        eh = hashlib.blake2b(row.tobytes(), digest_size=12).digest()
        if eh in emap:
            exact_hits.update(emap[eh])
        txt = tok.decode(row.tolist())
        for g in extract_13grams(txt):
            if g in gmap:
                gram_hits.update(gmap[g])
        if midx is not None:
            mcq_hits.update(scan_text_against_mcq_index(txt, midx))
    return exact_hits, gram_hits, mcq_hits


def scan_holdouts_against_pool(
    holdout_blocks: np.ndarray,
    pool_paths: list[Path],
    model_id: str,
    dtype_name: str,
    workers: int,
    mcq_index: dict | None = None,
) -> tuple[set[int], set[int], set[tuple[str, int]]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    gram_map: dict[bytes, list[int]] = defaultdict(list)
    exact_map: dict[bytes, list[int]] = defaultdict(list)
    for idx, row in enumerate(holdout_blocks):
        r_cast = np.asarray(row, dtype=dtype_name)
        eh = hashlib.blake2b(r_cast.tobytes(), digest_size=12).digest()
        exact_map[eh].append(idx)
        txt = tok.decode(row.tolist())
        for g in extract_13grams(txt):
            gram_map[g].append(idx)

    g_frozen = {k: tuple(v) for k, v in gram_map.items()}
    e_frozen = {k: tuple(v) for k, v in exact_map.items()}

    tasks = []
    for pp in pool_paths:
        n_rows = len(np.load(pp, mmap_mode="r"))
        chunk_sz = max(1, (n_rows + max(1, workers * 4) - 1) // max(1, workers * 4))
        for s in range(0, n_rows, chunk_sz):
            tasks.append((str(pp), s, min(n_rows, s + chunk_sz), dtype_name))

    exact_hits: set[int] = set()
    gram_hits: set[int] = set()
    mcq_hits: set[tuple[str, int]] = set()
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_scan_worker,
        initargs=(model_id, g_frozen, e_frozen, mcq_index),
    ) as ex:
        for eh, gh, mh in ex.map(_scan_pool_slice, tasks):
            exact_hits.update(eh)
            gram_hits.update(gh)
            mcq_hits.update(mh)
    return exact_hits, gram_hits, mcq_hits


def check_dev_vs_eval_overlap(dev_blocks: np.ndarray, eval_blocks: np.ndarray, tok, dtype_name: str) -> tuple[set[int], set[int]]:
    dev_exact = {hashlib.blake2b(np.asarray(r, dtype=dtype_name).tobytes(), digest_size=12).digest() for r in dev_blocks}
    dev_grams: set[bytes] = set()
    for r in dev_blocks:
        dev_grams.update(extract_13grams(tok.decode(r.tolist())))
    ex_hits, gr_hits = set(), set()
    for idx, r in enumerate(eval_blocks):
        eh = hashlib.blake2b(np.asarray(r, dtype=dtype_name).tobytes(), digest_size=12).digest()
        if eh in dev_exact:
            ex_hits.add(idx)
        if extract_13grams(tok.decode(r.tolist())) & dev_grams:
            gr_hits.add(idx)
    return ex_hits, gr_hits


COHORTS = (
    ("pubmed", "clean_subset_reanalysis_sherlock", "exp21_pubmed_runs", "pubmed_analysis.json"),
    ("legal_patent", "clean_subset_reanalysis_mercury2_16gb", "exp21_legal_runs", "legal_patent_analysis.json"),
    ("legal_patent", "clean_subset_reanalysis_sherlock_48gb", "exp21_legal_sherlock_runs", "legal_patent_analysis_sherlock.json"),
)


def validate_rows(rows: np.ndarray, mask: np.ndarray, name: str) -> None:
    if (mask.ndim != 1 or mask.dtype != bool or not mask.any()
            or rows.ndim != 2 or rows.shape[1] != len(mask) or not np.isfinite(rows).all()):
        raise ValueError(f"Invalid {name} rows or clean mask")


def eval_exp21_clean_subset(
    run_dir: Path, clean_tgt_mask: np.ndarray, clean_brd_mask: np.ndarray, seeds: list[int],
    *, reference: dict | None = None,
) -> dict:
    """Check the unmasked arm means to catch swapped cohorts before masking."""
    if seeds != [210, 211, 212, 213, 214] or (reference and reference["seeds"] != seeds):
        raise ValueError("Expected the five registered Exp 21 seeds in order")
    arms = e21_analyze.ARMS
    t_mats, b_mats = {}, {}
    for a in arms:
        tr, br = [], []
        for s in seeds:
            with np.load(run_dir / f"{a}_seed{s}" / "heldout_nll.npz", allow_pickle=False) as d:
                tr.append(d["target_nll"].astype(np.float64))
                br.append(d["broad_nll"].astype(np.float64))
        t_mats[a] = np.vstack(tr)
        b_mats[a] = np.vstack(br)
        for split, rows, mask in (("target", t_mats[a], clean_tgt_mask), ("broad", b_mats[a], clean_brd_mask)):
            validate_rows(rows, mask, split)
            if reference is not None:
                expected = reference["arm_summary"][a][f"{split}_nll_per_seed"]
                if not np.allclose(rows.mean(axis=1), expected, rtol=0, atol=1e-10):
                    raise ValueError(f"{a} {split} disagrees with the frozen cohort receipt")

    out = {}
    max_shift = 0.0
    for cid, a, b in e21_analyze.CONTRASTS:
        Dt_all = t_mats[a] - t_mats[b]
        Dt_cln = Dt_all[:, clean_tgt_mask]
        Db_all = b_mats[a] - b_mats[b]
        Db_cln = Db_all[:, clean_brd_mask]
        shift_t = float(Dt_cln.mean() - Dt_all.mean())
        shift_b = float(Db_cln.mean() - Db_all.mean())
        max_shift = max(max_shift, abs(shift_t), abs(shift_b))
        out[cid] = {
            "target_clean_per_seed": Dt_cln.mean(axis=1).tolist(),
            "broad_clean_per_seed": Db_cln.mean(axis=1).tolist(),
            "target_all_per_seed": Dt_all.mean(axis=1).tolist(),
            "broad_all_per_seed": Db_all.mean(axis=1).tolist(),
            "target_all_mean": round(float(Dt_all.mean()), 6),
            "target_clean_mean": round(float(Dt_cln.mean()), 6),
            "target_abs_shift": round(abs(shift_t), 6),
            "target_clean_twoway_ci95": [round(x, 6) for x in e21_analyze.bootstrap_twoway_ci(Dt_cln)],
            "target_clean_paired_t4_ci95": e21_analyze.paired_t_ci(Dt_cln.mean(axis=1)),
            "broad_all_mean": round(float(Db_all.mean()), 6),
            "broad_clean_mean": round(float(Db_cln.mean()), 6),
            "broad_abs_shift": round(abs(shift_b), 6),
            "broad_clean_twoway_ci95": [round(x, 6) for x in e21_analyze.bootstrap_twoway_ci(Db_cln)],
            "broad_clean_paired_t4_ci95": [round(x, 6) for x in e21_analyze.paired_t_ci(Db_cln.mean(axis=1))],
        }
    return {"seeds": seeds, "max_abs_nll_shift": max_shift, "contrasts": out}


def eval_exp22_clean_subset(
    run_dir: Path,
    clean_tgt_mask: np.ndarray,
    clean_brd_mask: np.ndarray,
    clean_bench_masks: dict[str, np.ndarray],
    seeds: list[int],
    *, reference: dict | None = None,
) -> dict:
    if seeds != [310, 311, 312] or (reference and reference["seeds"] != seeds):
        raise ValueError("Expected the three registered Exp 22 seeds in order")
    arms = e22_analyze.ARMS
    nll_mats, pred_mats = {}, {}
    for a in arms:
        tr, br = [], []
        pr = {bn: [] for bn in e22_analyze.ALL_BENCHES}
        for s in seeds:
            cdir = run_dir / f"{a}_seed{s}"
            with np.load(cdir / "heldout_nll.npz", allow_pickle=False) as d:
                tr.append(d["target_nll"].astype(np.float64))
                br.append(d["broad_nll"].astype(np.float64))
            with np.load(cdir / "downstream_preds.npz", allow_pickle=False) as d:
                for bn in e22_analyze.ALL_BENCHES:
                    pr[bn].append(d[bn].astype(np.float64) * 100.0)
        nll_mats[a] = (np.vstack(tr), np.vstack(br))
        pred_mats[a] = {bn: np.vstack(pr[bn]) for bn in e22_analyze.ALL_BENCHES}

        validate_rows(nll_mats[a][0], clean_tgt_mask, "target")
        validate_rows(nll_mats[a][1], clean_brd_mask, "broad")
        for bn, preds in pred_mats[a].items():
            validate_rows(preds, clean_bench_masks[bn], bn)
            if not np.isin(preds, [0., 100.]).all():
                raise ValueError(f"Expected binary correctness for {bn}")

    base_clean = None
    bdir = run_dir / "base_unmodified"
    if (bdir / "heldout_nll.npz").exists() and (bdir / "downstream_preds.npz").exists():
        with np.load(bdir / "heldout_nll.npz", allow_pickle=False) as d:
            bt_all = d["target_nll"].astype(np.float64)
            bb_all = d["broad_nll"].astype(np.float64)
        with np.load(bdir / "downstream_preds.npz", allow_pickle=False) as d:
            for bn in e22_analyze.ALL_BENCHES:
                validate_rows(d[bn][None, :], clean_bench_masks[bn], bn)
                if not np.isin(d[bn], [0, 1]).all():
                    raise ValueError(f"Expected binary base correctness for {bn}")
            bp_all = {bn: float((d[bn].astype(np.float64) * 100.0).mean()) for bn in e22_analyze.ALL_BENCHES}
            bp_cln = {bn: float((d[bn].astype(np.float64)[clean_bench_masks[bn]] * 100.0).mean()) for bn in e22_analyze.ALL_BENCHES}
        validate_rows(bt_all[None, :], clean_tgt_mask, "base target")
        validate_rows(bb_all[None, :], clean_brd_mask, "base broad")
        if reference is not None:
            base_ref = reference["base_unmodified"]
            for split, rows in (("target", bt_all), ("broad", bb_all)):
                if abs(rows.mean() - base_ref[f"{split}_nll_mean"]) > 1e-10:
                    raise ValueError(f"Wrong Exp 22 base {split} cohort")
            if any(abs(bp_all[bn] - base_ref["downstream"][bn]) > 0.000051 for bn in bp_all):
                raise ValueError("Wrong Exp 22 base predictions")
        base_clean = {
            "target_nll_all": round(float(bt_all.mean()), 6),
            "target_nll_clean": round(float(bt_all[clean_tgt_mask].mean()), 6),
            "broad_nll_all": round(float(bb_all.mean()), 6),
            "broad_nll_clean": round(float(bb_all[clean_brd_mask].mean()), 6),
            "bio_macro_pp_all": round(float(np.mean([bp_all[bn] for bn in e22_analyze.BIO_BENCHES])), 4),
            "bio_macro_pp_clean": round(float(np.mean([bp_cln[bn] for bn in e22_analyze.BIO_BENCHES])), 4),
            "gen_macro_pp_all": round(float(np.mean([bp_all[bn] for bn in e22_analyze.GEN_BENCHES])), 4),
            "gen_macro_pp_clean": round(float(np.mean([bp_cln[bn] for bn in e22_analyze.GEN_BENCHES])), 4),
            "per_benchmark_pp_clean": {bn: round(v, 4) for bn, v in bp_cln.items()},
        }

    out = {}
    max_nll_shift = 0.0
    max_pp_shift = 0.0
    for cid, a, b in e22_analyze.CONTRASTS:
        Dt_all = nll_mats[a][0] - nll_mats[b][0]
        Dt_cln = Dt_all[:, clean_tgt_mask]
        Db_all = nll_mats[a][1] - nll_mats[b][1]
        Db_cln = Db_all[:, clean_brd_mask]

        bio_all = [pred_mats[a][bn] - pred_mats[b][bn] for bn in e22_analyze.BIO_BENCHES]
        bio_cln = [(pred_mats[a][bn] - pred_mats[b][bn])[:, clean_bench_masks[bn]] for bn in e22_analyze.BIO_BENCHES]
        gen_all = [pred_mats[a][bn] - pred_mats[b][bn] for bn in e22_analyze.GEN_BENCHES]
        gen_cln = [(pred_mats[a][bn] - pred_mats[b][bn])[:, clean_bench_masks[bn]] for bn in e22_analyze.GEN_BENCHES]

        bm_all_s = np.mean([D.mean(axis=1) for D in bio_all], axis=0)
        bm_cln_s = np.mean([D.mean(axis=1) for D in bio_cln], axis=0)
        gm_all_s = np.mean([D.mean(axis=1) for D in gen_all], axis=0)
        gm_cln_s = np.mean([D.mean(axis=1) for D in gen_cln], axis=0)
        if reference is not None:
            ref = next(row for row in reference["contrasts"] if row["id"] == cid)
            for name, values in (("target_nll", Dt_all.mean(axis=1)), ("broad_nll", Db_all.mean(axis=1)),
                                 ("biomedical_macro_pp", bm_all_s), ("general_macro_pp", gm_all_s)):
                if not np.allclose(values, ref[name]["per_seed"], rtol=0, atol=1e-10):
                    raise ValueError(f"{cid} {name} disagrees with frozen clean seed-311 receipt")

        s_nt = abs(float(Dt_cln.mean() - Dt_all.mean()))
        s_nb = abs(float(Db_cln.mean() - Db_all.mean()))
        s_bm = abs(float(bm_cln_s.mean() - bm_all_s.mean()))
        s_gm = abs(float(gm_cln_s.mean() - gm_all_s.mean()))
        max_nll_shift = max(max_nll_shift, s_nt, s_nb)
        max_pp_shift = max(max_pp_shift, s_bm, s_gm)

        out[cid] = {
            "target_nll_clean_per_seed": Dt_cln.mean(axis=1).tolist(),
            "broad_nll_clean_per_seed": Db_cln.mean(axis=1).tolist(),
            "bio_macro_pp_clean_per_seed": bm_cln_s.tolist(),
            "gen_macro_pp_clean_per_seed": gm_cln_s.tolist(),
            "target_nll_all": round(float(Dt_all.mean()), 6),
            "target_nll_clean": round(float(Dt_cln.mean()), 6),
            "target_nll_abs_shift": round(s_nt, 6),
            "target_nll_clean_paired_t2_ci95": [round(x, 6) for x in e22_analyze.paired_t_ci(Dt_cln.mean(axis=1))],
            "target_nll_clean_twoway_ci95": [round(x, 6) for x in e22_analyze.bootstrap_twoway_ci(Dt_cln)],
            "broad_nll_all": round(float(Db_all.mean()), 6),
            "broad_nll_clean": round(float(Db_cln.mean()), 6),
            "broad_nll_abs_shift": round(s_nb, 6),
            "broad_nll_clean_paired_t2_ci95": [round(x, 6) for x in e22_analyze.paired_t_ci(Db_cln.mean(axis=1))],
            "broad_nll_clean_twoway_ci95": [round(x, 6) for x in e22_analyze.bootstrap_twoway_ci(Db_cln)],
            "bio_macro_pp_all": round(float(bm_all_s.mean()), 4),
            "bio_macro_pp_clean": round(float(bm_cln_s.mean()), 4),
            "bio_macro_pp_abs_shift": round(s_bm, 4),
            "bio_macro_clean_paired_t2_ci95": [round(x, 4) for x in e22_analyze.paired_t_ci(bm_cln_s)],
            "bio_macro_clean_twoway_ci95": [round(x, 4) for x in e22_analyze.bootstrap_macro_twoway_ci(bio_cln)],
            "gen_macro_pp_all": round(float(gm_all_s.mean()), 4),
            "gen_macro_pp_clean": round(float(gm_cln_s.mean()), 4),
            "gen_macro_pp_abs_shift": round(s_gm, 4),
            "gen_macro_clean_paired_t2_ci95": [round(x, 4) for x in e22_analyze.paired_t_ci(gm_cln_s)],
            "gen_macro_clean_twoway_ci95": [round(x, 4) for x in e22_analyze.bootstrap_macro_twoway_ci(gen_cln)],
        }
    return {
        "seeds": seeds,
        "max_abs_nll_shift": max_nll_shift,
        "max_abs_macro_pp_shift": max_pp_shift,
        "base_unmodified_clean": base_clean,
        "contrasts": out,
    }


def audit_verdicts(e21_audit: dict, e22_reanalysis: dict) -> dict:
    cohorts = [e21_audit.get(target, {}).get(key) for target, key, _, _ in COHORTS]
    complete = (all(cohorts) and e22_reanalysis.get("base_unmodified_clean") is not None
                and set(e22_reanalysis.get("contrasts", {})) == {cid for cid, _, _ in e22_analyze.CONTRASTS}
                and all(set(c.get("contrasts", {})) == {cid for cid, _, _ in e21_analyze.CONTRASTS} for c in cohorts))
    passed = (complete
              and all(c["max_abs_nll_shift"] <= 0.0010 for c in cohorts)
              and e22_reanalysis["max_abs_nll_shift"] <= 0.0010
              and e22_reanalysis["max_abs_macro_pp_shift"] <= 0.30
              and all(c["contrasts"]["U3_gzip_vs_dsir"]["target_clean_paired_t4_ci95"][1] >= 0.
                      for c in cohorts))
    return {
        "H24_A_all_4_registered_cohorts_evaluated": complete,
        "H24_A_fullpool_decontam_clean_subset_invariance": passed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp21-pool-dir", type=Path, required=True)
    ap.add_argument("--exp21-legal-runs", type=Path, required=True)
    ap.add_argument("--exp21-legal-sherlock-runs", type=Path, default=None)
    ap.add_argument("--exp21-pubmed-runs", type=Path, default=None)
    ap.add_argument("--exp22-pool-dir", type=Path, required=True)
    ap.add_argument("--exp22-clean-runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    ap.add_argument("--audit-only", action="store_true",
                    help="Run H24-A only. No score files, DSIR computation or ES simulations.")
    ap.add_argument("--sampling-diagnostic", action="store_true",
                    help="Also run the later five-seed nominal sampling comparison, separate from historical outputs.")
    ap.add_argument("--allow-partial", action="store_true",
                    help="Allow omitted Exp 21 cohorts or missing Exp 22 base. Always mark incomplete coverage.")
    args = ap.parse_args()
    if args.audit_only and args.sampling_diagnostic:
        ap.error("--sampling-diagnostic requires C2")
    if args.out.resolve() == (Path(__file__).parent / "results/part_a_c2_scaleup.json").resolve():
        ap.error("Use a new output path to preserve the frozen receipt")
    for _, _, flag, _ in COHORTS:
        path = getattr(args, flag)
        if (path is None and not args.allow_partial) or (path is not None and not path.is_dir()):
            ap.error(f"Missing --{flag.replace('_', '-')} directory")
    if not args.allow_partial and not all(
        (args.exp22_clean_runs / "base_unmodified" / name).is_file()
        for name in ("heldout_nll.npz", "downstream_preds.npz")
    ):
        ap.error("Missing Exp 22 base evaluation")

    from transformers import AutoTokenizer

    t0 = time.time()
    references = {}
    for _, _, flag, receipt in COHORTS:
        run_dir = getattr(args, flag)
        if run_dir is not None:
            references[flag] = json.loads((E21_DIR / "results" / receipt).read_text())
            for a in e21_analyze.ARMS:
                for seed in references[flag]["seeds"]:
                    path = run_dir / f"{a}_seed{seed}" / "heldout_nll.npz"
                    if not path.is_file() or not path.stat().st_size:
                        ap.error(f"Missing or empty Exp 21 input: {path}")
    e22_ref = json.loads((E22_DIR / "results/analysis_clean_seed311.json").read_text())
    for a in e22_analyze.ARMS:
        for seed in e22_ref["seeds"]:
            for name in ("heldout_nll.npz", "downstream_preds.npz"):
                path = args.exp22_clean_runs / f"{a}_seed{seed}" / name
                if not path.is_file() or not path.stat().st_size:
                    ap.error(f"Missing or empty Exp 22 input: {path}")
    for name, count in (("pubmed_tokens", 294420), ("broad_tokens", 198721), ("dev_tokens", 64),
                        ("eval_target", 1024), ("eval_broad", 1913)):
        if np.load(args.exp22_pool_dir / f"{name}.npy", mmap_mode="r").shape != (count, 512):
            ap.error(f"Expected the frozen {count} x 512 Exp 22 {name} array")
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

    # ================= PART A1: Exhaustive 1.5M-chunk Exp 21 Pool Scan =================
    e21_targets = ("pubmed", "legal_patent", "code_qa")
    if np.load(args.exp21_pool_dir / "train_tokens.npy", mmap_mode="r").shape != (1_500_000, 512):
        raise ValueError("Expected the frozen 1.5M x 512 Exp 21 training pool")
    all_e21_holdouts = []
    slices_e21: dict[str, tuple[int, int]] = {}
    cursor = 0
    for t in e21_targets:
        for split in ("dev", "eval_target", "eval_broad"):
            with np.load(args.exp21_pool_dir / f"{t}_{split}.npz", allow_pickle=False) as d:
                blks = d["tokens"]
            expected_rows = {"dev": 64, "eval_target": 1024, "eval_broad": 2048}[split]
            if blks.shape != (expected_rows, 512):
                raise ValueError(f"Expected the frozen {expected_rows} x 512 Exp 21 {t} {split} array")
            all_e21_holdouts.append(blks)
            slices_e21[f"{t}:{split}"] = (cursor, cursor + len(blks))
            cursor += len(blks)
    stacked_e21 = np.concatenate(all_e21_holdouts, axis=0)
    print(f"[Exp24 A1] Scanning {len(stacked_e21):,} Exp 21 holdout blocks against ALL 1,500,000 train chunks...", flush=True)
    e21_ex, e21_gr, _ = scan_holdouts_against_pool(
        stacked_e21, [args.exp21_pool_dir / "train_tokens.npy"], "gpt2", "uint16", workers=args.workers
    )

    e21_audit = {}
    for t in e21_targets:
        with np.load(args.exp21_pool_dir / f"{t}_dev.npz", allow_pickle=False) as d:
            dev_b = d["tokens"]
        with np.load(args.exp21_pool_dir / f"{t}_eval_target.npz", allow_pickle=False) as d:
            et_b = d["tokens"]
        with np.load(args.exp21_pool_dir / f"{t}_eval_broad.npz", allow_pickle=False) as d:
            eb_b = d["tokens"]
        de_et_ex, de_et_gr = check_dev_vs_eval_overlap(dev_b, et_b, gpt2_tok, "uint16")
        de_eb_ex, de_eb_gr = check_dev_vs_eval_overlap(dev_b, eb_b, gpt2_tok, "uint16")

        t_audit_entry = {}
        masks_clean = {}
        for split, n_len, de_ex, de_gr in [
            ("dev", len(dev_b), set(), set()),
            ("eval_target", len(et_b), de_et_ex, de_et_gr),
            ("eval_broad", len(eb_b), de_eb_ex, de_eb_gr),
        ]:
            s0, s1 = slices_e21[f"{t}:{split}"]
            tr_ex = {i - s0 for i in e21_ex if s0 <= i < s1}
            tr_gr = {i - s0 for i in e21_gr if s0 <= i < s1}
            union_bad = tr_ex | tr_gr | de_ex | de_gr
            clean_m = np.ones(n_len, dtype=bool)
            for bi in union_bad:
                clean_m[bi] = False
            masks_clean[split] = clean_m
            t_audit_entry[split] = {
                "total_blocks": n_len,
                "train_exact_overlap_blocks": len(tr_ex),
                "train_13gram_overlap_blocks": len(tr_gr),
                "dev_vs_eval_13gram_overlap_blocks": len(de_ex | de_gr),
                "total_excluded_blocks": len(union_bad),
                "clean_retained_blocks": int(clean_m.sum()),
                "contamination_rate_pct": round(100.0 * len(union_bad) / max(n_len, 1), 4),
                "excluded_block_indices": sorted(int(x) for x in union_bad),
            }
        e21_audit[t] = {"split_counts": t_audit_entry}
        for target, key, flag, _ in COHORTS:
            run_dir = getattr(args, flag)
            if target == t and run_dir is not None:
                e21_audit[t][key] = eval_exp21_clean_subset(
                    run_dir, masks_clean["eval_target"], masks_clean["eval_broad"], [210, 211, 212, 213, 214],
                    reference=references[flag],
                )

    # ================= PART A2: Exhaustive 493,141-chunk Exp 22 Qwen Pool + 5,261 MCQ Scan =================
    print("[Exp24 A2] Loading 5,261 held-out MCQ items & scanning ALL 493,141 + 64 Qwen chunks...", flush=True)
    eval_ds = _load_mod("_e20_eval_ds_24", E20_DIR / "eval_downstream.py")
    benches = eval_ds.load_benchmarks()
    if {k: len(v) for k, v in benches.items()} != {
        "pubmedqa": 1000, "medmcqa": 1000, "mmlu_biomedical": 1089, "arc_challenge": 1172, "hellaswag": 1000
    }:
        raise ValueError("Unexpected benchmark names or sizes")
    mcq_idx = build_strict_mcq_item_index(benches)
    q_dev = np.load(args.exp22_pool_dir / "dev_tokens.npy")
    q_et = np.load(args.exp22_pool_dir / "eval_target.npy")
    q_eb = np.load(args.exp22_pool_dir / "eval_broad.npy")
    q_hold = np.concatenate([q_dev, q_et, q_eb], axis=0)

    q_ex, q_gr, mcq_hits_pool = scan_holdouts_against_pool(
        q_hold,
        [args.exp22_pool_dir / "pubmed_tokens.npy", args.exp22_pool_dir / "broad_tokens.npy"],
        "Qwen/Qwen2.5-0.5B",
        "int32",
        workers=args.workers,
        mcq_index=mcq_idx,
    )
    # Also scan q_dev against mcq_idx and against q_et / q_eb
    mcq_hits_dev: set[tuple[str, int]] = set()
    for r in q_dev:
        mcq_hits_dev.update(scan_text_against_mcq_index(qwen_tok.decode(r.tolist()), mcq_idx))
    mcq_hits_all = mcq_hits_pool | mcq_hits_dev
    q_de_et_ex, q_de_et_gr = check_dev_vs_eval_overlap(q_dev, q_et, qwen_tok, "int32")
    q_de_eb_ex, q_de_eb_gr = check_dev_vs_eval_overlap(q_dev, q_eb, qwen_tok, "int32")

    n_qd, n_qet, n_qeb = len(q_dev), len(q_et), len(q_eb)
    et_bad = {i - n_qd for i in (q_ex | q_gr) if n_qd <= i < n_qd + n_qet} | q_de_et_ex | q_de_et_gr
    eb_bad = {i - (n_qd + n_qet) for i in (q_ex | q_gr) if n_qd + n_qet <= i < n_qd + n_qet + n_qeb} | q_de_eb_ex | q_de_eb_gr
    q_et_mask = np.ones(n_qet, dtype=bool)
    for bi in et_bad:
        q_et_mask[bi] = False
    q_eb_mask = np.ones(n_qeb, dtype=bool)
    for bi in eb_bad:
        q_eb_mask[bi] = False

    clean_bench_masks: dict[str, np.ndarray] = {}
    mcq_overlap_summary: dict[str, dict] = {}
    for bn, items in benches.items():
        m = np.ones(len(items), dtype=bool)
        bad_bn = sorted(idx for (b, idx) in mcq_hits_all if b == bn)
        for idx in bad_bn:
            m[idx] = False
        clean_bench_masks[bn] = m
        mcq_overlap_summary[bn] = {
            "total_items": len(items),
            "overlapped_items": len(bad_bn),
            "clean_retained_items": int(m.sum()),
            "overlap_rate_pct": round(100.0 * len(bad_bn) / max(len(items), 1), 4),
            "excluded_item_indices": bad_bn,
        }

    e22_reanalysis = eval_exp22_clean_subset(
        args.exp22_clean_runs, q_et_mask, q_eb_mask, clean_bench_masks, [310, 311, 312], reference=e22_ref
    )
    e22_audit = {
        "n_pubmed_train_chunks_scanned": int(len(np.load(args.exp22_pool_dir / "pubmed_tokens.npy", mmap_mode="r"))),
        "n_broad_train_chunks_scanned": int(len(np.load(args.exp22_pool_dir / "broad_tokens.npy", mmap_mode="r"))),
        "n_dev_blocks_scanned": n_qd,
        "eval_target": {
            "total_blocks": n_qet,
            "excluded_blocks": len(et_bad),
            "clean_retained_blocks": int(q_et_mask.sum()),
            "contamination_rate_pct": round(100.0 * len(et_bad) / n_qet, 4),
            "excluded_block_indices": sorted(int(x) for x in et_bad),
        },
        "eval_broad": {
            "total_blocks": n_qeb,
            "excluded_blocks": len(eb_bad),
            "clean_retained_blocks": int(q_eb_mask.sum()),
            "contamination_rate_pct": round(100.0 * len(eb_bad) / n_qeb, 4),
            "excluded_block_indices": sorted(int(x) for x in eb_bad),
        },
        "mcq_benchmarks": mcq_overlap_summary,
        "total_mcq_items": sum(len(v) for v in benches.values()),
        "total_mcq_overlapped_items": len(mcq_hits_all),
        "clean_subset_reanalysis_clean_paired_exp22": e22_reanalysis,
    }

    verdicts = audit_verdicts(e21_audit, e22_reanalysis)
    out_doc = {
        "experiment": "24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026",
        "part": "A_only" if args.audit_only else "A_C2_scaleup",
        "prereg_commit": "7d6fe21",
        "verdicts": verdicts,
        "H24_A_exp21_fullpool_audit": e21_audit,
        "H24_A_exp22_fullpool_and_mcq_audit": e22_audit,
    }
    if not args.audit_only:
        part_c2 = run_c2(args, e21_targets)
        out_doc["H24_C2_2x3_dsir_and_es_attribution"] = part_c2
        verdicts["H24_C2_exact_zero_collision_bigram_parity"] = all(
            m["within_target_spearman"] > 0.990 and m["within_target_kendall_tau_b"] > 0.920
            and m["within_target_pearson_r"] > 0.990 and m["within_target_top10_jaccard"] > 0.920
            for m in (part_c2[t]["residual_bigram_collision_131k_vs_exact_alpha0.01"] for t in e21_targets)
        )
    out_doc["elapsed_sec"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n")
    print(f"[Exp24 {out_doc['part']}] Saved {args.out} in {out_doc['elapsed_sec']}s | verdicts={verdicts}", flush=True)


def run_c2(args, e21_targets) -> dict:
    e21_train = _load_mod("_e21_train_24", E21_DIR / "train_exp21.py")
    # ================= PART C2: 2x3 DSIR Hashing (incl. Exact Zero-Collision V^2) x Smoothing Factorial =================
    print("[Exp24 C2] Running 2x3 DSIR Hashing x Smoothing factorial (incl. exact 50,257^2 zero-collision bigrams)...", flush=True)
    train_tokens = np.load(args.exp21_pool_dir / "train_tokens.npy", mmap_mode="r")
    train_domain = np.load(args.exp21_pool_dir / "train_domain.npy")
    pool_manifest = json.loads((args.exp21_pool_dir / "pool_manifest.json").read_text())
    dom_map: dict[str, int] = pool_manifest["domains"]
    target_dom_ids_map = {
        "pubmed": [dom_map["PubMed Abstracts"], dom_map["PubMed Central"]],
        "legal_patent": [dom_map["FreeLaw"], dom_map["USPTO Backgrounds"]],
        "code_qa": [dom_map["Github"], dom_map["StackExchange"]],
    }

    part_c2 = {}
    for t in e21_targets:
        t_c2 = time.time()
        with np.load(args.exp21_pool_dir / f"{t}_dev.npz", allow_pickle=False) as d:
            dev_t = d["tokens"]
        gzip_ref = None
        if (args.exp21_pool_dir / f"{t}_scores.npz").exists():
            with np.load(args.exp21_pool_dir / f"{t}_scores.npz", allow_pickle=False) as sf:
                if "chunk_gzip_max" in sf.files:
                    gzip_ref = sf["chunk_gzip_max"]

        s_10k_a1 = compute_dsir_shared_10k(train_tokens, dev_t, n_buckets=10000, alpha=1.0)
        s_10k_a001 = compute_dsir_shared_10k(train_tokens, dev_t, n_buckets=10000, alpha=0.01)
        s_131k_a1 = compute_dsir_50k_131k(train_tokens, dev_t, vocab_size=50257, bigram_buckets=131072, alpha=1.0)
        s_131k_a001 = compute_dsir_50k_131k(train_tokens, dev_t, vocab_size=50257, bigram_buckets=131072, alpha=0.01)
        exact_dict, exact_meta = compute_dsir_exact_zero_collision(
            train_tokens, dev_t, vocab_size=50257, alphas=(1.0, 0.01)
        )
        s_ex_a1 = exact_dict[1.0]
        s_ex_a001 = exact_dict[0.01]

        in_tgt = np.isin(train_domain, target_dom_ids_map[t])

        def cmp_pair(a: np.ndarray, b: np.ndarray) -> dict:
            # Kendall tau on 1.5M elements: scipy's O(N log N) knight's algorithm handles 300k target subset in ~0.3s!
            at, bt = a[in_tgt], b[in_tgt]
            return {
                "pooled_spearman": round(float(stats.spearmanr(a, b).statistic), 5),
                "within_target_spearman": round(float(stats.spearmanr(at, bt).statistic), 5),
                "within_target_kendall_tau_b": round(float(stats.kendalltau(at, bt).statistic), 5),
                "within_target_pearson_r": round(float(stats.pearsonr(at, bt).statistic), 5),
                "within_target_top10_jaccard": round(top_decile_jaccard(at, bt), 5),
                "within_target_agreement": agreement_metrics(at, bt),
            }

        gz_corrs = {}
        if gzip_ref is not None:
            for nm, arr in [
                ("shared_10k_alpha1.0_exp19", s_10k_a1),
                ("shared_10k_alpha0.01", s_10k_a001),
                ("uni50k_bi131k_alpha1.0", s_131k_a1),
                ("uni50k_bi131k_alpha0.01_exp21", s_131k_a001),
                ("exact_zero_collision_alpha1.0", s_ex_a1),
                ("exact_zero_collision_alpha0.01", s_ex_a001),
            ]:
                gz_corrs[nm] = {
                    "pooled_spearman_vs_gzip": round(float(stats.spearmanr(arr, gzip_ref).statistic), 5),
                    "within_target_spearman_vs_gzip": round(float(stats.spearmanr(arr[in_tgt], gzip_ref[in_tgt]).statistic), 5),
                    "within_target_top10_jaccard_vs_gzip": round(top_decile_jaccard(arr[in_tgt], gzip_ref[in_tgt]), 5),
                }

        # Optional 3-way nominal ES simulation across 5 seeds (210..214) using matched
        # pooled-target and per-subdomain decile definitions under fixed nominal 30% target / 70% broad weights,
        # separating pool size (600k vs 1.5M) from stratification (global vs per-domain stratified), alongside
        # actual observed DoGE target allocations from trained Exp 21 runs.
        nom_w = np.full(10, 0.70 / 8.0, dtype=np.float64)
        for tid in target_dom_ids_map[t]:
            nom_w[tid] = 0.15

        def _eval_es_regime(dom_arr: np.ndarray, sc_arr: np.ndarray, stratified: bool) -> tuple[dict, dict]:
            tgt_m = np.isin(dom_arr, target_dom_ids_map[t])
            q90_p, q10_p = np.quantile(sc_arr[tgt_m], [0.90, 0.10])
            w_glob = np.empty(len(dom_arr), dtype=np.float64)
            for d_i in range(10):
                md = dom_arr == d_i
                ranks = stats.rankdata(sc_arr[md], method="average")
                z = (ranks - 0.5) / md.sum() - 0.5
                tw = np.exp(np.log(4.0) * z)
                tw /= tw.mean()
                w_glob[md] = nom_w[d_i] * tw

            shares, pooled_ratios, subdom_ratios = [], [], []
            tgt_counts = []
            legacy = {}
            for s_es in ([210, 211, 212, 213, 214] if args.sampling_diagnostic else [210]):
                if stratified:
                    chosen_idx, s_diag = e21_train.stratified_sample_without_replacement_es(
                        dom_arr, sc_arr, nom_w, total_k=390592, tilt_ratio=4.0, seed=s_es
                    )
                    sub_r = float(np.mean([s_diag["realized_top_vs_bottom_decile_ratio"][str(tid)] for tid in target_dom_ids_map[t]]))
                else:
                    rng_es = np.random.default_rng(s_es)
                    keys_es = np.log(rng_es.uniform(1e-12, 1.0 - 1e-12, size=len(w_glob))) / np.maximum(w_glob, 1e-15)
                    chosen_idx = np.argpartition(keys_es, -390592)[-390592:]
                    cm_tmp = np.zeros(len(dom_arr), dtype=bool)
                    cm_tmp[chosen_idx] = True
                    sr_list = []
                    for tid in target_dom_ids_map[t]:
                        mt = dom_arr == tid
                        rk = stats.rankdata(sc_arr[mt], method="average")
                        tr_s = float(cm_tmp[mt][rk > 0.9 * mt.sum()].mean())
                        br_s = float(cm_tmp[mt][rk <= 0.1 * mt.sum()].mean())
                        sr_list.append(tr_s / max(br_s, 1e-9))
                    sub_r = float(np.mean(sr_list))

                cm = np.zeros(len(dom_arr), dtype=bool)
                cm[chosen_idx] = True
                n_tgt_sel = int(np.sum(np.isin(dom_arr[chosen_idx], target_dom_ids_map[t])))
                tgt_counts.append(n_tgt_sel)
                shares.append(n_tgt_sel / 390592.0)
                top_r = float(cm[tgt_m & (sc_arr >= q90_p)].mean())
                bot_r = float(cm[tgt_m & (sc_arr <= q10_p)].mean())
                pooled_ratios.append(top_r / max(bot_r, 1e-9))
                subdom_ratios.append(sub_r)
                if s_es == 210:
                    # Match the historical definitions (pooled global, mean of subdomains stratified).
                    legacy = {
                        "realized_target_share": round(shares[0], 4),
                        "realized_target_top_vs_bottom_decile_ratio": round(
                            sub_r if stratified else pooled_ratios[0], 3
                        ),
                    }
                    if stratified:
                        legacy["per_domain_top_vs_bottom_decile_ratio"] = s_diag["realized_top_vs_bottom_decile_ratio"]

            return legacy, {
                "mean_realized_target_chunks": round(float(np.mean(tgt_counts)), 1),
                "realized_target_share": round(float(np.mean(shares)), 5),
                "realized_target_top_vs_bottom_decile_ratio": round(float(np.mean(subdom_ratios)), 3),
                "pooled_target_top_vs_bottom_decile_ratio": round(float(np.mean(pooled_ratios)), 3),
            }

        sub600_idx = np.concatenate([np.where(train_domain == d_i)[0][:60000] for d_i in range(10)])
        legacy_global, es_glob_600k = _eval_es_regime(train_domain[sub600_idx], s_131k_a001[sub600_idx], stratified=False)
        legacy_strat, es_strat_1p5m = _eval_es_regime(train_domain, s_131k_a001, stratified=True)

        if args.sampling_diagnostic:
            _, es_glob_1p5m = _eval_es_regime(train_domain, s_131k_a001, stratified=False)

        obs_doge_share = None
        e21_res_json = E21_DIR / f"results/{t}_analysis.json"
        if e21_res_json.exists():
            rdoc = json.loads(e21_res_json.read_text())
            dc0 = rdoc["mixture_audit"]["doge_chunk_dsir_tilt4x"]["domain_counts_seed0"]
            if rdoc["seeds"][0] != 210 or sum(dc0.values()) != 390592:
                raise ValueError("Unexpected trained seed or domain counts")
            obs_doge_share = round(sum(dc0[str(tid)] for tid in target_dom_ids_map[t]) / sum(dc0.values()), 5)

        part_c2[t] = {
            "exact_bigram_support": exact_meta,
            "residual_bigram_collision_131k_vs_exact_alpha0.01": cmp_pair(s_131k_a001, s_ex_a001),
            "residual_bigram_collision_131k_vs_exact_alpha1.0": cmp_pair(s_131k_a1, s_ex_a1),
            "pure_hashing_effect_10k_vs_exact_at_alpha1.0": cmp_pair(s_10k_a1, s_ex_a1),
            "pure_hashing_effect_10k_vs_exact_at_alpha0.01": cmp_pair(s_10k_a001, s_ex_a001),
            "pure_smoothing_effect_alpha1.0_vs_0.01_at_exact": cmp_pair(s_ex_a1, s_ex_a001),
            "pure_smoothing_effect_alpha1.0_vs_0.01_at_10k": cmp_pair(s_10k_a1, s_10k_a001),
            "joint_exp19_to_exp21_dsir_shift": cmp_pair(s_10k_a1, s_131k_a001),
            "correlations_with_chunk_gzip_max": gz_corrs,
            "es_sampling_saturation_comparison_nominal_30pct_target_4x_tilt": {
                "global_65pct_pool_draw_exp19_regime": legacy_global,
                "stratified_26pct_pool_draw_exp21_regime": legacy_strat,
            },
            "observed_trained_exp21_seed210_doge_target_share": obs_doge_share,
            "elapsed_sec": round(time.time() - t_c2, 2),
        }
        if args.sampling_diagnostic:
            part_c2[t]["exploratory_nominal_30pct_target_4x_tilt"] = {
                "seeds": [210, 211, 212, 213, 214],
                "global_65pct_pool_draw_600k_exp19_regime": es_glob_600k,
                "global_26pct_pool_draw_1p5m_intermediate": es_glob_1p5m,
                "stratified_26pct_pool_draw_1p5m_exp21_regime": es_strat_1p5m,
            }
        print(f"  [Exp24 C2] {t} done in {part_c2[t]['elapsed_sec']}s", flush=True)

    return part_c2


if __name__ == "__main__":
    main()
