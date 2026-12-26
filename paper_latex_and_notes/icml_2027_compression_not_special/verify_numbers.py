#!/usr/bin/env python3
"""Automated receipt-to-LaTeX number verifier for the ICML 2027 manuscript.

Checks every reported headline number in body.tex against the frozen JSON receipts
for Experiments 17, 18, 19, and 20. Exits non-zero on any discrepancy.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent
BODY = (PAPER / "body.tex").read_text()

errors: list[str] = []


def check_str(label: str, expected_substring: str) -> None:
    if expected_substring not in BODY:
        errors.append(f"MISSING [{label}]: expected {expected_substring!r} in body.tex")


def fmt4(x: float, signed: bool = True) -> str:
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def fmt5(x: float) -> str:
    return f"{x:.5f}"


# 1. Verify Exp 18
e18 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/mechanistic_analysis.json").read_text())
for t in ["pubmed", "legal_patent", "code_qa"]:
    r = e18["targets"][t]
    check_str(f"exp18:{t}:partial_rho", f"{r['partial_spearman_ncd_vs_cx_given_mi']:.4f}")
    check_str(f"exp18:{t}:huf_frac", f"{1.0 - r['median_lz77_fraction_of_ic']:.4f}")
    check_str(f"exp18:{t}:lz77_frac", f"{r['median_lz77_fraction_of_ic']:.4f}")
    check_str(f"exp18:{t}:doc_chunk_rho", f"{r['within_domain_median_spearman']['chunk_gzip_max']['doc_gzip_max']:.4f}")
check_str("exp18:legal:centroid_ratio", f"{e18['targets']['legal_patent']['subdomain_concentration']['full_pool_bpe_tfidf_centroid']['enrichment_ratio']:.2f}")

# 2. Verify Exp 17 (all 3 targets, M1-M7 + arm means)
for t in ["pubmed", "legal_patent", "code_qa"]:
    e17 = json.loads((REPO / f"experiments/17_matched_granularity_and_baselines_start_25Dec2026/results/{t}_analysis.json").read_text())
    for arm, v in e17["arm_means"].items():
        check_str(f"exp17:{t}:{arm}:tgt", fmt5(v["target_nll_mean"]))
        check_str(f"exp17:{t}:{arm}:brd", fmt5(v["broad_nll_mean"]))
    for c in e17["primary_contrasts"]:
        check_str(f"exp17:{t}:{c['id']}:mean", fmt4(c["target"]["mean"]))
        check_str(f"exp17:{t}:{c['id']}:2w_lo", fmt4(c["target"]["twoway_ci95"][0]))
        check_str(f"exp17:{t}:{c['id']}:2w_hi", fmt4(c["target"]["twoway_ci95"][1]))

# 3. Verify Exp 19
e19 = json.loads((REPO / "experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results/analysis.json").read_text())
for c in e19["contrasts"]:
    check_str(f"exp19:{c['id']}:tgt", fmt4(c["target"]["mean"]))
    check_str(f"exp19:{c['id']}:brd", fmt4(c["broad"]["mean"]))
    check_str(f"exp19:{c['id']}:2w_lo", fmt4(c["target"]["twoway_ci95"][0]))
    check_str(f"exp19:{c['id']}:2w_hi", fmt4(c["target"]["twoway_ci95"][1]))

# 4. Verify Exp 20
e20 = json.loads((REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026/results/analysis.json").read_text())
check_str("exp20:base:tgt", f"{e20['base_unmodified']['target_nll_mean']:.4f}")
check_str("exp20:base:bio", f"{e20['base_unmodified']['downstream']['biomedical_macro_pp']:.2f}")
for a, v in e20["arm_summary"].items():
    check_str(f"exp20:{a}:tgt", f"{v['target_nll_mean']:.4f}")
    check_str(f"exp20:{a}:bio", f"{v['biomedical_macro_pp']:.2f}")
    check_str(f"exp20:{a}:gen", f"{v['general_macro_pp']:.2f}")
for cid in ["D1_gzip_vs_tfidf", "D2_gzip_vs_dsir", "D3b_gzip_vs_doge", "D4_doge_vs_tokprop"]:
    c = next(x for x in e20["contrasts"] if x["id"] == cid)
    check_str(f"exp20:{cid}:tgt_nll", f"{c['target_nll']['mean']:+.5f}")
    check_str(f"exp20:{cid}:bio_pp", f"{c['biomedical_pooled_pp']['mean']:+.2f}")
    check_str(f"exp20:{cid}:bio_lo", f"{c['biomedical_pooled_pp']['twoway_ci95'][0]:+.2f}")
    check_str(f"exp20:{cid}:bio_hi", f"{c['biomedical_pooled_pp']['twoway_ci95'][1]:+.2f}")

if errors:
    print(f"FAIL: {len(errors)} discrepancies found:")
    for e in errors[:25]:
        print(" ", e)
    sys.exit(1)
print("PASS: 100% of audited Exp 17-20 numbers in body.tex match frozen JSON receipts!")
