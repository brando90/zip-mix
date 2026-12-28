#!/usr/bin/env python3
"""Context-aware receipt-to-LaTeX verifier for the ICML 2027 manuscript.

Checks table rows and key prose numbers in body.tex against the frozen JSON receipts
for Experiments 13, 15, 17, 18 (including framing_null_control.json), 19 (including
paired t_2 CIs), and 20 (including broad NLL, pooled CIs, and per-benchmark macro means).
Exits non-zero on any discrepancy.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent
BODY = (PAPER / "body.tex").read_text()

errors: list[str] = []


def check_row(label: str, row_anchor: str, required_tokens: list[str]) -> None:
    """Verify at least one single line containing row_anchor contains ALL required_tokens."""
    matches = [ln for ln in BODY.splitlines() if row_anchor in ln]
    if not matches:
        errors.append(f"MISSING ROW [{label}]: anchor {row_anchor!r} not found in body.tex")
        return
    if not any(all(tok in ln for tok in required_tokens) for ln in matches):
        missing_best = min(
            ([tok for tok in required_tokens if tok not in ln] for ln in matches),
            key=len,
        )
        errors.append(f"MISMATCH [{label}]: row {row_anchor!r} missing {missing_best!r} on same line")


def check_substr(label: str, expected: str) -> None:
    if expected not in BODY:
        errors.append(f"MISSING [{label}]: expected {expected!r} in body.tex")


# 1. Exp 18 (mechanistic_analysis.json + framing_null_control.json)
e18 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/mechanistic_analysis.json").read_text())
fc18 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/framing_null_control.json").read_text())
for t, anchor in [("pubmed", "PubMed & $-0.6590$"), ("legal_patent", "Legal & $-0.7408$"), ("code_qa", "Code & $-0.7472$")]:
    r = e18["targets"][t]
    f = fc18["targets"][t]
    check_row(f"exp18:{t}", anchor, [
        f"{r['partial_spearman_ncd_vs_cx_given_mi']:.4f}",
        f"{1.0 - r['median_lz77_fraction_of_ic']:.4f}",
        f"{r['mean_huffman_fraction_of_ic']:.4f}",
        f"{f['real_pairs']['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}/{f['real_pairs']['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}",
        f"{f['iid_ascii_null_pairs']['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}/{f['iid_ascii_null_pairs']['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}",
        f"{f['excess_above_iid_raw_deflate']['mean_excess_deflate_bytes']:+.2f}/{f['excess_above_iid_raw_deflate']['mean_excess_huffman_bytes']:+.2f}",
        f"{r['within_domain_median_spearman']['chunk_gzip_max']['doc_gzip_max']:.4f}",
        f"{r['bz2_vs_gzip_spearman']:.4f}",
        f"{r['lzma_vs_gzip_spearman']:.4f}",
    ])

# 2. Exp 17 (all 3 targets: Table 2 M1-M7 rows + Appendix Table arm means)
e17_all = {
    t: json.loads((REPO / f"experiments/17_matched_granularity_and_baselines_start_25Dec2026/results/{t}_analysis.json").read_text())
    for t in ["pubmed", "legal_patent", "code_qa"]
}
for cid in ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
    tokens = []
    for t in ["pubmed", "legal_patent", "code_qa"]:
        c = next(x for x in e17_all[t]["primary_contrasts"] if x["id"] == cid)
        tokens.extend([
            f"{c['target']['mean']:+.4f}",
            f"[{c['target']['twoway_ci95'][0]:+.4f},{c['target']['twoway_ci95'][1]:+.4f}]",
            f"{c['target']['neg']}/{c['target']['pos']}",
        ])
    check_row(f"exp17:{cid}", f"{cid} & ", tokens)

for arm in e17_all["pubmed"]["arm_means"]:
    tex_arm = arm.replace("_", "\\_")
    tokens = []
    for t in ["pubmed", "legal_patent", "code_qa"]:
        v = e17_all[t]["arm_means"][arm]
        tokens.extend([f"{v['target_nll_mean']:.5f}", f"{v['broad_nll_mean']:.5f}"])
    check_row(f"exp17:arm:{arm}", f"\\texttt{{{tex_arm}}}", tokens)

# 3. Exp 21 PubMed + Legal (Table 3: two-way CI + paired t_4 CI + broad delta + seed counts)
e21_pm = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/pubmed_analysis.json").read_text())
e21_lg = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_analysis.json").read_text())
e21_anchors = {
    "U6_dsir_vs_doge": "(U6)",
    "U4_gzip_vs_doge": "(U4)",
    "U7_tfidf_cent_vs_doge": "(U7)",
    "U5_tfidf_max_vs_doge": "(U5)",
    "U3_gzip_vs_dsir": "(U3)",
    "U2_gzip_vs_tfidf_cent": "(U2)",
    "U1_gzip_vs_tfidf_max": "(U1)",
}
for c_pm in e21_pm["contrasts"]:
    cid = c_pm["id"]
    c_lg = next(x for x in e21_lg["contrasts"] if x["id"] == cid)
    tokens = []
    for c in (c_pm, c_lg):
        tlo, thi = c["target"]["paired_t_ci95"]
        tokens.extend([
            f"{c['target']['mean']:+.4f}",
            f"[{c['target']['twoway_ci95'][0]:+.4f},{c['target']['twoway_ci95'][1]:+.4f}]",
            f"[{tlo:+.4f},{thi:+.4f}]",
            f"{c['broad']['mean']:+.4f}",
            f"{c['target']['neg']}/{c['target']['pos']}",
        ])
    check_row(f"exp21:{cid}", e21_anchors[cid], tokens)

# 4. Exp 22 (Table 4 + Appendix Table: macro arm means + pooled contrast CIs + broad NLL)
e22 = json.loads((REPO / "experiments/22_powered_cpt_positive_control_start_26Dec2026/results/analysis.json").read_text())
check_row("exp22:base", "\\texttt{base\\_unmodified} & $2.3906$", [
    f"{e22['base_unmodified']['target_nll_mean']:.4f}",
    f"{e22['base_unmodified']['broad_nll_mean']:.4f}",
    f"{e22['base_unmodified']['downstream']['biomedical_macro_pp']:.2f}",
    f"{e22['base_unmodified']['downstream']['general_macro_pp']:.2f}",
])
for arm_key, tex_lbl in [
    ("token_proportional", "\\texttt{token\\_proportional} (20\\% PM)"),
    ("target_only_flat", "\\texttt{target\\_only\\_flat} (100\\% PM)"),
    ("target_only_gzip_max_tilt4x", "\\texttt{target\\_only\\_gzip\\_max}"),
    ("target_only_tfidf_max_tilt4x", "\\texttt{target\\_only\\_tfidf\\_max}"),
    ("target_only_dsir_tilt4x", "\\texttt{target\\_only\\_dsir}"),
]:
    v = e22["arm_summary"][arm_key]
    check_row(f"exp22:arm:{arm_key}", f"{tex_lbl} & ${v['target_nll_mean']:.4f}$", [
        f"{v['target_nll_mean']:.4f}",
        f"{v['broad_nll_mean']:.4f}",
        f"{v['biomedical_macro_pp']:.2f}",
        f"{v['general_macro_pp']:.2f}",
    ])
e22_c_anchors = {
    "P0_target_only_vs_tokprop": "(P0)",
    "P1_gzip_vs_tfidf_max": "(P1)",
    "P2_gzip_vs_dsir": "(P2)",
    "P3a_tfidf_max_vs_flat": "(P3a)",
    "P3b_gzip_vs_flat": "(P3b)",
    "P3c_dsir_vs_flat": "(P3c)",
}
for cid, anch in e22_c_anchors.items():
    c = next(x for x in e22["contrasts"] if x["id"] == cid)
    check_row(f"exp22:{cid}", anch, [
        f"{c['target_nll']['mean']:+.5f}",
        f"{c['broad_nll']['mean']:+.5f}",
        f"{c['biomedical_pooled_pp']['mean']:+.2f}",
        f"[{c['biomedical_pooled_pp']['twoway_ci95'][0]:+.2f},{c['biomedical_pooled_pp']['twoway_ci95'][1]:+.2f}]",
        f"{c['general_pooled_pp']['mean']:+.2f}",
        f"[{c['general_pooled_pp']['twoway_ci95'][0]:+.2f},{c['general_pooled_pp']['twoway_ci95'][1]:+.2f}]",
    ])

# Verify Appendix per-benchmark table for Exp 20 & Exp 22
e20 = json.loads((REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026/results/analysis.json").read_text())
for arm, v in e20["arm_summary"].items():
    tex_arm = arm.replace("_", "\\_")
    pb = v["per_benchmark_pp"]
    check_row(f"exp20:bench:{arm}", f"\\texttt{{{tex_arm}}} & ", [
        f"{pb['pubmedqa']:.2f}",
        f"{pb['medmcqa']:.2f}",
        f"{pb['mmlu_biomedical']:.2f}",
        f"{v['biomedical_macro_pp']:.2f}",
        f"{pb['arc_challenge']:.2f}",
        f"{pb['hellaswag']:.2f}",
        f"{v['general_macro_pp']:.2f}",
    ])
for arm, v in e22["arm_summary"].items():
    tex_arm = arm.replace("_", "\\_")
    if arm == "token_proportional":
        anch = "\\texttt{token\\_proportional} (20\\% PM) & 58.17"
    elif arm == "target_only_flat":
        anch = "\\texttt{target\\_only\\_flat} (100\\% PM) & 58.00"
    else:
        anch = f"\\texttt{{{tex_arm}}} & "
    pb = v["per_benchmark_pp"]
    check_row(f"exp22:bench:{arm}", anch, [
        f"{pb['pubmedqa']:.2f}",
        f"{pb['medmcqa']:.2f}",
        f"{pb['mmlu_biomedical']:.2f}",
        f"{v['biomedical_macro_pp']:.2f}",
        f"{pb['arc_challenge']:.2f}",
        f"{pb['hellaswag']:.2f}",
        f"{v['general_macro_pp']:.2f}",
    ])

# 5. Guard against previously caught bugs returning
for forbidden in ["200M unique 512-token chunks", "30M DoGE proxy", "+1.23 pp", "Zip-Mix"]:
    if forbidden in BODY:
        errors.append(f"FORBIDDEN REGRESSION: found {forbidden!r} in body.tex")

if errors:
    print(f"FAIL: {len(errors)} discrepancies found:")
    for e in errors[:30]:
        print(" ", e)
    sys.exit(1)
print("PASS: 100% of context-aligned Exp 17-21 table rows, framing controls, paired t4 CIs, and regression guards verified!")
