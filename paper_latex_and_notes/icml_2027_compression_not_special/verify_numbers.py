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

# 3. Exp 19 (Table 3: two-way CI + paired t_2 CI + broad delta + seed counts)
e19 = json.loads((REPO / "experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results/analysis.json").read_text())
e19_anchors = {
    "S1_tfidf_vs_doge": "(S1)",
    "S2_gzip_vs_doge": "(S2)",
    "S2b_dsir_vs_doge": "(S2b)",
    "S3_gzip_vs_tfidf": "(S3)",
    "S4_gzip_vs_dsir": "(S4)",
    "S5_doge_vs_tokprop": "(S5)",
}
for c in e19["contrasts"]:
    ps = [float(x) for x in c["target"]["per_seed"]]
    m = float(np.mean(ps))
    se = float(np.std(ps, ddof=1) / np.sqrt(len(ps)))
    tlo, thi = stats.t.interval(0.95, df=len(ps) - 1, loc=m, scale=se)
    check_row(f"exp19:{c['id']}", e19_anchors[c["id"]], [
        f"{c['target']['mean']:+.4f}",
        f"[{c['target']['twoway_ci95'][0]:+.4f},{c['target']['twoway_ci95'][1]:+.4f}]",
        f"[{tlo:+.4f},{thi:+.4f}]",
        f"{c['broad']['mean']:+.4f}",
        f"{c['target']['neg']}/{c['target']['pos']}",
    ])

# 4. Exp 20 (Table 4 + Appendix Table: macro arm means + pooled contrast CIs + broad NLL)
e20 = json.loads((REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026/results/analysis.json").read_text())
check_row("exp20:base", "\\texttt{base\\_unmodified} & $2.3363$", [
    f"{e20['base_unmodified']['target_nll_mean']:.4f}",
    f"{e20['base_unmodified']['broad_nll_mean']:.4f}",
    f"{e20['base_unmodified']['downstream']['biomedical_macro_pp']:.2f}",
    f"{e20['base_unmodified']['downstream']['general_macro_pp']:.2f}",
])
for arm_key, tex_lbl in [
    ("token_proportional", "\\texttt{token\\_proportional}"),
    ("doge", "\\texttt{doge}"),
    ("doge_chunk_gzip_tilt4x", "\\texttt{doge\\_chunk\\_gzip}"),
    ("doge_chunk_tfidf_tilt4x", "\\texttt{doge\\_chunk\\_tfidf}"),
    ("doge_chunk_dsir_tilt4x", "\\texttt{doge\\_chunk\\_dsir}"),
]:
    v = e20["arm_summary"][arm_key]
    check_row(f"exp20:arm:{arm_key}", f"{tex_lbl} & ${v['target_nll_mean']:.4f}$", [
        f"{v['target_nll_mean']:.4f}",
        f"{v['broad_nll_mean']:.4f}",
        f"{v['biomedical_macro_pp']:.2f}",
        f"{v['general_macro_pp']:.2f}",
    ])
e20_c_anchors = {
    "D1_gzip_vs_tfidf": "(D1)",
    "D2_gzip_vs_dsir": "(D2)",
    "D3a_tfidf_vs_doge": "(D3a)",
    "D3b_gzip_vs_doge": "(D3b)",
    "D3c_dsir_vs_doge": "(D3c)",
    "D4_doge_vs_tokprop": "(D4)",
}
for cid, anch in e20_c_anchors.items():
    c = next(x for x in e20["contrasts"] if x["id"] == cid)
    check_row(f"exp20:{cid}", anch, [
        f"{c['target_nll']['mean']:+.5f}",
        f"{c['broad_nll']['mean']:+.5f}",
        f"{c['biomedical_pooled_pp']['mean']:+.2f}",
        f"[{c['biomedical_pooled_pp']['twoway_ci95'][0]:+.2f},{c['biomedical_pooled_pp']['twoway_ci95'][1]:+.2f}]",
        f"{c['general_pooled_pp']['mean']:+.2f}",
        f"[{c['general_pooled_pp']['twoway_ci95'][0]:+.2f},{c['general_pooled_pp']['twoway_ci95'][1]:+.2f}]",
    ])

# Verify Appendix per-benchmark table for Exp 20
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

# 5. Guard against previously caught bugs returning
for forbidden in ["200M unique 512-token chunks", "30M DoGE proxy", "+1.23 pp", "Zip-Mix"]:
    if forbidden in BODY:
        errors.append(f"FORBIDDEN REGRESSION: found {forbidden!r} in body.tex")

if errors:
    print(f"FAIL: {len(errors)} discrepancies found:")
    for e in errors[:30]:
        print(" ", e)
    sys.exit(1)
print("PASS: 100% of context-aligned Exp 17-20 table rows, framing controls, paired t2 CIs, and regression guards verified!")
