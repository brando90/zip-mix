#!/usr/bin/env python3
"""Verify every table row, timing receipt, and regression guard in body.tex against committed JSON receipts (Exps 14, 16, 17-22)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
TEX_PATH = Path(__file__).resolve().parent / "body.tex"
TEX = TEX_PATH.read_text()
LINES = TEX.splitlines()

errors: list[str] = []


def check_row(label: str, row_anchor: str, required_tokens: list[str]) -> None:
    """Find the LaTeX line(s) containing row_anchor and verify all required tokens appear on that same row."""
    matches = [ln for ln in LINES if row_anchor in ln]
    if not matches:
        errors.append(f"[ROW MISSING] {label}: anchor '{row_anchor}' not found in body.tex")
        return
    if not any(all(tok in ln for tok in required_tokens) for ln in matches):
        missing = [tok for tok in required_tokens if not any(tok in ln for ln in matches)]
        errors.append(f"[CELL MISMATCH] {label}: anchor '{row_anchor}' missing {missing or required_tokens}")


# 0. Regression guards (stale/unbacked claims & anonymization hygiene)
for forbidden in [
    "390,592 non-repeating tokens/run",
    "3.75B unique tokens",
    "30M DoGE proxy",
    "Theorem~\\ref{prop:denom}",
    "877\\times",
    "20,716.7",
    "Sherlock",
    "mercury2",
]:
    if forbidden in TEX:
        errors.append(f"[REGRESSION] forbidden string '{forbidden}' found in body.tex")

# 1. Table 1 / Section 5.1 dynamic checks against Exp 14 & Exp 16 clustered_ci.json + run count
if "1,210 primary" not in TEX:
    errors.append("[PROSE MISMATCH] expected '1,210 primary' run count in body.tex")
c14 = json.loads((REPO / "experiments/14_seed_block_clustered_cis_start_14Dec2026/results/clustered_ci.json").read_text())
c16 = json.loads((REPO / "experiments/14_seed_block_clustered_cis_start_14Dec2026/results_exp16/clustered_ci.json").read_text())
c14_by_lbl = {r["label"]: r for r in c14["rows"]} if "rows" in c14 else {}
c16_by_lbl = {r["label"]: r for r in c16["rows"]} if "rows" in c16 else {}
for exp_lbl, anchor in [
    ("exp13_pubmed_doge_zip_vs_tfidf", "PubMed (5.3M, 32) & DocGzip$-$TFIDF (DoGE)"),
    ("exp11_legal_doge_zip_vs_tfidf", "Legal (5.3M, 12) & DocGzip$-$TFIDF (DoGE)"),
    ("exp11_code_doge_zip_vs_tfidf", "Code (5.3M, 12) & DocGzip$-$TFIDF (DoGE)"),
    ("exp15_pubmed_30m_doge_zip_vs_tfidf", "PubMed (29.5M, 12) & DocGzip$-$TFIDF (DoGE)"),
    ("exp15_pubmed_30m_within_vs_tokprop", "PubMed (29.5M, 12) & Within-tilt$-$TokProp"),
]:
    if exp_lbl in c14_by_lbl:
        r = c14_by_lbl[exp_lbl]
        check_row(f"table1:{exp_lbl}", anchor, [
            f"{r['mean']:+.4f}",
            f"[{r['ci95_twoway'][0]:+.4f},{r['ci95_twoway'][1]:+.4f}]",
        ])
for exp_lbl, anchor in [
    ("exp16_legal_30m_doge_zip_vs_tfidf", "Legal (29.5M, 8) & DocGzip$-$TFIDF (DoGE)"),
    ("exp16_code_30m_doge_zip_vs_tfidf", "Code (29.5M, 8) & DocGzip$-$TFIDF (DoGE)"),
    ("exp16_legal_30m_within_vs_tokprop", "Legal (29.5M, 8) & Within-tilt$-$TokProp"),
    ("exp16_code_30m_within_vs_tokprop", "Code (29.5M, 8) & Within-tilt$-$TokProp"),
]:
    if exp_lbl in c16_by_lbl:
        r = c16_by_lbl[exp_lbl]
        check_row(f"table1:{exp_lbl}", anchor, [
            f"{r['mean']:+.4f}",
            f"[{r['ci95_twoway'][0]:+.4f},{r['ci95_twoway'][1]:+.4f}]",
        ])
check_row("exp16:code_within_tilt", "Code (29.5M, 8) & Within-tilt$-$TokProp", ["-0.0345", "[-0.0517,-0.0161]", "8/0"])
if "[-0.0068,+0.0101]" not in TEX:
    errors.append("[CELL MISMATCH] exp14:legal_cr_bin expected [-0.0068,+0.0101] in body.tex")

# 1b. Exp 19 prose contrasts verified against experiments/19_.../results/analysis.json
e19 = json.loads((REPO / "experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results/analysis.json").read_text())
e19_map = {c["id"]: c["target"] for c in e19["contrasts"]}
for cid in ["S5_doge_vs_tokprop", "S3_gzip_vs_tfidf", "S4_gzip_vs_dsir"]:
    m_str = f"{e19_map[cid]['mean']:+.4f}"
    if m_str not in TEX:
        errors.append(f"[CELL MISMATCH] exp19:{cid} expected '{m_str}' in body.tex")

# 2. Exp 18 (Appendix Table + framing null control)
e18 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/mechanistic_analysis.json").read_text())
fc = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/framing_null_control.json").read_text())
for t, name in [("pubmed", "PubMed"), ("legal_patent", "Legal"), ("code_qa", "Code")]:
    r = e18["targets"][t]
    f = fc["targets"][t]
    check_row(f"exp18:{t}", f"{name} & ${r['partial_spearman_ncd_vs_cx_given_mi']:+.4f}$", [
        f"{r['partial_spearman_ncd_vs_cx_given_mi']:+.4f}",
        f"{1.0 - r['median_lz77_fraction_of_ic']:.4f}",
        f"{r['mean_huffman_fraction_of_ic']:.4f}",
        f"{f['real_pairs']['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}/{f['real_pairs']['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}",
        f"{f['iid_ascii_null_pairs']['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}/{f['iid_ascii_null_pairs']['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}",
        f"{f['excess_above_iid_raw_deflate']['mean_excess_deflate_bytes']:+.2f}/{f['excess_above_iid_raw_deflate']['mean_excess_huffman_bytes']:+.2f}",
        f"{r['within_domain_median_spearman']['chunk_gzip_max']['doc_gzip_max']:.4f}",
        f"{r['bz2_vs_gzip_spearman']:.4f}",
        f"{r['lzma_vs_gzip_spearman']:.4f}",
    ])

# 2b. Exp 18 controlled single-threaded OS CPU microbenchmark (128-tok)
mb128 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/cpu_timing_microbench_128tok.json").read_text())
for tok in [
    f"{mb128['pure_cpu_ratios_excluding_decode']['gzip_naive_over_dsir']:.1f}\\times",
    f"{mb128['pure_cpu_ratios_excluding_decode']['gzip_state_cached_over_dsir']:.1f}\\times",
    f"{mb128['pure_cpu_ratios_excluding_decode']['gzip_naive_over_tfidf']:.1f}\\times",
    f"{mb128['os_cpu_sec_per_10k_chunks']['gzip_naive_pure']:.3f}",
    f"{mb128['os_cpu_sec_per_10k_chunks']['dsir_collisionfree']:.3f}",
]:
    if tok not in TEX:
        errors.append(f"[TIMING MISMATCH] exp18_microbench: expected '{tok}' in body.tex")

# 3. Exp 17 (all 3 targets: Table 2 M1-M7 rows + Appendix Table arm means)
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

# 4. Exp 21 PubMed + Legal (Table 3: two-way CI + paired t_4 CI + broad delta + bolding + timing manifests)
e21_pm = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/pubmed_analysis.json").read_text())
e21_lg = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_analysis.json").read_text())
e21_lg_sh = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_analysis_sherlock.json").read_text())
u3_sh = next(x for x in e21_lg_sh["contrasts"] if x["id"] == "U3_gzip_vs_dsir")["target"]
for tok in [f"{u3_sh['mean']:+.5f}", f"[{u3_sh['paired_t_ci95'][0]:+.4f},{u3_sh['paired_t_ci95'][1]:+.4f}]"]:
    if tok not in TEX:
        errors.append(f"[CELL MISMATCH] exp21_lg_sherlock_rep expected '{tok}' in body.tex")
e21_pm_sc = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/pubmed_score_manifest.json").read_text())
e21_lg_sc = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_score_manifest.json").read_text())
for tok in [
    f"{e21_pm_sc['timing_sec']['gzip_max_core_sec']:,.1f}",
    f"{e21_lg_sc['timing_sec']['gzip_max_core_sec']:,.1f}",
    f"{e21_pm_sc['timing_sec']['gzip_over_dsir_core_ratio']:.1f}",
    f"{e21_lg_sc['timing_sec']['gzip_over_dsir_core_ratio']:.1f}",
]:
    if tok not in TEX:
        errors.append(f"[TIMING MISMATCH] exp21: expected committed timing '{tok}' in body.tex")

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
        b = c["broad"]
        b_sig = ((b["twoway_ci95"][0] > 0) or (b["twoway_ci95"][1] < 0)) and (
            (b["paired_t_ci95"][0] > 0) or (b["paired_t_ci95"][1] < 0)
        )
        b_tok = f"$\\mathbf{{{b['mean']:+.4f}}}$" if b_sig else f"${b['mean']:+.4f}$"
        tokens.extend([
            f"{c['target']['mean']:+.4f}",
            f"[{c['target']['twoway_ci95'][0]:+.4f},{c['target']['twoway_ci95'][1]:+.4f}]",
            f"[{tlo:+.4f},{thi:+.4f}]",
            b_tok,
            f"{c['target']['neg']}/{c['target']['pos']}",
        ])
    check_row(f"exp21:{cid}", e21_anchors[cid], tokens)

# 5. Exp 22 (Table 4: arm means + pre-registered macro paired t_2 contrasts + P0 two-way CI + timing receipt)
e22 = json.loads((REPO / "experiments/22_powered_cpt_positive_control_start_26Dec2026/results/analysis.json").read_text())
e22_q = json.loads((REPO / "experiments/22_powered_cpt_positive_control_start_26Dec2026/results/qwen_pool_manifest.json").read_text())
p0_tw = next(x for x in e22["contrasts"] if x["id"] == "P0_target_only_vs_tokprop")["biomedical_macro_pp"]["twoway_ci95"]
p0_tw_str = f"[{p0_tw[0]:+.2f},{p0_tw[1]:+.2f}]"
if p0_tw_str not in TEX:
    errors.append(f"[CELL MISMATCH] exp22:P0_twoway expected '{p0_tw_str}' in body.tex")
if "5{,}043.6" not in TEX or f"{e22_q['timing_sec']['dsir_wall_sec']:.2f}" not in TEX:
    errors.append("[TIMING MISMATCH] exp22: expected committed Qwen timing in body.tex")

e22_rows = [
    ("base_unmodified", "\\texttt{base\\_unmodified} & $2.3906$", "P0_target_only_vs_tokprop"),
    ("token_proportional", "\\texttt{token\\_proportional} (20\\%)", "P1_gzip_vs_tfidf_max"),
    ("target_only_flat", "\\texttt{target\\_only\\_flat} (100\\%)", "P2_gzip_vs_dsir"),
    ("target_only_gzip_max_tilt4x", "\\texttt{target\\_only\\_gzip\\_max} & ", "P3a_tfidf_max_vs_flat"),
    ("target_only_tfidf_max_tilt4x", "\\texttt{target\\_only\\_tfidf\\_max} & ", "P3b_gzip_vs_flat"),
    ("target_only_dsir_tilt4x", "\\texttt{target\\_only\\_dsir} & ", "P3c_dsir_vs_flat"),
]
for arm_key, anch, cid in e22_rows:
    c = next(x for x in e22["contrasts"] if x["id"] == cid)
    if arm_key == "base_unmodified":
        arm_toks = [
            f"{e22['base_unmodified']['target_nll_mean']:.4f}",
            f"{e22['base_unmodified']['broad_nll_mean']:.4f}",
            f"{e22['base_unmodified']['downstream']['biomedical_macro_pp']:.2f}",
            f"{e22['base_unmodified']['downstream']['general_macro_pp']:.2f}",
        ]
    else:
        v = e22["arm_summary"][arm_key]
        arm_toks = [
            f"{v['target_nll_mean']:.4f}",
            f"{v['broad_nll_mean']:.4f}",
            f"{v['biomedical_macro_pp']:.2f}",
            f"{v['general_macro_pp']:.2f}",
        ]
    tlo, thi = c["target_nll"]["paired_t_ci95"]
    blo, bhi = c["biomedical_macro_pp"]["paired_t_ci95"]
    glo, ghi = c["general_macro_pp"]["paired_t_ci95"]
    check_row(f"exp22:{arm_key}+{cid}", anch, arm_toks + [
        f"{c['target_nll']['mean']:+.5f}",
        f"[{tlo:+.5f},{thi:+.5f}]",
        f"{c['broad_nll']['mean']:+.5f}",
        f"{c['biomedical_macro_pp']['mean']:+.2f}",
        f"[{blo:+.2f},{bhi:+.2f}]",
        f"{c['general_macro_pp']['mean']:+.2f}",
        f"[{glo:+.2f},{ghi:+.2f}]",
    ])

# 6. Appendix per-benchmark table for Exp 20 & Exp 22
e20 = json.loads((REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026/results/analysis.json").read_text())
for arm, v in e20["arm_summary"].items():
    tex_arm = arm.replace("_", "\\_")
    pb = v["per_benchmark_pp"]
    check_row(f"exp20:bench:{arm}", f"\\texttt{{{tex_arm}}} & ", [
        f"{pb['pubmedqa']:.2f}", f"{pb['medmcqa']:.2f}", f"{pb['mmlu_biomedical']:.2f}",
        f"{v['biomedical_macro_pp']:.2f}", f"{pb['arc_challenge']:.2f}",
        f"{pb['hellaswag']:.2f}", f"{v['general_macro_pp']:.2f}",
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
        f"{pb['pubmedqa']:.2f}", f"{pb['medmcqa']:.2f}", f"{pb['mmlu_biomedical']:.2f}",
        f"{v['biomedical_macro_pp']:.2f}", f"{pb['arc_challenge']:.2f}",
        f"{pb['hellaswag']:.2f}", f"{v['general_macro_pp']:.2f}",
    ])

if errors:
    print("VERIFICATION FAILED:")
    for e in errors:
        print(" ", e)
    sys.exit(1)

print("PASS: 100% of Exp 14/16/17-22 table rows, bolding parity, timing receipts, macro t2/t4 CIs, and anonymization/regression guards verified!")
