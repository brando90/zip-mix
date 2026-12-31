#!/usr/bin/env python3
"""Verify receipt-backed table rows, contrasts, timing data and PDF constraints in body.tex against committed JSON/CSV receipts (Exps 10-25)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEX_PATH = HERE / "body.tex"


def verify_tex(tex: str, *, check_pdfs: bool = True, require_part_a_c2: bool = True) -> list[str]:
    lines = tex.splitlines()
    errors: list[str] = []

    def check_row(label: str, row_anchor: str, required_tokens: list[str]) -> None:
        matches = [ln for ln in lines if row_anchor in ln]
        if not matches:
            errors.append(f"[ROW MISSING] {label}: anchor '{row_anchor}' not found in body.tex")
            return
        if not any(all(tok in ln for tok in required_tokens) for ln in matches):
            missing = [tok for tok in required_tokens if not any(tok in ln for ln in matches)]
            errors.append(f"[CELL MISMATCH] {label}: anchor '{row_anchor}' missing {missing or required_tokens}")

    def check_token(label: str, tok: str, min_count: int = 1) -> None:
        cnt = tex.count(tok)
        if cnt < min_count:
            errors.append(f"[TOKEN MISMATCH] {label}: expected '{tok}' at least {min_count}x in body.tex (found {cnt}x)")

    # 0. Regression guards (stale claims, pre-clean-Seed-311 numbers, & double-blind leaks)
    for forbidden in [
        "390,592 non-repeating tokens/run",
        "3.75B unique tokens",
        "30M DoGE proxy",
        "Theorem~\\ref{prop:denom}",
        "877\\times",
        "20,716.7",
        "-0.02992",
        "[-1.28,+0.35]",
        "5.27.1",
        "Sherlock",
        "mercury1",
        "mercury2",
        "skampere",
        "Stanford University",
    ]:
        if forbidden in tex:
            errors.append(f"[REGRESSION] forbidden string '{forbidden}' found in body.tex")

    # 1. Table 1 (Exps 09, 11, 13, 14, 15, 16) — assert every lookup succeeds (no silent skip!)
    check_token("run_count:primary", "1,210 primary")
    c14 = json.loads((REPO / "experiments/14_seed_block_clustered_cis_start_14Dec2026/results/clustered_ci.json").read_text())
    c13 = json.loads((REPO / "experiments/14_seed_block_clustered_cis_start_14Dec2026/results_exp13/clustered_ci.json").read_text())
    c15 = json.loads((REPO / "experiments/14_seed_block_clustered_cis_start_14Dec2026/results_exp15/clustered_ci.json").read_text())
    c16 = json.loads((REPO / "experiments/14_seed_block_clustered_cis_start_14Dec2026/results_exp16/clustered_ci.json").read_text())
    twoway_map: dict[tuple[str, str, str], dict] = {}
    for lst in (c14, c13, c15, c16):
        for r in lst:
            if r["split"] == "fresh_target":
                twoway_map[(r["set"], r["a"], r["b"])] = r

    a11 = json.loads((REPO / "experiments/11_second_targets_replication_start_13Dec2026/results/measured/analysis.json").read_text())
    a13 = json.loads((REPO / "experiments/13_pubmed_doge_tfidf_fill_in_start_14Dec2026/results/measured/analysis.json").read_text())
    a15 = json.loads((REPO / "experiments/15_capacity_check_30m_pubmed_start_14Dec2026/results/measured/analysis.json").read_text())
    a16_lg = json.loads((REPO / "experiments/16_capacity_check_30m_legal_code_start_14Dec2026/results/measured/legal_patent/analysis.json").read_text())
    a16_cd = json.loads((REPO / "experiments/16_capacity_check_30m_legal_code_start_14Dec2026/results/measured/code_qa/analysis.json").read_text())

    def _find_prim(doc: dict, a: str, b: str) -> tuple[int, int]:
        c = next(x for x in doc["primary"] if x["a"] == a and x["b"] == b and x["split"] == "fresh_target")
        return int(c["neg"]), int(c["pos"])

    seed_signs = {
        ("pubmed_exp13", "doge_tilt4x", "doge_tfidf_tilt4x"): (int(a13["primary"]["neg"]), int(a13["primary"]["pos"])),
        ("legal_exp11", "doge_tilt4x", "doge_tfidf_tilt4x"): (int(a11["legal_patent"]["G3"]["neg"]), int(a11["legal_patent"]["G3"]["pos"])),
        ("code_exp11", "doge_tilt4x", "doge_tfidf_tilt4x"): (int(a11["code_qa"]["G3"]["neg"]), int(a11["code_qa"]["G3"]["pos"])),
        ("pubmed_exp15", "doge_tilt4x", "doge_tfidf_tilt4x"): _find_prim(a15, "doge_tilt4x", "doge_tfidf_tilt4x"),
        ("legal_exp16", "doge_tilt4x", "doge_tfidf_tilt4x"): _find_prim(a16_lg, "doge_tilt4x", "doge_tfidf_tilt4x"),
        ("code_exp16", "doge_tilt4x", "doge_tfidf_tilt4x"): _find_prim(a16_cd, "doge_tilt4x", "doge_tfidf_tilt4x"),
        ("pubmed_exp15", "within_domain_conditional", "token_proportional"): _find_prim(a15, "within_domain_conditional", "token_proportional"),
        ("legal_exp16", "within_domain_conditional", "token_proportional"): _find_prim(a16_lg, "within_domain_conditional", "token_proportional"),
        ("code_exp16", "within_domain_conditional", "token_proportional"): _find_prim(a16_cd, "within_domain_conditional", "token_proportional"),
    }

    table1_specs = [
        (("pubmed_exp13", "doge_tilt4x", "doge_tfidf_tilt4x"), "PubMed (5.3M, 32) & DocGzip$-$TFIDF (DoGE)"),
        (("legal_exp11", "doge_tilt4x", "doge_tfidf_tilt4x"), "Legal (5.3M, 12) & DocGzip$-$TFIDF (DoGE)"),
        (("code_exp11", "doge_tilt4x", "doge_tfidf_tilt4x"), "Code (5.3M, 12) & DocGzip$-$TFIDF (DoGE)"),
        (("pubmed_exp15", "doge_tilt4x", "doge_tfidf_tilt4x"), "PubMed (29.5M, 12) & DocGzip$-$TFIDF (DoGE)"),
        (("legal_exp16", "doge_tilt4x", "doge_tfidf_tilt4x"), "Legal (29.5M, 8) & DocGzip$-$TFIDF (DoGE)"),
        (("code_exp16", "doge_tilt4x", "doge_tfidf_tilt4x"), "Code (29.5M, 8) & DocGzip$-$TFIDF (DoGE)"),
        (("pubmed_exp15", "within_domain_conditional", "token_proportional"), "PubMed (29.5M, 12) & Within-tilt$-$TokProp"),
        (("legal_exp16", "within_domain_conditional", "token_proportional"), "Legal (29.5M, 8) & Within-tilt$-$TokProp"),
        (("code_exp16", "within_domain_conditional", "token_proportional"), "Code (29.5M, 8) & Within-tilt$-$TokProp"),
    ]
    for key, anchor in table1_specs:
        if key not in twoway_map:
            errors.append(f"[RECEIPT KEY MISSING] table1:{key}")
            continue
        r = twoway_map[key]
        neg, pos = seed_signs[key]
        m_tok = f"{r['mean']:+.4f}"
        check_row(f"table1:{key[0]}:{key[1]}", anchor, [
            m_tok,
            f"[{r['ci_two_way'][0]:+.4f},{r['ci_two_way'][1]:+.4f}]",
            f"{neg}/{pos}",
        ])
        if key[1] == "doge_tilt4x" and tex.count(m_tok) < 2:
            errors.append(f"[PROSE MISMATCH] sec5.1:{key[0]} expected '{m_tok}' in both prose and Table 1")

    # Section 5.1 CR-bin two-way CIs across all 3 targets
    for set_name in ("pubmed_exp09", "legal_exp11", "code_exp11"):
        r_cr = twoway_map[(set_name, "zipmix_domain_bin", "domain_matched_zipmix")]
        check_token(f"sec5.1:cr_bin:{set_name}", f"[{r_cr['ci_two_way'][0]:+.4f},{r_cr['ci_two_way'][1]:+.4f}]")

    # 1b. Exp 10 non-topical reference control (tests.csv)
    with open(REPO / "experiments/10_nontopical_reference_control_start_13Dec2026/results/tests.csv") as f:
        e10_rows = [r for r in csv.DictReader(f) if r["aggregation"] == "zipfit_mean"]
    e10_med = round(100 * float(np.median([float(r["ratio_nt_web"]) for r in e10_rows])))
    check_token("exp10:overall_median", f"median {e10_med}\\%", min_count=2)
    for corp in ("fineweb_edu", "dclm", "pile"):
        c_med = round(100 * float(np.median([float(r["ratio_nt_web"]) for r in e10_rows if r["corpus"] == corp])))
        check_token(f"exp10:{corp}_median", f"{c_med}\\%")

    # 1c. Exp 19 prose contrasts
    e19 = json.loads((REPO / "experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results/analysis.json").read_text())
    e19_map = {c["id"]: c["target"] for c in e19["contrasts"]}
    for cid in ["S5_doge_vs_tokprop", "S3_gzip_vs_tfidf", "S4_gzip_vs_dsir", "S1_tfidf_vs_doge", "S2_gzip_vs_doge"]:
        mc = 2 if cid == "S5_doge_vs_tokprop" else 1
        check_token(f"exp19:{cid}", f"{e19_map[cid]['mean']:+.4f}", min_count=mc)

    # 2. Exp 18 + Exp 24 H24-B1 & H24-B2 (Appendix Table tab:app_exp18 + Section 4 prose)
    e18 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/mechanistic_analysis.json").read_text())
    fc = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/framing_null_control.json").read_text())
    e24_b = json.loads((REPO / "experiments/24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026/results/part_b_c1_compact.json").read_text())
    for t, name in [("pubmed", "PubMed"), ("legal_patent", "Legal"), ("code_qa", "Code")]:
        r = e18["targets"][t]
        f = fc["targets"][t]
        b1 = e24_b["H24_B1_argmax_selector"][t]
        b2 = e24_b["H24_B2_rfc1951_static_vs_dynamic_huffman"][t]
        dt_m = b2["delta_tree_amortization_iid_HufOnly_minus_Fixed"]["mean"]
        dl_m = b2["delta_lz77_static_huffman_Real_minus_Permuted_Fixed"]["mean"]
        check_row(f"exp18_24:{t}", f"{name} & ${r['partial_spearman_ncd_vs_cx_given_mi']:+.4f}$", [
            f"{r['partial_spearman_ncd_vs_cx_given_mi']:+.4f}",
            f"{b1['argmax_selector_given_ic_star']['estimate']:+.4f}",
            f"{1.0 - r['median_lz77_fraction_of_ic']:.4f}",
            f"{r['mean_huffman_fraction_of_ic']:.4f}",
            f"{f['real_pairs']['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}/{f['real_pairs']['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}",
            f"{f['iid_ascii_null_pairs']['zlib_wbits15']['mean_ic_deflate_bytes']:.2f}/{f['iid_ascii_null_pairs']['zlib_wbits15']['mean_ic_huffman_bytes']:.2f}",
            f"{f['excess_above_iid_raw_deflate']['mean_excess_deflate_bytes']:+.2f}/{f['excess_above_iid_raw_deflate']['mean_excess_huffman_bytes']:+.2f}",
            f"{dt_m:+.2f}/{dl_m:+.2f}",
            f"{r['within_domain_median_spearman']['chunk_gzip_max']['doc_gzip_max']:.4f}",
            f"{r['bz2_vs_gzip_spearman']:.4f}",
            f"{r['lzma_vs_gzip_spearman']:.4f}",
        ])
        check_token(f"exp18:mean_rho:{t}", f"{r['partial_spearman_ncd_vs_cx_given_mi']:+.4f}", min_count=2)
        check_token(f"exp24:B1_ic_star:{t}", f"{b1['argmax_selector_given_ic_star']['estimate']:+.4f}", min_count=2)
        check_token(f"exp24:B1_ic_max:{t}", f"{b1['argmax_selector_given_ic_max']['estimate']:+.4f}")
        c1_span = e24_b["H24_C1_2x2_span_x_wrapper"][t]["pure_span_effect_fixed_zlib_doc1024_vs_chunk128"]["within_domain_median_spearman"]
        check_token(f"exp24:C1_span:{t}", f"{c1_span:.3f}")
    check_token("exp24:C1_code_jaccard", f"{e24_b['H24_C1_2x2_span_x_wrapper']['code_qa']['pure_wrapper_effect_on_chunk128_zlib_vs_gzip']['within_target_top10_jaccard']:.3f}")
    check_token("exp24:B1_holm", "0.0012")

    # 2b. Exp 18 controlled single-threaded OS CPU microbenchmarks (128-tok AND 512-tok)
    mb128 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/cpu_timing_microbench_128tok.json").read_text())
    for tok, mc in [
        (f"{mb128['pure_cpu_ratios_excluding_decode']['gzip_naive_over_dsir']:.1f}\\times", 1),
        (f"{mb128['pure_cpu_ratios_excluding_decode']['gzip_state_cached_over_dsir']:.1f}\\times", 1),
        (f"{mb128['pure_cpu_ratios_excluding_decode']['gzip_naive_over_tfidf']:.1f}\\times", 1),
        (f"{mb128['os_cpu_sec_per_10k_chunks']['gzip_naive_pure']:.3f}", 1),
        (f"{mb128['os_cpu_sec_per_10k_chunks']['dsir_collisionfree']:.3f}", 1),
    ]:
        check_token("exp18_mb128", tok, min_count=mc)

    mb512 = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/cpu_timing_microbench_512tok.json").read_text())
    for tok, mc in [
        (f"{mb512['pure_cpu_ratios_excluding_decode']['gzip_naive_over_dsir']:.1f}\\times", 1),
        (f"{mb512['pure_cpu_ratios_excluding_decode']['gzip_state_cached_over_dsir']:.1f}\\times", 1),
        (f"{mb512['pure_cpu_ratios_excluding_decode']['gzip_naive_over_tfidf']:.1f}\\times", 1),
        (f"{mb512['pure_cpu_ratios_excluding_decode']['gzip_state_cached_over_tfidf']:.1f}\\times", 1),
        (f"{mb512['pure_cpu_ratios_excluding_decode']['state_cache_speedup_vs_naive']:.2f}\\times", 1),
        (f"{mb512['os_cpu_sec_per_10k_chunks']['gzip_naive_pure']:.3f}", 1),
        (f"{mb512['os_cpu_sec_per_10k_chunks']['dsir_collisionfree']:.3f}", 1),
        (f"{mb512['os_cpu_sec_per_10k_chunks']['gzip_state_cached_pure']:.3f}", 1),
    ]:
        check_token("exp18_mb512", tok, min_count=mc)

    # 3. Exp 17 (Table 2 M1-M7 rows + Appendix Table 6 arm means)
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
            if arm == "doge_chunk_dsir":
                check_token(f"exp17:dsir_prose_and_table:{t}", f"{v['target_nll_mean']:.5f}", min_count=2)
        check_row(f"exp17:arm:{arm}", f"\\texttt{{{tex_arm}}}", tokens)

    # 4. Exp 21 PubMed + Legal + Sherlock replication + all 3 target score manifests
    e21_pm = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/pubmed_analysis.json").read_text())
    e21_lg = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_analysis.json").read_text())
    e21_lg_sh = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_analysis_sherlock.json").read_text())
    u3_sh = next(x for x in e21_lg_sh["contrasts"] if x["id"] == "U3_gzip_vs_dsir")["target"]
    for tok in [f"{u3_sh['mean']:+.5f}", f"[{u3_sh['paired_t_ci95'][0]:+.4f},{u3_sh['paired_t_ci95'][1]:+.4f}]"]:
        check_token("exp21_lg_sherlock_rep", tok)

    e21_pm_sc = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/pubmed_score_manifest.json").read_text())
    e21_lg_sc = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_score_manifest.json").read_text())
    e21_cd_sc = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/code_qa_score_manifest.json").read_text())
    for tok in [
        f"{e21_pm_sc['timing_sec']['gzip_max_core_sec']:,.1f}",
        f"{e21_lg_sc['timing_sec']['gzip_max_core_sec']:,.1f}",
        f"{e21_cd_sc['timing_sec']['gzip_max_core_sec']:,.1f}",
        f"{e21_pm_sc['timing_sec']['gzip_over_dsir_core_ratio']:.1f}",
        f"{e21_lg_sc['timing_sec']['gzip_over_dsir_core_ratio']:.1f}",
        f"{e21_cd_sc['timing_sec']['gzip_over_tfidf_core_ratio']:.1f}",
        f"{e21_pm_sc['timing_sec']['gzip_over_tfidf_core_ratio']:.1f}",
    ]:
        check_token("exp21_timing", tok)

    # The abstract gives the observed wall-time range for the two trained targets.
    wall = [obj["timing_sec"] for obj in (e21_lg_sc, e21_pm_sc)]
    ratios = [m["gzip_max_wall_sec"] / m["dsir_wall_sec"] for m in wall]
    check_token("exp21:abstract:wall", r"{:.1f}\text{{--}}{:.1f}\times".format(*sorted(ratios)))
    for timing in wall + [e21_cd_sc["timing_sec"]]:
        for field in ("gzip_max_wall_sec", "dsir_wall_sec", "tfidf_max_and_cent_wall_sec"):
            check_token("exp21:wall:" + field, f"{timing[field]:.1f}")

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

    # 5. Clean-paired Exp 22 (Table 4 + Appendix Table 7) + Exp 20 + Exp 23 Stage 1
    e22 = json.loads((REPO / "experiments/22_powered_cpt_positive_control_start_26Dec2026/results/analysis_clean_seed311.json").read_text())
    e22_q = json.loads((REPO / "experiments/22_powered_cpt_positive_control_start_26Dec2026/results/qwen_pool_manifest.json").read_text())
    e23_q = json.loads((REPO / "experiments/23_powered_qa_cpt_positive_control_start_28Dec2026/results/qa_pool_manifest.json").read_text())
    check_token("exp23:n_bioqa_chunks", f"{e23_q['n_bioqa_chunks']:,}".replace(",", "{,}"))

    check_token("exp17:M2_pubmed_crossref", "+0.0214", min_count=4)
    check_token("exp21:U3_legal_crossref", "-0.0033", min_count=5)
    check_token("exp22:P0_clean_crossref", "-0.02994", min_count=3)
    p0_tw = next(x for x in e22["contrasts"] if x["id"] == "P0_target_only_vs_tokprop")["biomedical_macro_pp"]["twoway_ci95"]
    check_token("exp22:P0_twoway", f"[{p0_tw[0]:+.2f},{p0_tw[1]:+.2f}]")
    if "5{,}043.6" not in tex or f"{e22_q['timing_sec']['dsir_wall_sec']:.2f}" not in tex:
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
        check_row(f"exp22:arm:{arm_key}", anch, arm_toks)
        check_row(f"exp22:{cid}", f"({cid.split('_')[0]}) &", [
            f"{c['target_nll']['mean']:+.5f}",
            f"[{tlo:+.5f},{thi:+.5f}]",
            f"{c['broad_nll']['mean']:+.5f}",
            f"{c['biomedical_macro_pp']['mean']:+.2f}",
            f"[{blo:+.2f},{bhi:+.2f}]",
            f"{c['general_macro_pp']['mean']:+.2f}",
            f"[{glo:+.2f},{ghi:+.2f}]",
        ])

    # 6. Appendix per-benchmark table for Exp 20 & clean-paired Exp 22
    e20 = json.loads((REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026/results/analysis.json").read_text())
    for arm, v in e20["arm_summary"].items():
        tex_arm = arm.replace("_", "\\_")
        pb = v["per_benchmark_pp"]
        check_row(f"exp20:bench:{arm}", f"\\texttt{{{tex_arm}}} & ", [
            f"{pb['pubmedqa']:.2f}", f"{pb['medmcqa']:.2f}", f"{pb['mmlu_biomedical']:.2f}",
            f"{v['biomedical_macro_pp']:.2f}", f"{pb['arc_challenge']:.2f}",
            f"{pb['hellaswag']:.2f}", f"{v['general_macro_pp']:.2f}",
        ])
    pb_base22 = e22["base_unmodified"]["downstream"]
    check_row("exp22:bench:base_unmodified", "\\texttt{base\\_unmodified} (Exp.~22)", [
        f"{pb_base22['pubmedqa']:.2f}", f"{pb_base22['medmcqa']:.2f}", f"{pb_base22['mmlu_biomedical']:.2f}",
        f"{pb_base22['biomedical_macro_pp']:.2f}", f"{pb_base22['arc_challenge']:.2f}",
        f"{pb_base22['hellaswag']:.2f}", f"{pb_base22['general_macro_pp']:.2f}",
    ])
    for arm, v in e22["arm_summary"].items():
        tex_arm = arm.replace("_", "\\_")
        if arm == "token_proportional":
            anch = "\\texttt{token\\_proportional} (20\\% PM)"
        elif arm == "target_only_flat":
            anch = "\\texttt{target\\_only\\_flat} (100\\% PM)"
        else:
            anch = f"\\texttt{{{tex_arm}}} & "
        pb = v["per_benchmark_pp"]
        check_row(f"exp22:bench:{arm}", anch, [
            f"{pb['pubmedqa']:.2f}", f"{pb['medmcqa']:.2f}", f"{pb['mmlu_biomedical']:.2f}",
            f"{v['biomedical_macro_pp']:.2f}", f"{pb['arc_challenge']:.2f}",
            f"{pb['hellaswag']:.2f}", f"{v['general_macro_pp']:.2f}",
        ])

    # 7. Exp 24 Parts A & C2 (part_a_c2_scaleup.json)
    p_ac2 = REPO / "experiments/24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026/results/part_a_c2_scaleup.json"
    if require_part_a_c2:
        if not p_ac2.exists():
            errors.append(f"[RECEIPT MISSING] {p_ac2}")
        else:
            e24_a = json.loads(p_ac2.read_text())
            e22_aud = e24_a["H24_A_exp22_fullpool_and_mcq_audit"]
            check_token("exp24:A_mcq_overlapped", f"{e22_aud['total_mcq_overlapped_items']}/5{{,}}261", min_count=2)
            for t in ("pubmed", "legal_patent", "code_qa"):
                r_c2 = e24_a["H24_C2_2x3_dsir_and_es_attribution"][t]["residual_bigram_collision_131k_vs_exact_alpha0.01"]
                check_token(f"exp24:C2_exact_rho:{t}", f"{r_c2['within_target_spearman']:.4f}")

    # Audit the margin numbers against unrounded seed rows, not just the rounded table.
    from scipy import stats
    exp25 = REPO / "experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results"
    margin = json.loads((exp25 / "margins.json").read_text())
    replay = json.loads((exp25 / "audit.json").read_text())
    provenance = json.loads((exp25 / "exp22_provenance.json").read_text())
    code = json.loads((exp25 / "code_split.json").read_text())
    pool = json.loads((exp25 / "qa_pool_manifest.json").read_text())
    logged = [m for m in provenance.values() if m["transformers_version"] is not None]
    if (len(provenance) != 16 or len(logged) != 6 or
            any((r["transformers_version"], r["torch_version"]) != ("4.51.3", "2.6.0+cu124")
                or r["seed"] not in (311, None) for r in logged)):
        errors.append("[ENVIRONMENT] recheck version claims")
    if not replay["verdicts"]["H24_A_all_4_registered_cohorts_evaluated"] or any(
            v for k, v in replay["verdicts"].items() if "invariance" in k):
        errors.append("[REPLAY] incomplete or changed gate")
    if margin["joint"] or margin["alpha"] != .025 or len(margin["primary"]) != 2:
        errors.append("[MARGIN] inconsistent decision")
    pvals = []
    rows = margin["primary"] + [margin["hardware_sensitivity"]]
    for label, row in zip(("PubMed primary", "Legal primary", "Legal repeat"), rows):
        record = replay["H24_A_exp21_fullpool_audit"][row["target"]]
        raw = record[row["cohort"]]["contrasts"]["U3_gzip_vs_dsir"]
        x = np.array(raw["target_clean_per_seed"])
        lo, hi = stats.t.interval(.95, 4, loc=x.mean(), scale=stats.sem(x))
        count = record["split_counts"]["eval_target"]["clean_retained_blocks"]
        if not np.allclose([x.mean(), lo, hi], [row["mean"], *row["ci95"]], atol=1e-12, rtol=0):
            errors.append(f"[PAIRED] {label}")
        tokens = [f"{count:,}", f"{x.mean():+.6f}", f"[{lo:+.6f},{hi:+.6f}]",
                  "[{:+.6f},{:+.6f}]".format(*raw["target_clean_twoway_ci95"])]
        if label != "Legal repeat":
            if f"{-lo:.5f}" not in tex.split(r"\end{abstract}")[0]:
                errors.append("[MARGIN] abstract interval limit mismatch " + label)
            pvals.append(stats.ttest_1samp(x, -.005, alternative="greater").pvalue)
            tokens.append(f'{row["p_holm"]:.5f}')
        check_row(label, label + " &", tokens)
    abstract = tex.split(r"\end{abstract}")[0]
    if ("After seeing the original results" not in abstract or
            "descriptive Holm-adjusted" not in abstract or
            "withdraw the plan's combined 0.05 family error claim" not in tex):
        errors.append("[MARGIN] conditional analysis disclosure missing")
    small, large = sorted(pvals)
    for r, p in zip(margin["primary"], pvals):
        adj = min(1., 2*small if p == small else max(large, 2*small))
        if (abs(r["p_holm"] - adj) > 1e-12 or r["passes"] != (adj < .025)
                or r["null"] != -.005 or abs(r["p_right"] - p) > 1e-12):
            errors.append("[MARGIN] Holm or null mismatch")
        check_token("margin:adjusted", f"{adj:.5f}", min_count=3)
        check_token("margin:raw", f"{p:.5f}")
    check_token("code:clean", f"{code['n_eval_broad_blocks']:,}/2,048")
    check_token("bioqa:pool", f"{pool['n_bioqa_chunks']:,}")
    check_token("bioqa:broad", f"{pool['broad_pool_audit']['clean_broad_chunks']:,}")
    census = json.loads((exp25 / "census.json").read_text())
    n_done, n_plan = int(census["n_training"]), int(census["n_planned"])
    check_token("bioqa:census", f"{n_done} of {n_plan}")
    check_token("bioqa:census_slash", f"{n_done}/{n_plan}")
    decision = census.get("decision") or {}
    if (n_done != 25 or n_plan != 25 or census["missing"] or len(census["completed"]) != 26
            or decision.get("positive_control") is not False or decision.get("gzip_advantage") is not False):
        errors.append("[BIOQA] verified complete panel and failed positive control required")
    tests = decision.get("tests", [])
    if [t["id"] for t in tests] != ["Q0_bioqa50_vs_tokprop5", "Q1_gzip_vs_dsir", "Q2_gzip_vs_tfidf_cent"]:
        errors.append("[BIOQA] contrasts missing or reordered")
    for i, test in enumerate(tests):
        check_token(f"bioqa:Q{i}", f"{test['mean']:+.3f}")
        for interval in ("ci95", "two_way95"):
            lo, hi = test[interval]
            fmt = ".3f" if i == 0 and interval == "ci95" else "+.3f"
            check_token(f"bioqa:Q{i}:{interval}", f"[{lo:{fmt}},{hi:{fmt}}]")
        if i == 0:
            check_token("bioqa:Q0:holm", f"p={test['p_holm']:.6f}")
            if test["mean"] >= 1.5 or min(test["per_seed"]) <= 0:
                errors.append("[BIOQA] five positive seeds and subthreshold mean required")
        elif test["p_holm"] != 1:
            errors.append("[BIOQA] lexical comparison p-value mismatch")
    base = census["completed"]["base_unmodified"]["downstream"]
    if abs(float(base["biomedical_macro_pp"]) - 40.1717) > 1e-9:
        errors.append("[BIOQA] base biomedical macro drifted from 40.1717")
    if abs(float(base["general_macro_pp"]) - 37.8130) > 1e-9:
        errors.append("[BIOQA] base general macro drifted from 37.8130")
    results_md_path = REPO / "experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results.md"
    if results_md_path.exists():
        results_md = results_md_path.read_text()
        for key, token in (("biomedical_macro_pp", "40.1717"),
                           ("general_macro_pp", "37.8130")):
            if token not in results_md:
                errors.append(f"[BIOQA] base {key} {token} missing from results.md")
    re22 = replay["H24_A_exp22_fullpool_and_mcq_audit"]["clean_subset_reanalysis_clean_paired_exp22"]
    check_token("replay:broad", f"{re22['max_abs_nll_shift']:.6f}")
    check_token("replay:macro", f"{re22['max_abs_macro_pp_shift']:.4f}")
    check_token("mb128:bytes", f"{mb128['mean_chunk_bytes']:.1f} bytes")
    check_token("mb128:rows", f"{mb128['n_chunks_gzip']:,} gzip rows of {mb128['seq_len']} stored tokens")
    for stale in ("collision-free DSIR", "pure dynamic-tree", "single-environment", "significantly beating",
                  "globally decontaminated", "0.00054$", "0.14$ pp", "Verified (PubMed)"):
        if stale in tex:
            errors.append(f"[STALE] {stale}")

    # 8. Compiled PDF checks (strict Page-8 main body, Impact/AI Disclosure on Page 9, 0 Type-3 fonts, 0 anonymity leaks)
    if check_pdfs and not (shutil.which("pdftotext") and shutil.which("pdffonts")):
        errors.append("[PDF] Poppler tools required")
    elif check_pdfs:
        anon_pdf = HERE / "icml2027_anon.pdf"
        main_pdf = HERE / "main.pdf"
        pdfs_to_check = [anon_pdf] + ([main_pdf] if main_pdf.exists() else [])
        for pdf in pdfs_to_check:
            if not pdf.exists():
                errors.append(f"[PDF MISSING] {pdf.name}")
                continue
            p8 = subprocess.run(["pdftotext", "-f", "8", "-l", "8", str(pdf), "-"], capture_output=True, text=True).stdout
            p9 = subprocess.run(["pdftotext", "-f", "9", "-l", "9", str(pdf), "-"], capture_output=True, text=True).stdout
            if "Limitations." not in p8 or "Impact Statement" in p8:
                errors.append(f"[LAYOUT VIOLATION] {pdf.name}: Page 8 must contain 'Limitations.' and NOT 'Impact Statement'")
            if "Impact Statement" not in p9 or "AI Disclosure" not in p9:
                errors.append(f"[LAYOUT VIOLATION] {pdf.name}: Page 9 must contain 'Impact Statement' and 'AI Disclosure'")
            fonts_out = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout
            if "Type 3" in fonts_out:
                errors.append(f"[FONT VIOLATION] {pdf.name}: Type 3 font detected in pdffonts output")
        if anon_pdf.exists():
            full_anon = subprocess.run(["pdftotext", str(anon_pdf), "-"], capture_output=True, text=True).stdout
            leak_m = re.search(
                r"(Brando\s+Miranda|Sanmi\s+Koyejo|brando90|brando9|brandomiranda|Stanford\s+University|stanford\.edu|mercury[12]|skampere|\bSherlock\b)",
                full_anon,
                re.IGNORECASE,
            )
            if leak_m:
                errors.append(f"[ANONYMITY LEAK] icml2027_anon.pdf contains '{leak_m.group(0)}'")
            pre_refs = re.split(r"\nReferences\b", full_anon, maxsplit=1)[0]
            last_first = re.search(r"(Miranda,\s*B\.?|Koyejo,\s*S\.?)", pre_refs, re.IGNORECASE)
            if last_first:
                errors.append(f"[ANONYMITY LEAK] icml2027_anon.pdf body contains '{last_first.group(0)}'")

    return errors


def run_self_test(base_tex: str) -> None:
    """Apply >=14 targeted negative mutations across Exps 10-25 and assert 100% are caught."""
    mutations = [
        ("table1_pubmed13", "+0.0126", "+0.0926"),
        ("table1_code16_sign", "3/5", "7/1"),
        ("sec51_crbin_legal", "[-0.0068,+0.0101]", "[-0.0968,+0.0101]"),
        ("exp10_median", "median 52\\%", "median 88\\%"),
        ("exp17_m2_pubmed", "+0.0214", "+0.0814"),
        ("exp17_arm_dsir", "4.79122", "4.99122"),
        ("exp18_prop1_rho", "-0.6590", "-0.2590"),
        ("exp18_mb128", "789.0\\times", "799.0\\times"),
        ("exp18_mb512", "271.4\\times", "291.4\\times"),
        ("exp19_doge", "-0.0653", "-0.0953"),
        ("exp21_u3_legal", "-0.0033", "-0.0933"),
        ("exp21_code_timing", "13,661.1", "99,661.1"),
        ("exp22_p0_clean", "-0.02994", "-0.09994"),
        ("exp23_bioqa_count", "110{,}210", "999{,}210"),
        ("exp24_b1_argmax", "-0.5713", "-0.1713"),
        ("exp24_a_mcq_hits", "214/5{,}261", "999/5{,}261"),
        ("exp24_c2_exact_rho", "0.7408", "0.1408"),
        ("margin_pubmed", "+0.001125", "+0.001205"),
        ("margin_legal", "-0.006220", "-0.000620"),
        ("margin_repeat", "-0.003151", "-0.003150"),
        ("margin_disclosure", "After seeing the original results", "Before seeing the original results"),
        ("abstract_limit", "0.00294 nats/token", "0.00419 nats/token"),
        ("abstract_ratio", r"17.6\text{--}22.1", r"15.0\text{--}22.1"),
        ("margin_p", "0.01390", "0.11390"),
        ("broad_hits", "1,967/2,048", "2,048/2,048"),
        ("max_macro", "0.1438", "0.1400"),
        ("mb128_length", "445.7 bytes", "423.0 bytes"),
        ("replacement_pool", "109,153", "109,999"),
        ("bioqa_complete", "25 of 25", "20 of 25"),
        ("bioqa_gain", "+1.173", "+1.573"),
        ("anonymity_guard", "non-repeating", "Sherlock non-repeating"),
    ]
    caught = 0
    for name, src, dst in mutations:
        if src not in base_tex:
            raise AssertionError(f"[SELF-TEST SETUP ERROR] mutation '{name}' target '{src}' not in body.tex")
        mut_tex = base_tex.replace(src, dst, 1)
        errs = verify_tex(mut_tex, check_pdfs=False, require_part_a_c2=True)
        if not errs:
            raise AssertionError(f"[SELF-TEST MISS] mutation '{name}' ('{src}' -> '{dst}') was NOT caught!")
        caught += 1
    print(f"SELF-TEST PASS: {caught}/{len(mutations)} negative-mutation traps caught cleanly!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run negative-mutation trap suite after verification")
    ap.add_argument("--skip-part-a-c2", action="store_true", help="Skip part_a_c2_scaleup.json check during staging")
    args = ap.parse_args()

    tex = TEX_PATH.read_text(encoding="utf-8")
    errors = verify_tex(tex, check_pdfs=True, require_part_a_c2=not args.skip_part_a_c2)
    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print(" ", e)
        sys.exit(1)

    print("PASS: receipt checks through Exp 25, paired margins, provenance and PDF guards.")
    if args.self_test:
        run_self_test(tex)


if __name__ == "__main__":
    main()
