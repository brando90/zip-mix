#!/usr/bin/env python3
"""Generate all 5 publication-grade vector PDF figures for the ICML 2027 manuscript.

Every data subplot calls ax.grid(True), uses Okabe-Ito colorblind-safe colors,
and reads exclusively from frozen JSON receipts under experiments/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#222222",
    "gray": "#777777",
}

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.0,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1() -> None:
    d = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/mechanistic_analysis.json").read_text())
    fc = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/framing_null_control.json").read_text())
    e24 = json.loads((REPO / "experiments/24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026/results/part_b_c1_compact.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): Framing + dynamic Huffman tree amortization vs real DEFLATE savings (bytes)
    targets = ["pubmed", "legal_patent", "code_qa"]
    tlabels = ["PubMed", "Legal", "Code"]
    x = np.arange(len(targets))
    real_def = [fc["targets"][t]["real_pairs"]["zlib_wbits15"]["mean_ic_deflate_bytes"] for t in targets]
    real_huf = [fc["targets"][t]["real_pairs"]["zlib_wbits15"]["mean_ic_huffman_bytes"] for t in targets]
    null_def = [fc["targets"][t]["iid_ascii_null_pairs"]["zlib_wbits15"]["mean_ic_deflate_bytes"] for t in targets]
    prho_max = [e24["H24_B1_argmax_selector"][t]["argmax_selector_given_ic_star"]["estimate"] for t in targets]

    w = 0.26
    ax1.bar(x - w, real_def, width=w, color=OI["orange"], edgecolor=OI["black"], linewidth=0.55, label="Real DEFLATE $I_C$")
    ax1.bar(x, real_huf, width=w, color=OI["sky"], edgecolor=OI["black"], linewidth=0.55, label="Real Huffman-only $I_C$")
    ax1.bar(x + w, null_def, width=w, color=OI["gray"], edgecolor=OI["black"], linewidth=0.55, hatch="//", label="i.i.d. ASCII null (framing+tree)")
    for i, (rd, nd, r) in enumerate(zip(real_def, null_def, prho_max)):
        ax1.text(i, max(rd, nd) + 1.5, f"excess +{rd - nd:.1f} B\n$\\max\\,\\rho_{{C|I^\\star}}={r:.2f}$",
                 ha="center", va="bottom", fontsize=6.6, color=OI["vermillion"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlabels)
    ax1.set_ylim(0, 49)
    ax1.set_ylabel("Mean savings $I_C$ (bytes, zlib wbits=15)")
    ax1.set_title("(a) Framing Null & Prop. 1 Bias")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (b): Legal sub-domain concentration (FreeLaw vs USPTO top-decile share)
    sub = d["targets"]["legal_patent"]["subdomain_concentration"]
    scorers = [
        ("bpe_tfidf_centroid", "TF-IDF cent.\n(full pool)", sub["full_pool_bpe_tfidf_centroid"]),
        ("bpe_tfidf_max", "TF-IDF max\n(full pool)", sub["full_pool_bpe_tfidf_max"]),
        ("dsir_ngram", "DSIR-style\n(full pool)", sub["full_pool_dsir_ngram"]),
        ("chunk_gzip_max", "Chunk gzip\n(n=2,449)", sub["sample_chunk_gzip_max"]),
        ("doc_gzip_max", "Doc gzip\n(full pool)", sub["full_pool_doc_gzip_max"]),
    ]
    y = np.arange(len(scorers))
    fl_shares = [s[2]["top10_FreeLaw_share"] * 100.0 for s in scorers]
    ratios = [s[2]["enrichment_ratio"] for s in scorers]
    base_fl = sub["base_shares"]["FreeLaw"] * 100.0

    colors = [OI["vermillion"], OI["blue"], OI["green"], OI["orange"], OI["gray"]]
    ax2.barh(y, fl_shares, color=colors, edgecolor=OI["black"], linewidth=0.55, height=0.58)
    ax2.axvline(base_fl, color=OI["black"], linestyle="--", linewidth=1.0, label=f"Pool base ({base_fl:.1f}%)")
    for i, (sh, rat) in enumerate(zip(fl_shares, ratios)):
        ax2.text(sh + 1.5, i, f"{sh:.1f}% ({rat:.2f}×)", va="center", ha="left", fontsize=7.2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([s[1] for s in scorers], fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 114)
    ax2.set_ylim(len(scorers) - 0.45, -0.85)
    ax2.set_xlabel("Top-decile FreeLaw share (%) on Legal")
    ax2.set_title("(b) Legal Sub-Domain Concentration")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig1_mechanistic.pdf")
    plt.close(fig)


def make_fig2() -> None:
    targets = [
        ("pubmed", "PubMed (122 blks)"),
        ("legal_patent", "Legal (125 blks)"),
        ("code_qa", "Code (127 blks)"),
    ]
    # Top 5 have pre-registered vs-DoGE two-way 95% CIs; bottom 4 are gzip ablations (point diffs vs DoGE)
    arm_order = [
        ("doge_chunk_dsir", "Chunk DSIR-style", OI["green"], True),
        ("doge_chunk_tfidf_centroid", "Chunk TF-IDF cent.", OI["blue"], True),
        ("doge_chunk_tfidf_max", "Chunk TF-IDF max", OI["sky"], True),
        ("doge_chunk_dense_centroid", "Chunk Dense (BGE)", OI["purple"], True),
        ("doge_chunk_gzip_max", "Chunk gzip max", OI["vermillion"], True),
        ("doge_chunk_mi_gzip_max", "Chunk MI gzip*", OI["yellow"], False),
        ("doge_chunk_gzip_mean", "Chunk gzip mean*", OI["orange"], False),
        ("doge_chunk_zstd_max", "Chunk zstd max*", "#A65628", False),
        ("doge_doc_gzip_max", "Doc-prefix gzip*", OI["gray"], False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.25), sharey=True)
    for ax, (tkey, title) in zip(axes, targets):
        d = json.loads((REPO / f"experiments/17_matched_granularity_and_baselines_start_25Dec2026/results/{tkey}_analysis.json").read_text())
        doge_t = d["arm_means"]["doge"]["target_nll_mean"]
        sec_map = {(c["arm_a"], c["arm_b"]): c["target"] for c in d["secondary_contrasts"]}

        for i, (arm, _, col, has_ci) in enumerate(arm_order):
            v = d["arm_means"][arm]["target_nll_mean"] - doge_t
            hatch = None if has_ci else "//"
            ax.barh(i, v, color=col, edgecolor=OI["black"], linewidth=0.55, height=0.62, hatch=hatch)
            if (arm, "doge") in sec_map:
                ci = sec_map[(arm, "doge")]["twoway_ci95"]
                le = max(0.0, v - ci[0])
                hi = max(0.0, ci[1] - v)
                ax.errorbar(v, i, xerr=[[le], [hi]], fmt="none", ecolor=OI["black"], elinewidth=0.9, capsize=2.0)

        ax.axhline(4.5, color=OI["gray"], linestyle=":", linewidth=0.9)
        ax.axvline(0.0, color=OI["black"], linewidth=0.9)
        ax.set_title(title, fontsize=8.8)
        ax.set_xlabel("$\\Delta$ Target NLL vs. DoGE\n(nats/tok, $\\leftarrow$ better)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.45)

    axes[0].set_yticks(np.arange(len(arm_order)))
    axes[0].set_yticklabels([a[1] for a in arm_order], fontsize=7.6)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "fig2_matched_factorial.pdf")
    plt.close(fig)


def make_fig3() -> None:
    d_pm = json.loads((REPO / "experiments/17_matched_granularity_and_baselines_start_25Dec2026/results/pubmed_analysis.json").read_text())
    d_13 = json.loads((REPO / "experiments/13_pubmed_doge_tfidf_fill_in_start_14Dec2026/results/measured/analysis.json").read_text())
    d_15 = json.loads((REPO / "experiments/15_capacity_check_30m_pubmed_start_14Dec2026/results/measured/analysis.json").read_text())
    d_21_pm = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/pubmed_analysis.json").read_text())
    d_21_lg = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_analysis.json").read_text())
    d_20 = json.loads((REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026/results/analysis.json").read_text())

    def get_sec(doc: dict, a: str, b: str, split: str) -> tuple[float, float, float]:
        c = next(x for x in doc["secondary"] if x["a"] == a and x["b"] == b and x["split"] == split)
        m = c["mean"]
        return m, max(0.0, m - c["ci95"][0]), max(0.0, c["ci95"][1] - m)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    # Panel (a): Exp 17 PubMed Pareto frontier with non-overlapping leader lines
    doge_t = d_pm["arm_means"]["doge"]["target_nll_mean"]
    doge_b = d_pm["arm_means"]["doge"]["broad_nll_mean"]
    pts = [
        ("doge_chunk_dsir", "DSIR-style", OI["green"], "D", (0.0053, -0.0352)),
        ("doge_chunk_dense_centroid", "Dense (BGE)", OI["purple"], "s", (0.0110, -0.0365)),
        ("doge_chunk_tfidf_centroid", "TF-IDF cent.", OI["blue"], "o", (0.0125, -0.0255)),
        ("doge_chunk_mi_gzip_max", "MI gzip", OI["orange"], "^", (0.0115, -0.0205)),
        ("doge_chunk_gzip_max", "Chunk gzip", OI["vermillion"], "v", (-0.0012, -0.0245)),
        ("doge_chunk_zstd_max", "Chunk zstd", "#A65628", "P", (-0.0012, -0.0125)),
        ("doge_chunk_tfidf_max", "TF-IDF max", OI["sky"], "o", (0.0045, -0.0075)),
        ("doge_doc_gzip_max", "Doc gzip", OI["gray"], "X", (0.0118, -0.0110)),
    ]
    for arm, lbl, col, mk, xy_text in pts:
        dt = d_pm["arm_means"][arm]["target_nll_mean"] - doge_t
        db = d_pm["arm_means"][arm]["broad_nll_mean"] - doge_b
        ax1.scatter(db, dt, color=col, marker=mk, s=48, edgecolor=OI["black"], linewidth=0.55, zorder=4)
        ax1.annotate(
            lbl, (db, dt), xytext=xy_text, textcoords="data", fontsize=6.8,
            arrowprops={"arrowstyle": "-", "color": OI["gray"], "lw": 0.6, "shrinkA": 1, "shrinkB": 3},
            zorder=5,
        )

    ax1.axvline(0.010, color=OI["vermillion"], linestyle="--", linewidth=0.9, label="Historical guard (+0.010)")
    ax1.axvline(0.0, color=OI["black"], linestyle=":", linewidth=0.7)
    ax1.axhline(0.0, color=OI["black"], linestyle=":", linewidth=0.7)
    ax1.set_xlabel("$\\Delta$ Broad NLL vs. DoGE (nats/tok, $\\leftarrow$ better)")
    ax1.set_ylabel("$\\Delta$ Target NLL vs. DoGE (nats/tok, $\\downarrow$ better)")
    ax1.set_title("(a) Exp. 17 PubMed Pareto (5.29M)")
    ax1.set_xlim(-0.002, 0.0185)
    ax1.set_ylim(-0.0445, -0.002)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    # Panel (b): Receipt-backed broad NLL vs DoGE across regimes (Exps 13, 15, 21 PubMed & Legal, 20)
    e13_z = get_sec(d_13, "doge_tilt4x", "doge", "fresh_broad")
    e13_t = get_sec(d_13, "doge_tfidf_tilt4x", "doge", "fresh_broad")
    e15_z = get_sec(d_15, "doge_tilt4x", "doge", "fresh_broad")
    e15_t = get_sec(d_15, "doge_tfidf_tilt4x", "doge", "fresh_broad")

    def get_e21_b(doc: dict, cid: str) -> tuple[float, float, float]:
        b = next(x for x in doc["contrasts"] if x["id"] == cid)["broad"]
        m = b["mean"]
        lo, hi = b["paired_t_ci95"]
        return m, max(0.0, m - lo), max(0.0, hi - m)

    e21p_z = get_e21_b(d_21_pm, "U4_gzip_vs_doge")
    e21p_t = get_e21_b(d_21_pm, "U7_tfidf_cent_vs_doge")
    e21l_z = get_e21_b(d_21_lg, "U4_gzip_vs_doge")
    e21l_t = get_e21_b(d_21_lg, "U7_tfidf_cent_vs_doge")
    c20 = {c["id"]: c["broad_nll"] for c in d_20["contrasts"]}
    e20_z = (c20["D3b_gzip_vs_doge"]["mean"],
             max(0.0, c20["D3b_gzip_vs_doge"]["mean"] - c20["D3b_gzip_vs_doge"]["twoway_ci95"][0]),
             max(0.0, c20["D3b_gzip_vs_doge"]["twoway_ci95"][1] - c20["D3b_gzip_vs_doge"]["mean"]))
    e20_t = (c20["D3a_tfidf_vs_doge"]["mean"],
             max(0.0, c20["D3a_tfidf_vs_doge"]["mean"] - c20["D3a_tfidf_vs_doge"]["twoway_ci95"][0]),
             max(0.0, c20["D3a_tfidf_vs_doge"]["twoway_ci95"][1] - c20["D3a_tfidf_vs_doge"]["mean"]))

    regimes = ["5.3M rep\n(Exp 13)", "29.5M rep\n(Exp 15)", "124M PM\n(Exp 21)", "124M Leg\n(Exp 21)", "0.5B CPT\n(Exp 20)"]
    x = np.arange(len(regimes))
    z_vals = [e13_z[0], e15_z[0], e21p_z[0], e21l_z[0], e20_z[0]]
    z_err = [[e13_z[1], e15_z[1], e21p_z[1], e21l_z[1], e20_z[1]], [e13_z[2], e15_z[2], e21p_z[2], e21l_z[2], e20_z[2]]]
    t_vals = [e13_t[0], e15_t[0], e21p_t[0], e21l_t[0], e20_t[0]]
    t_err = [[e13_t[1], e15_t[1], e21p_t[1], e21l_t[1], e20_t[1]], [e13_t[2], e15_t[2], e21p_t[2], e21l_t[2], e20_t[2]]]

    w = 0.34
    ax2.bar(x - w / 2, z_vals, width=w, yerr=z_err, capsize=1.8, color=OI["vermillion"],
            edgecolor=OI["black"], linewidth=0.55, error_kw={"elinewidth": 0.8}, label="Gzip tilt $-$ DoGE")
    ax2.bar(x + w / 2, t_vals, width=w, yerr=t_err, capsize=1.8, color=OI["blue"],
            edgecolor=OI["black"], linewidth=0.55, error_kw={"elinewidth": 0.8}, label="TF-IDF cent. $-$ DoGE")
    ax2.axhline(0.010, color=OI["vermillion"], linestyle="--", linewidth=0.9, label="Guard (+0.010)")
    ax2.axhline(0.0, color=OI["black"], linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=6.2)
    ax2.set_ylabel("$\\Delta$ Broad NLL vs. DoGE (nats/tok, $\\downarrow$ better)")
    ax2.set_title("(b) Broad NLL (95% 2-way; Exp. 21 $t_4$)")
    ax2.set_ylim(-0.0125, 0.0195)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.1)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig3_pareto_frontier.pdf")
    plt.close(fig)


def make_fig4() -> None:
    d21_pm = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/pubmed_analysis.json").read_text())
    d21_lg = json.loads((REPO / "experiments/21_stratified_collisionfree_125m_start_26Dec2026/results/legal_patent_analysis.json").read_text())
    d22 = json.loads((REPO / "experiments/22_powered_cpt_positive_control_start_26Dec2026/results/analysis_clean_seed311.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.12, 1.05]})

    # Panel (a): Exp 21 PubMed + Legal 5-seed stratified collision-free 124M Target Delta NLL vs DoGE (paired t_4 95% CIs)
    c_pm = {c["id"]: c["target"] for c in d21_pm["contrasts"]}
    c_lg = {c["id"]: c["target"] for c in d21_lg["contrasts"]}
    bars21 = [
        ("U6_dsir_vs_doge", "DSIR 50k+131k\n(27–33 s, 1×)", OI["green"]),
        ("U4_gzip_vs_doge", "Chunk gzip max\n(18–22× wall / 563–708× core)", OI["vermillion"]),
        ("U7_tfidf_cent_vs_doge", "TF-IDF centroid\n(80–114 s, 3.0–3.5× DSIR)", OI["blue"]),
        ("U5_tfidf_max_vs_doge", "TF-IDF max\n(50k vocab sparse)", OI["sky"]),
    ]
    y1 = np.arange(len(bars21))
    off1 = 0.17
    for i, (cid, _, col) in enumerate(bars21):
        pm_m, pm_lo, pm_hi = c_pm[cid]["mean"], c_pm[cid]["paired_t_ci95"][0], c_pm[cid]["paired_t_ci95"][1]
        lg_m, lg_lo, lg_hi = c_lg[cid]["mean"], c_lg[cid]["paired_t_ci95"][0], c_lg[cid]["paired_t_ci95"][1]
        ax1.barh(i - off1, pm_m, height=0.31, color=col, edgecolor=OI["black"], linewidth=0.55,
                 label="PubMed (5 seeds)" if i == 0 else None)
        ax1.errorbar(pm_m, i - off1, xerr=[[max(0.0, pm_m - pm_lo)], [max(0.0, pm_hi - pm_m)]],
                     fmt="none", ecolor=OI["black"], elinewidth=0.95, capsize=2.2)
        ax1.barh(i + off1, lg_m, height=0.31, color=col, alpha=0.55, edgecolor=OI["black"], linewidth=0.55, hatch="///",
                 label="Legal (5 seeds)" if i == 0 else None)
        ax1.errorbar(lg_m, i + off1, xerr=[[max(0.0, lg_m - lg_lo)], [max(0.0, lg_hi - lg_m)]],
                     fmt="none", ecolor=OI["black"], elinewidth=0.95, capsize=2.2)

    ax1.axvline(0.0, color=OI["black"], linewidth=0.9)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([b[1] for b in bars21], fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.0285, 0.0085)
    ax1.set_xlabel("Target $\\Delta$ NLL vs. DoGE (paired $t_4$, $\\leftarrow$ better)", fontsize=7.6)
    ax1.set_title("(a) Exp. 21: Stratified 124M (50/50)", pad=18)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.45)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=6.4)

    # Panel (b): Exp 22 Pre-registered Macro-Averaged Contrast forest plot (paired t_2 95% CIs)
    c_ids = [
        ("P0_target_only_vs_tokprop", "100% vs. 20% PM\n(P0 ctrl)"),
        ("P3b_gzip_vs_flat", "Gzip $-$ Flat (P3b)"),
        ("P1_gzip_vs_tfidf_max", "Gzip $-$ TF-IDF (P1)"),
        ("P2_gzip_vs_dsir", "Gzip $-$ DSIR (P2)"),
    ]
    cmap = {c["id"]: c for c in d22["contrasts"]}
    y = np.arange(len(c_ids))
    off = 0.14
    for i, (cid, _) in enumerate(c_ids):
        c = cmap[cid]
        bm = c["biomedical_macro_pp"]["mean"]
        blo, bhi = c["biomedical_macro_pp"]["paired_t_ci95"]
        gm = c["general_macro_pp"]["mean"]
        glo, ghi = c["general_macro_pp"]["paired_t_ci95"]
        ax2.errorbar(bm, i - off, xerr=[[max(0.0, bm - blo)], [max(0.0, bhi - bm)]], fmt="o", color=OI["blue"],
                     ecolor=OI["blue"], elinewidth=1.2, capsize=2.8, markersize=4.6,
                     label="Bio Macro (3,089)" if i == 0 else None)
        ax2.errorbar(gm, i + off, xerr=[[max(0.0, gm - glo)], [max(0.0, ghi - gm)]], fmt="s", color=OI["orange"],
                     ecolor=OI["orange"], elinewidth=1.2, capsize=2.8, markersize=4.4,
                     label="Gen Macro (2,172)" if i == 0 else None)

    ax2.axvline(0.0, color=OI["black"], linestyle="--", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in c_ids], fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-3.2, 1.75)
    ax2.set_xlabel("$\\Delta$ Macro Acc. (pp, paired $t_2$, $\\rightarrow$ favors A)", fontsize=7.6)
    ax2.set_title("(b) Exp. 22: Native Qwen2.5-0.5B CPT", pad=18)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.45)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=6.4)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig4_scaleup_and_cpt.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig5():
    """Show the seed-level uncertainty on each clean target and the tolerance."""
    path = REPO / "experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/margins.json"
    margins = json.loads(path.read_text())
    rows = [*margins["primary"], margins["hardware_sensitivity"]]
    fig, ax = plt.subplots(figsize=(6.45, 1.78))
    ax.grid(True)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.axvline(0, color=OI["gray"], lw=1.0)
    threshold = rows[0]["null"]
    ax.axvline(threshold, color=OI["vermillion"], lw=1.3, ls="--")
    ax.text(threshold, 2.54, "Tolerance", color=OI["vermillion"], ha="center", fontsize=8)
    ax.text(0, 2.54, "Equal loss", color=OI["gray"], ha="center", fontsize=8)
    for i, row in enumerate(rows):
        y = 2 - i
        left, right = row["ci95"]
        color = OI["blue"] if i < 2 else "#5D6871"
        ax.plot(row["per_seed"], [y + .21] * 5, "o", ms=3.6, mfc="white", mec=color, mew=.85)
        ax.plot([left, right], [y, y], "|-", color=color, lw=1.7, ms=7)
        ax.plot(row["mean"], y, "D", color=color, ms=5.1)
    ax.set_yticks([2.1, 1.1, .1], ["PubMed", "Legal", "Legal repeat"])
    ax.set_ylim(-.45, 2.97)
    ax.set_xticks([-.008, -.005, -.002, 0, .002, .005, .008])
    ax.set_xlim(-.00855, .00855)
    ax.set_xlabel("Held-out loss, gzip minus DSIR (nats/token)     •     Negative favors gzip")
    for side in ["left", "right", "top"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=.2)
    fig.savefig(FIG_DIR / "fig5_clean_margins.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all 5 vector PDF figures in", FIG_DIR)
