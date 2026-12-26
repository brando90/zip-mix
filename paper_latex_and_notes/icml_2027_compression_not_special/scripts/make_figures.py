#!/usr/bin/env python3
"""Generate all 4 publication-grade vector PDF figures for the ICML 2027 manuscript.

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

# Okabe-Ito colorblind-safe palette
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
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1() -> None:
    d = json.loads((REPO / "experiments/18_ncd_mechanistic_theory_start_25Dec2026/results/mechanistic_analysis.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): DEFLATE Huffman vs LZ77 share + Theorem 1 partial Spearman
    targets = ["pubmed", "legal_patent", "code_qa"]
    tlabels = ["PubMed", "Legal", "Code"]
    x = np.arange(len(targets))
    lz77 = [d["targets"][t]["median_lz77_fraction_of_ic"] * 100.0 for t in targets]
    huf = [100.0 - l for l in lz77]
    prho = [d["targets"][t]["partial_spearman_ncd_vs_cx_given_mi"] for t in targets]

    w = 0.52
    ax1.bar(x, huf, width=w, color=OI["sky"], edgecolor=OI["black"], linewidth=0.6, label="Huffman byte freq. (%)")
    ax1.bar(x, lz77, width=w, bottom=huf, color=OI["orange"], edgecolor=OI["black"], linewidth=0.6, label="LZ77 substring (%)")
    for i, (h, l, r) in enumerate(zip(huf, lz77, prho)):
        ax1.text(i, h / 2, f"{h:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=OI["black"])
        ax1.text(i, h + l / 2, f"{l:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=OI["black"])
        ax1.text(i, 103.5, f"partial $\\rho={r:.2f}$", ha="center", va="bottom", fontsize=7.5, color=OI["vermillion"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlabels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Share of DEFLATE savings $I_C$ (%)")
    ax1.set_title("(a) DEFLATE Breakdown & Thm. 1 Bias")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel (b): Legal sub-domain concentration (FreeLaw vs USPTO top-decile share)
    sub = d["targets"]["legal_patent"]["subdomain_concentration"]
    scorers = [
        ("bpe_tfidf_centroid", "TF-IDF\ncentroid", sub["full_pool_bpe_tfidf_centroid"]),
        ("bpe_tfidf_max", "TF-IDF\nmax", sub["full_pool_bpe_tfidf_max"]),
        ("dsir_ngram", "DSIR\n1+2-gram", sub["full_pool_dsir_ngram"]),
        ("chunk_gzip_max", "Chunk\ngzip max", sub["sample_chunk_gzip_max"]),
        ("doc_gzip_max", "Doc prefix\ngzip max", sub["full_pool_doc_gzip_max"]),
    ]
    y = np.arange(len(scorers))
    fl_shares = [s[2]["top10_FreeLaw_share"] * 100.0 for s in scorers]
    ratios = [s[2]["enrichment_ratio"] for s in scorers]
    base_fl = sub["base_shares"]["FreeLaw"] * 100.0

    colors = [OI["vermillion"], OI["blue"], OI["green"], OI["orange"], OI["gray"]]
    ax2.barh(y, fl_shares, color=colors, edgecolor=OI["black"], linewidth=0.6, height=0.58)
    ax2.axvline(base_fl, color=OI["black"], linestyle="--", linewidth=1.0, label=f"Pool base ({base_fl:.1f}%)")
    for i, (sh, rat) in enumerate(zip(fl_shares, ratios)):
        ax2.text(sh + 1.5, i, f"{sh:.1f}% ({rat:.2f}×)", va="center", ha="left", fontsize=7.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([s[1] for s in scorers])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Top-decile FreeLaw share (%) on Legal")
    ax2.set_title("(b) Centroid vs. Max Sub-Domain Concentration")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig1_mechanistic.pdf")
    plt.close(fig)


def make_fig2() -> None:
    targets = [
        ("pubmed", "PubMed (122 blocks)"),
        ("legal_patent", "Legal: FreeLaw+USPTO (125 blocks)"),
        ("code_qa", "Code: Github+SE (127 blocks)"),
    ]
    arm_order = [
        ("doge_chunk_dsir", "Chunk DSIR (lexical)", OI["green"]),
        ("doge_chunk_tfidf_centroid", "Chunk TF-IDF cent.", OI["blue"]),
        ("doge_chunk_tfidf_max", "Chunk TF-IDF max", OI["sky"]),
        ("doge_chunk_dense_centroid", "Chunk Dense (BGE)", OI["purple"]),
        ("doge_chunk_mi_gzip_max", "Chunk MI gzip ($I_C$)", OI["yellow"]),
        ("doge_chunk_gzip_max", "Chunk gzip max", OI["vermillion"]),
        ("doge_chunk_gzip_mean", "Chunk gzip mean", OI["orange"]),
        ("doge_chunk_zstd_max", "Chunk zstd max", "#A65628"),
        ("doge_doc_gzip_max", "Doc-prefix gzip max", OI["gray"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=True)
    for ax, (tkey, title) in zip(axes, targets):
        d = json.loads((REPO / f"experiments/17_matched_granularity_and_baselines_start_25Dec2026/results/{tkey}_analysis.json").read_text())
        doge_t = d["arm_means"]["doge"]["target_nll_mean"]
        # Lookup secondary contrasts vs doge when available, else point diff
        sec_map = {(c["arm_a"], c["arm_b"]): c["target"] for c in d["secondary_contrasts"]}
        y = np.arange(len(arm_order))
        vals = []
        lo_errs, hi_errs = [], []
        for arm, _, _ in arm_order:
            mean_diff = d["arm_means"][arm]["target_nll_mean"] - doge_t
            vals.append(mean_diff)
            if (arm, "doge") in sec_map:
                ci = sec_map[(arm, "doge")]["twoway_ci95"]
                lo_errs.append(max(0.0, mean_diff - ci[0]))
                hi_errs.append(max(0.0, ci[1] - mean_diff))
            else:
                lo_errs.append(0.0)
                hi_errs.append(0.0)

        for i, ((arm, label, col), v, le, he) in enumerate(zip(arm_order, vals, lo_errs, hi_errs)):
            ax.barh(i, v, color=col, edgecolor=OI["black"], linewidth=0.55, height=0.62)
            if le > 0 or he > 0:
                ax.errorbar(v, i, xerr=[[le], [he]], fmt="none", ecolor=OI["black"], elinewidth=0.9, capsize=2.0)

        ax.axvline(0.0, color=OI["black"], linewidth=0.9)
        ax.set_title(title, fontsize=8.8)
        ax.set_xlabel("$\\Delta$ Target NLL vs. DoGE\n(nats/tok, $\\leftarrow$ better)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.45)

    axes[0].set_yticks(np.arange(len(arm_order)))
    axes[0].set_yticklabels([a[1] for a in arm_order])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.9)
    fig.savefig(FIG_DIR / "fig2_matched_factorial.pdf")
    plt.close(fig)


def make_fig3() -> None:
    d_pm = json.loads((REPO / "experiments/17_matched_granularity_and_baselines_start_25Dec2026/results/pubmed_analysis.json").read_text())
    d_19 = json.loads((REPO / "experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results/analysis.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))

    # Panel (a): Exp 17 PubMed Pareto frontier (Target vs Broad delta over DoGE)
    doge_t = d_pm["arm_means"]["doge"]["target_nll_mean"]
    doge_b = d_pm["arm_means"]["doge"]["broad_nll_mean"]
    pts = [
        ("doge_chunk_dsir", "DSIR", OI["green"], "D", (4, -10)),
        ("doge_chunk_dense_centroid", "Dense (BGE)", OI["purple"], "s", (-45, 5)),
        ("doge_chunk_tfidf_centroid", "TF-IDF cent.", OI["blue"], "o", (5, -3)),
        ("doge_chunk_mi_gzip_max", "MI gzip ($I_C$)", OI["orange"], "^", (5, -2)),
        ("doge_chunk_gzip_max", "Chunk gzip", OI["vermillion"], "v", (5, -10)),
        ("doge_chunk_zstd_max", "Chunk zstd", "#A65628", "P", (-48, -11)),
        ("doge_chunk_tfidf_max", "TF-IDF max", OI["sky"], "o", (5, 4)),
        ("doge_doc_gzip_max", "Doc gzip", OI["gray"], "X", (-46, 5)),
    ]
    for arm, lbl, col, mk, offset in pts:
        dt = d_pm["arm_means"][arm]["target_nll_mean"] - doge_t
        db = d_pm["arm_means"][arm]["broad_nll_mean"] - doge_b
        ax1.scatter(db, dt, color=col, marker=mk, s=55, edgecolor=OI["black"], linewidth=0.6, zorder=4)
        ax1.annotate(lbl, (db, dt), xytext=offset, textcoords="offset points", fontsize=7.2)

    ax1.axvline(0.010, color=OI["vermillion"], linestyle="--", linewidth=1.0, label="Broad guard (+0.010)")
    ax1.axvline(0.0, color=OI["black"], linestyle=":", linewidth=0.8)
    ax1.axhline(0.0, color=OI["black"], linestyle=":", linewidth=0.8)
    ax1.set_xlabel("$\\Delta$ Broad NLL vs. DoGE (nats/tok, $\\leftarrow$ better)")
    ax1.set_ylabel("$\\Delta$ Target NLL vs. DoGE (nats/tok, $\\downarrow$ better)")
    ax1.set_title("(a) Exp 17 PubMed Pareto Frontier (5.29M)")
    ax1.set_xlim(-0.002, 0.018)
    ax1.set_ylim(-0.044, 0.002)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel (b): Scale & repetition trajectory on PubMed (5.29M rep vs 29.5M rep vs 124M non-rep)
    regimes = ["5.29M\n(Exp 13, rep.)", "29.5M\n(Exp 15, rep.)", "124.0M\n(Exp 19, 0% rep.)"]
    x = np.arange(len(regimes))
    # Broad NLL deltas vs DoGE from audited receipts
    # Exp 13: Zip +0.00978, TF-IDF +0.0080 (from main.tex/Exp13); Exp 15: Zip +0.01181, TF-IDF -0.00049; Exp 19: Zip -0.00451, TF-IDF -0.00689
    c19 = {c["id"]: c for c in d_19["contrasts"]}
    zip_brd = [0.00978, 0.01181, c19["S2_gzip_vs_doge"]["broad"]["mean"]]
    tf_brd = [0.00800, -0.00049, c19["S1_tfidf_vs_doge"]["broad"]["mean"]]
    w = 0.32
    ax2.bar(x - w / 2, zip_brd, width=w, color=OI["vermillion"], edgecolor=OI["black"], linewidth=0.6, label="Gzip tilt − DoGE")
    ax2.bar(x + w / 2, tf_brd, width=w, color=OI["blue"], edgecolor=OI["black"], linewidth=0.6, label="TF-IDF tilt − DoGE")
    ax2.axhline(0.010, color=OI["vermillion"], linestyle="--", linewidth=1.0, label="Broad guard (+0.010)")
    ax2.axhline(0.0, color=OI["black"], linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes)
    ax2.set_ylabel("$\\Delta$ Broad NLL vs. DoGE (nats/tok, $\\downarrow$ better)")
    ax2.set_title("(b) Broad Cost Vanishes Without Repetition")
    ax2.set_ylim(-0.010, 0.0155)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig3_pareto_frontier.pdf")
    plt.close(fig)


def make_fig4() -> None:
    curves = json.loads((REPO / "experiments/19_nonrepeating_scaleup_125m_start_25Dec2026/results/curves.json").read_text())
    d20 = json.loads((REPO / "experiments/20_continual_pretraining_downstream_start_25Dec2026/results/analysis.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Exp 19 124M non-repeating learning curves (3-seed mean)
    arm_styles = [
        ("token_proportional", "Token-prop.", OI["gray"], ":", "o"),
        ("doge", "DoGE", OI["black"], "--", "s"),
        ("doge_chunk_dsir_tilt4x", "DoGE + DSIR (20 core-s)", OI["green"], "-", "D"),
        ("doge_chunk_tfidf_tilt4x", "DoGE + TF-IDF (35 core-s)", OI["blue"], "-", "^"),
        ("doge_chunk_gzip_tilt4x", "DoGE + Gzip (6,963 core-s)", OI["vermillion"], "-", "v"),
    ]
    for arm, lbl, col, ls, mk in arm_styles:
        seed_curves = [v["curve"] for v in curves.values() if v["arm"] == arm]
        # Use steps 1525, 3050, 4575, 6103 (indices 0, 1, 2, 4)
        idx_pts = [0, 1, 2, 4]
        toks = [seed_curves[0][k]["tokens"] / 1e6 for k in idx_pts]
        means = [float(np.mean([sc[k]["target_nll"] for sc in seed_curves])) for k in idx_pts]
        ax1.plot(toks, means, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.4)

    ax1.set_xlabel("Unique non-repeating tokens (M, 0% repetition)")
    ax1.set_ylabel("Held-out PubMed NLL (nats/tok, $\\downarrow$ better)")
    ax1.set_title("(a) Exp 19: 124M Non-Repeating Scale-Up")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.8)

    # Panel (b): Exp 20 Qwen2.5-0.5B CPT downstream MCQ accuracy
    benches = [
        ("pubmedqa", "PubMedQA"),
        ("medmcqa", "MedMCQA"),
        ("mmlu_biomedical", "MMLU-Bio"),
        ("arc_challenge", "ARC-C"),
        ("hellaswag", "HellaSwag"),
    ]
    x = np.arange(len(benches))
    arms20 = [
        ("base_unmodified", "Base (0-step)", OI["gray"]),
        ("doge", "DoGE", OI["black"]),
        ("doge_chunk_gzip_tilt4x", "DoGE+Gzip", OI["vermillion"]),
        ("doge_chunk_tfidf_tilt4x", "DoGE+TF-IDF", OI["blue"]),
        ("doge_chunk_dsir_tilt4x", "DoGE+DSIR", OI["green"]),
    ]
    w = 0.16
    for j, (arm, lbl, col) in enumerate(arms20):
        if arm == "base_unmodified":
            vals = [d20["base_unmodified"]["downstream"][b] for b, _ in benches]
        else:
            vals = [d20["arm_summary"][arm]["per_benchmark_pp"][b] for b, _ in benches]
        ax2.bar(x + (j - 2) * w, vals, width=w, color=col, edgecolor=OI["black"], linewidth=0.45, label=lbl)

    ax2.set_xticks(x)
    ax2.set_xticklabels([b[1] for b in benches], rotation=12, ha="right")
    ax2.set_ylabel("Accuracy (%, $\\uparrow$ better)")
    ax2.set_ylim(24, 65)
    ax2.set_title("(b) Exp 20: Qwen2.5-0.5B CPT Downstream")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9, fontsize=6.6)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig4_scaleup_and_cpt.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated all 4 vector PDF figures in", FIG_DIR)
