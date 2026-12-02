#!/usr/bin/env python3
"""Analysis and frontier plot builder for Experiment 08 (dose-response + target-vs-broad tradeoff frontier).

Reuses 20,000-draw paired-seed bootstrap/sign-flip functions from Exp 04 expt_v3/analyze.py and
holm_adjust from Exp 04 expt_v2/analyze.py. Calls ax.grid(True) on every subplot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import importlib.util

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "experiments" / "04_validation_guided_zipmix" / "expt_v2"
V3_DIR = ROOT / "experiments" / "04_validation_guided_zipmix" / "expt_v3"


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_v2_train = _load_mod("_exp04_v2_train", V2_DIR / "train.py")
_v3_analyze = _load_mod("_exp04_v3_analyze", V3_DIR / "analyze.py")

atomic_json = _v2_train.atomic_json
atomic_write = _v2_train.atomic_write
sha256 = _v2_train.sha256
BOOTSTRAP_DRAWS = _v3_analyze.BOOTSTRAP_DRAWS
evaluate_confirmatory_gate = _v3_analyze.evaluate_confirmatory_gate
fmt_boot = _v3_analyze.fmt_boot
mean_interval = _v3_analyze.mean_interval
paired_summary = _v3_analyze.paired_summary

Q8A_ARMS = [
    "token_proportional",
    "tilt_2x",
    "within_domain_conditional",
    "tilt_8x",
    "tilt_16x",
    "tilt_4x_shuffled",
]

Q8B_FRONTIER_ARMS = [
    "token_proportional",
    "mix_db_025",
    "mix_db_050",
    "mix_db_075",
    "zipmix_domain_bin",
]


def holm_adjust(p_values: dict[str, float | None]) -> dict[str, float | None]:
    present = [(k, v) for k, v in p_values.items() if v is not None]
    adjusted = dict.fromkeys(p_values)
    running = 0.0
    m = len(p_values)
    for rank, (name, value) in enumerate(sorted(present, key=lambda item: item[1])):
        running = max(running, (m - rank) * float(value))
        adjusted[name] = min(1.0, float(running))
    return adjusted


def evaluate_q8a_gate(q8a_contrasts: dict, q8a_broad: dict, expected_seeds: int, q8a_complete_runs: int) -> dict:
    if q8a_complete_runs < len(Q8A_ARMS) * expected_seeds:
        return {
            "verdict": "NOT_ESTABLISHED",
            "reason": f"incomplete Q8a runs ({q8a_complete_runs}/{len(Q8A_ARMS) * expected_seeds}); failed/missing runs remain in denominator",
            "complete_denominator": False,
        }
    shuf_c = q8a_contrasts["within_domain_conditional_minus_tilt_4x_shuffled"]
    dose_names = [
        "tilt_2x_minus_token_proportional",
        "within_domain_conditional_minus_token_proportional",
        "tilt_8x_minus_token_proportional",
        "tilt_16x_minus_token_proportional",
    ]
    shuf_pass = (
        shuf_c["mean"] is not None
        and shuf_c["mean"] <= -0.015
        and shuf_c["ci95_boot20k"] is not None
        and shuf_c["ci95_boot20k"][1] < 0.0
        and shuf_c.get("p_value_holm") is not None
        and shuf_c["p_value_holm"] < 0.05
    )
    any_dose_pass = any(
        q8a_contrasts[k]["mean"] is not None
        and q8a_contrasts[k]["mean"] < 0.0
        and q8a_contrasts[k]["ci95_boot20k"] is not None
        and q8a_contrasts[k]["ci95_boot20k"][1] < 0.0
        and q8a_contrasts[k].get("p_value_holm") is not None
        and q8a_contrasts[k]["p_value_holm"] < 0.05
        and q8a_broad[k]["mean"] <= 0.010
        for k in dose_names
    )
    if shuf_pass and any_dose_pass:
        return {
            "verdict": "SUPPORTED",
            "reason": (
                f"{q8a_complete_runs}/{len(Q8A_ARMS) * expected_seeds} Q8a runs complete; within_domain_conditional - tilt_4x_shuffled = {shuf_c['mean']:+.5f} "
                f"(Holm p={shuf_c['p_value_holm']:.5g}) and >=1 tilt dose beats token_proportional at Holm p<0.05 without broad regression"
            ),
            "complete_denominator": True,
        }
    if shuf_c["mean"] >= 0.0 or all(q8a_contrasts[k]["mean"] >= 0.0 for k in dose_names):
        return {
            "verdict": "NOT_SUPPORTED",
            "reason": f"{q8a_complete_runs}/{len(Q8A_ARMS) * expected_seeds} Q8a runs complete; shuf contrast mean={shuf_c['mean']:+.5f} or no negative dose response",
            "complete_denominator": True,
        }
    return {
        "verdict": "NOT_ESTABLISHED",
        "reason": f"{q8a_complete_runs}/{len(Q8A_ARMS) * expected_seeds} Q8a runs complete; shuf contrast mean={shuf_c['mean']:+.5f} (Holm p={shuf_c.get('p_value_holm')})",
        "complete_denominator": True,
    }


def evaluate_q8b_gate(records: dict, seeds: list[int], t_split: str, b_split: str) -> dict:
    req_arms = Q8B_FRONTIER_ARMS + ["mix_db_050_tilt4x", "doge"]
    done_runs = sum((a, s) in records for a in req_arms for s in seeds)
    total_req = len(req_arms) * len(seeds)
    if done_runs < total_req or len(seeds) < 2:
        return {
            "verdict": "NOT_ESTABLISHED",
            "reason": f"incomplete Q8b runs ({done_runs}/{total_req}, paired_seeds={len(seeds)}); >=2 complete seeds required for bootstrap CI",
            "complete_denominator": False,
        }
    tok_t = {s: records[("token_proportional", s)]["metrics"][t_split]["nll"] for s in seeds}
    tok_b = {s: records[("token_proportional", s)]["metrics"][b_split]["nll"] for s in seeds}
    db_t = {s: records[("zipmix_domain_bin", s)]["metrics"][t_split]["nll"] for s in seeds}
    db_b = {s: records[("zipmix_domain_bin", s)]["metrics"][b_split]["nll"] for s in seeds}
    m50_t = {s: records[("mix_db_050", s)]["metrics"][t_split]["nll"] for s in seeds}
    m50_b = {s: records[("mix_db_050", s)]["metrics"][b_split]["nll"] for s in seeds}
    cand_t = {s: records[("mix_db_050_tilt4x", s)]["metrics"][t_split]["nll"] for s in seeds}
    cand_b = {s: records[("mix_db_050_tilt4x", s)]["metrics"][b_split]["nll"] for s in seeds}

    cand_vs_tok_t = paired_summary(cand_t, tok_t, seeds, rng_offset=501)
    cand_vs_tok_b = paired_summary(cand_b, tok_b, seeds, rng_offset=502)
    db_vs_tok_t = paired_summary(db_t, tok_t, seeds, rng_offset=503)
    db_vs_tok_b = paired_summary(db_b, tok_b, seeds, rng_offset=504)

    chord_t = {s: 0.5 * (tok_t[s] + db_t[s]) for s in seeds}
    chord_b = {s: 0.5 * (tok_b[s] + db_b[s]) for s in seeds}
    convex_t = paired_summary(m50_t, chord_t, seeds, rng_offset=505)
    convex_b = paired_summary(m50_b, chord_b, seeds, rng_offset=506)

    g_db = -db_vs_tok_t["mean"]
    g_cand = -cand_vs_tok_t["mean"]
    r_db = db_vs_tok_b["mean"]
    r_cand = cand_vs_tok_b["mean"]
    target_retained_frac = float(g_cand / g_db) if g_db > 0 else None
    broad_reg_ratio = float(r_cand / r_db) if r_db > 0 else None

    cond1 = (
        g_db > 0
        and target_retained_frac is not None
        and target_retained_frac >= 0.65
        and cand_vs_tok_t["ci95_boot20k"] is not None
        and cand_vs_tok_t["ci95_boot20k"][1] < -0.20
        and cand_vs_tok_t["p_value_sign_test"] is not None
        and cand_vs_tok_t["p_value_sign_test"] < 0.05
    )
    cond2 = (
        r_db > 0
        and broad_reg_ratio is not None
        and broad_reg_ratio <= 0.35
        and r_cand <= 0.085
    )
    cond3 = (
        convex_t["mean"] < 0.0
        and convex_t["p_value_sign_test"] < 0.05
        and convex_b["mean"] < 0.0
        and convex_b["p_value_sign_test"] < 0.05
    )
    metrics_out = {
        "complete_denominator": True,
        "target_gain_retained_fraction": target_retained_frac,
        "broad_regression_fraction_of_db": broad_reg_ratio,
        "mix_db_050_tilt4x_minus_token_proportional_target": cand_vs_tok_t,
        "mix_db_050_tilt4x_minus_token_proportional_broad": cand_vs_tok_b,
        "midpoint_minus_linear_chord_target": convex_t,
        "midpoint_minus_linear_chord_broad": convex_b,
    }
    if cond1 and cond2 and cond3:
        return {
            "verdict": "SUPPORTED",
            "reason": (
                f"56/56 Q8b runs complete; mix_db_050_tilt4x retains {target_retained_frac*100:.1f}% target gain "
                f"with {broad_reg_ratio*100:.1f}% of broad regression ({r_cand:+.5f} nats), and midpoint strictly beats linear chord"
            ),
            **metrics_out,
        }
    if convex_t["mean"] >= 0.0 or convex_b["mean"] >= 0.0 or (broad_reg_ratio is not None and broad_reg_ratio > 0.60):
        return {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                f"56/56 Q8b runs complete; chord_t={convex_t['mean']:+.5f}, chord_b={convex_b['mean']:+.5f}, "
                f"broad_reg_ratio={broad_reg_ratio}"
            ),
            **metrics_out,
        }
    return {
        "verdict": "NOT_ESTABLISHED",
        "reason": (
            f"56/56 Q8b runs complete; retained_target={target_retained_frac}, broad_reg_ratio={broad_reg_ratio}, "
            f"chord_t={convex_t['mean']:+.5f} (p={convex_t['p_value_sign_test']}), chord_b={convex_b['mean']:+.5f} (p={convex_b['p_value_sign_test']})"
        ),
        **metrics_out,
    }


def plot_dose_and_frontier(summary: dict, output_dir: Path):
    t_key = "fresh_target_nll" if "fresh_target" in summary["available_splits"] else "target_nll"
    b_key = "fresh_broad_nll" if "fresh_broad" in summary["available_splits"] else "broad_nll"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax0, ax1 = axes

    # Panel A: Dose-response at fixed (domain, bin) exposure
    doses = [
        ("token_proportional", 1),
        ("tilt_2x", 2),
        ("within_domain_conditional", 4),
        ("tilt_8x", 8),
        ("tilt_16x", 16),
    ]
    xs, ys, ylo, yhi = [], [], [], []
    for arm, k in doses:
        if arm in summary["arms"] and summary["arms"][arm][t_key]["mean"] is not None:
            row = summary["arms"][arm][t_key]
            xs.append(k)
            ys.append(row["mean"])
            if row["ci95_boot20k"]:
                ylo.append(row["mean"] - row["ci95_boot20k"][0])
                yhi.append(row["ci95_boot20k"][1] - row["mean"])
            else:
                ylo.append(0.0)
                yhi.append(0.0)
    if xs:
        ax0.errorbar(xs, ys, yerr=[ylo, yhi], marker="o", capsize=4, linewidth=1.8, label="Aligned within-stratum rank tilt")
        ax0.set_xscale("log", base=2)
        ax0.set_xticks([1, 2, 4, 8, 16])
        ax0.set_xticklabels(["1x (tok)", "2x", "4x (wdc)", "8x", "16x"])
    if "tilt_4x_shuffled" in summary["arms"] and summary["arms"]["tilt_4x_shuffled"][t_key]["mean"] is not None:
        sh = summary["arms"]["tilt_4x_shuffled"][t_key]
        ax0.scatter([4], [sh["mean"]], marker="X", s=80, color="tab:red", zorder=4, label="4x shuffled control (same N_eff)")
    ax0.set_xlabel("Within-Stratum Rank-Tilt Ratio K (Fixed Joint Domain x Bin Mass)")
    ax0.set_ylabel("Held-Out Target NLL (nats/token, lower is better)")
    ax0.set_title("Q8a: Within-Stratum Rank-Tilt Dose-Response")
    ax0.grid(True, alpha=0.35)
    ax0.legend(fontsize=8)

    # Panel B: Target-vs-Broad NLL frontier next to DoGE
    fx, fy, flabels = [], [], []
    for arm in Q8B_FRONTIER_ARMS:
        if arm in summary["arms"] and summary["arms"][arm][b_key]["mean"] is not None:
            fx.append(summary["arms"][arm][b_key]["mean"])
            fy.append(summary["arms"][arm][t_key]["mean"])
            flabels.append(arm)
    if fx:
        ax1.plot(fx, fy, marker="o", linewidth=1.8, label="Convex mix: (1-lambda)*tok + lambda*zipmix_db")
        if len(fx) >= 2:
            ax1.plot([fx[0], fx[-1]], [fy[0], fy[-1]], linestyle="--", color="gray", alpha=0.7, label="Linear chord (lambda=0..1)")
        for x, y, lb in zip(fx, fy, flabels):
            short = {"token_proportional": "0.0", "mix_db_025": "0.25", "mix_db_050": "0.50", "mix_db_075": "0.75", "zipmix_domain_bin": "1.0"}[lb]
            ax1.annotate(short, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    for extra_arm, marker, color in [
        ("mix_db_050_tilt4x", "*", "tab:purple"),
        ("within_domain_conditional", "s", "tab:orange"),
        ("doge", "D", "tab:green"),
    ]:
        if extra_arm in summary["arms"] and summary["arms"][extra_arm][b_key]["mean"] is not None:
            ax1.scatter(
                [summary["arms"][extra_arm][b_key]["mean"]],
                [summary["arms"][extra_arm][t_key]["mean"]],
                marker=marker,
                s=90,
                color=color,
                zorder=4,
                label=extra_arm,
            )
    ax1.set_xlabel("Held-Out Broad NLL (nats/token, lower is better)")
    ax1.set_ylabel("Held-Out Target NLL (nats/token, lower is better)")
    ax1.set_title("Q8b: Target-vs-Broad NLL Frontier Next to Compact DoGE")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=8)

    fig.tight_layout()
    png_path = output_dir / "exp08_dose_and_frontier.png"
    pdf_path = output_dir / "exp08_dose_and_frontier.pdf"
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {
        "png": png_path.name,
        "pdf": pdf_path.name,
        "axes_grid_checked": [
            bool(ax0.xaxis._major_tick_kw.get("gridOn", False)),
            bool(ax1.xaxis._major_tick_kw.get("gridOn", False)),
        ],
    }


def analyze(output_dir: Path, write_plots: bool = True) -> dict:
    output_dir = Path(output_dir)
    frozen = json.loads((output_dir / "frozen_config.json").read_text())
    cfg = frozen["config"]
    manifest = json.loads((output_dir / "manifest.json").read_text())
    if manifest["fingerprint"] != frozen["fingerprint"]:
        raise ValueError("frozen configuration and manifest differ")
    expected_pairs = {(a, s) for a in cfg["arms"] for s in cfg["seeds"]}
    actual_pairs = [(c["arm"], c["seed"]) for c in manifest["cells"]]
    if len(actual_pairs) != len(set(actual_pairs)) or set(actual_pairs) != expected_pairs or manifest["expected_cells"] != len(expected_pairs):
        raise ValueError("manifest does not enumerate exact frozen method x seed matrix")

    records = {}
    counts = {st: 0 for st in ("pending", "running", "complete", "failed", "interrupted")}
    available_splits = ["target", "broad"]
    for cell in manifest["cells"]:
        counts[cell["status"]] = counts.get(cell["status"], 0) + 1
        if cell["status"] != "complete":
            continue
        directory = output_dir / f"{cell['arm']}_seed{cell['seed']}"
        result = json.loads((directory / "metrics.json").read_text())
        if (
            result["status"] != "complete"
            or result["fingerprint"] != frozen["fingerprint"]
            or result["arm"] != cell["arm"]
            or result["seed"] != cell["seed"]
            or result["heldout_nll_sha256"] != sha256(directory / "heldout_nll.npz")
        ):
            raise ValueError(f"invalid result binding for {directory}")
        if result["stages"]["final"]["optimizer_tokens"] != cfg["final_steps"] * cfg["batch_size"] * cfg["seq_len"]:
            raise ValueError(f"final training budget mismatch for {directory}")
        cell_splits = ["target", "broad"]
        if "fresh_target" in result["metrics"] and "fresh_broad" in result["metrics"]:
            cell_splits = ["target", "broad", "fresh_target", "fresh_broad"]
            if "fresh_target" not in available_splits:
                available_splits = ["target", "broad", "fresh_target", "fresh_broad"]
        with np.load(directory / "heldout_nll.npz", allow_pickle=False) as losses:
            for split in cell_splits:
                nll, domains = losses[f"{split}_nll"], losses[f"{split}_domain"]
                recorded = result["metrics"][split]
                if not len(nll) or len(nll) != recorded["examples"] or not np.isfinite(nll).all():
                    raise ValueError(f"invalid per-example held-out losses for {split}")
                domain_means = [float(nll[domains == d].mean()) for d in np.unique(domains)]
                for key, value in (("nll", nll.mean()), ("domain_macro_nll", np.mean(domain_means)), ("worst_domain_nll", max(domain_means))):
                    if not np.isclose(recorded[key], value, atol=1e-10, rtol=1e-10):
                        raise ValueError(f"aggregate {key} differs from saved losses")
        records[(cell["arm"], cell["seed"])] = result

    t_split = "fresh_target" if "fresh_target" in available_splits else "target"
    b_split = "fresh_broad" if "fresh_broad" in available_splits else "broad"

    summaries = {}
    for idx, arm in enumerate(cfg["arms"]):
        summaries[arm] = {}
        for s_idx, split in enumerate(available_splits):
            vals = [
                records[(arm, seed)]["metrics"][split]["nll"]
                for seed in cfg["seeds"]
                if (arm, seed) in records and split in records[(arm, seed)]["metrics"]
            ]
            summaries[arm][f"{split}_nll"] = mean_interval(vals, rng_offset=100 * idx + s_idx)

    def pair_split(cand: str, base: str, sp: str, off: int):
        c_map = {s: records[(cand, s)]["metrics"][sp]["nll"] for s in cfg["seeds"] if (cand, s) in records}
        b_map = {s: records[(base, s)]["metrics"][sp]["nll"] for s in cfg["seeds"] if (base, s) in records}
        return paired_summary(c_map, b_map, cfg["seeds"], rng_offset=off)

    # Q8a family (m=5)
    q8a_pairs = [
        ("tilt_2x_minus_token_proportional", "tilt_2x", "token_proportional"),
        ("within_domain_conditional_minus_token_proportional", "within_domain_conditional", "token_proportional"),
        ("tilt_8x_minus_token_proportional", "tilt_8x", "token_proportional"),
        ("tilt_16x_minus_token_proportional", "tilt_16x", "token_proportional"),
        ("within_domain_conditional_minus_tilt_4x_shuffled", "within_domain_conditional", "tilt_4x_shuffled"),
    ]
    q8a_target, q8a_broad = {}, {}
    for idx, (label, cand, base) in enumerate(q8a_pairs):
        if cand in cfg["arms"] and base in cfg["arms"]:
            q8a_target[label] = pair_split(cand, base, t_split, 1000 + idx)
            q8a_broad[label] = pair_split(cand, base, b_split, 1100 + idx)
    holm_q8a = holm_adjust({k: v["p_value_sign_test"] for k, v in q8a_target.items()})
    for k, hp in holm_q8a.items():
        q8a_target[k]["p_value_holm"] = hp

    complete = counts.get("complete", 0) == len(expected_pairs)
    primary_key = "within_domain_conditional_minus_tilt_4x_shuffled"
    primary_gate = (
        evaluate_confirmatory_gate(
            q8a_target[primary_key],
            q8a_broad[primary_key],
            len(cfg["seeds"]),
            full_matrix_complete=complete,
        )
        if primary_key in q8a_target and primary_key in q8a_broad
        else {"verdict": "NOT_ESTABLISHED", "reason": "missing primary arms", "complete_denominator": False}
    )

    q8a_done = sum((a, s) in records for a in Q8A_ARMS if a in cfg["arms"] for s in cfg["seeds"])
    q8a_gate = evaluate_q8a_gate(q8a_target, q8a_broad, len(cfg["seeds"]), q8a_done) if len(q8a_target) == 5 else {"verdict": "NOT_ESTABLISHED", "reason": "subset config", "complete_denominator": False}

    # Q8b frontier & DoGE comparisons
    q8b_static_arms = Q8B_FRONTIER_ARMS + ["mix_db_050_tilt4x"]
    q8b_gate = evaluate_q8b_gate(records, cfg["seeds"], t_split, b_split) if set(q8b_static_arms + ["doge"]) <= set(cfg["arms"]) else {"verdict": "NOT_ESTABLISHED", "reason": "subset config", "complete_denominator": False}
    vs_tok_target, vs_tok_broad, vs_doge_target, vs_doge_broad = {}, {}, {}, {}
    for idx, arm in enumerate(cfg["arms"]):
        if arm != "token_proportional" and "token_proportional" in cfg["arms"]:
            vs_tok_target[arm] = pair_split(arm, "token_proportional", t_split, 2000 + idx)
            vs_tok_broad[arm] = pair_split(arm, "token_proportional", b_split, 2100 + idx)
        if arm != "doge" and "doge" in cfg["arms"]:
            vs_doge_target[arm] = pair_split(arm, "doge", t_split, 2200 + idx)
            vs_doge_broad[arm] = pair_split(arm, "doge", b_split, 2300 + idx)

    # m=6 Holm adjustment across the 6 Q8b frontier points vs DoGE (per PROTOCOL.md §3)
    doge_frontier_arms = [a for a in q8b_static_arms if a in vs_doge_target]
    if doge_frontier_arms:
        holm_doge_t = holm_adjust({a: vs_doge_target[a]["p_value_sign_test"] for a in doge_frontier_arms})
        holm_doge_b = holm_adjust({a: vs_doge_broad[a]["p_value_sign_test"] for a in doge_frontier_arms})
        for a in doge_frontier_arms:
            vs_doge_target[a]["p_value_holm_m6"] = holm_doge_t[a]
            vs_doge_broad[a]["p_value_holm_m6"] = holm_doge_b[a]

    recovered = sum(c.get("recoveries", 0) > 0 for c in manifest["cells"])
    clean = complete and recovered == 0
    runtime_dev = frozen.get("runtime", {}).get("device", cfg["device"])
    harness_desc = f"custom PyTorch train.py on {runtime_dev} ({cfg['device']}, {cfg['precision']}); CausalLM d_model={cfg['d_model']}, n_layers={cfg['n_layers']}"

    summary = {
        "fingerprint": frozen["fingerprint"],
        "harness": harness_desc,
        "config_arms": cfg["arms"],
        "expected_seeds": len(cfg["seeds"]),
        "seeds": cfg["seeds"],
        "expected_cells": len(expected_pairs),
        "counts": counts,
        "full_matrix_complete": complete,
        "full_clean_matrix": clean,
        "cells_with_recovery": recovered,
        "available_splits": available_splits,
        "primary_target_split": t_split,
        "primary_broad_split": b_split,
        "primary_contrast_name": "within_domain_conditional minus tilt_4x_shuffled",
        "primary_gate": primary_gate,
        "q8a_gate": q8a_gate,
        "q8b_gate": q8b_gate,
        "q8a_target_contrasts": q8a_target,
        "q8a_broad_contrasts": q8a_broad,
        "variant_minus_token_proportional": {"target": vs_tok_target, "broad": vs_tok_broad},
        "variant_minus_doge": {"target": vs_doge_target, "broad": vs_doge_broad},
        "arms": summaries,
        "unit": "nats per next-token prediction (lower is better)",
        "resampling_unit": "training_seed",
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "missing_policy": "Failed, interrupted, and pending runs stay in expected_cells and expected_seeds denominators.",
    }
    if write_plots:
        summary["plot"] = plot_dose_and_frontier(summary, output_dir)
    atomic_json(output_dir / "analysis.json", summary)

    lines = [
        "# Experiment 08 — Dose-Response and Target-vs-Broad Frontier Analysis",
        "",
        f"- **Harness & architecture:** {harness_desc}",
        f"- **Denominator status:** `{counts.get('complete', 0)}/{len(expected_pairs)}` runs complete (`failed={counts.get('failed', 0)}`, `interrupted={counts.get('interrupted', 0)}`, `running={counts.get('running', 0)}`, `pending={counts.get('pending', 0)}`, `recovered={recovered}`).",
        f"- **Primary headline gate (`within_domain_conditional` minus `tilt_4x_shuffled` on `{t_split}`, `m=1`):** **`{primary_gate['verdict']}`** — {primary_gate['reason']}",
        f"- **Sub-Gate Q8a (within-stratum dose-response, `m=5` Holm):** **`{q8a_gate['verdict']}`** — {q8a_gate['reason']}",
        f"- **Sub-Gate Q8b (target-vs-broad frontier):** **`{q8b_gate['verdict']}`** — {q8b_gate['reason']}",
        "",
        f"## Per-Variant Held-Out NLL (`{t_split}` & `{b_split}`, 20,000-draw seed-bootstrap 95% CI)",
        "",
        f"| Variant | Complete seeds | `{t_split}` NLL [20k boot 95% CI] | `{b_split}` NLL [20k boot 95% CI] | Diff vs `token_proportional` (`{t_split}`) | Diff vs `doge` (`{b_split}`) |",
        "|---|---:|---|---|---|---|",
    ]
    for arm in cfg["arms"]:
        v = summaries[arm]
        n_c = v[f"{t_split}_nll"]["n"]
        vt = "anchor (`0`)" if arm == "token_proportional" else fmt_boot(vs_tok_target[arm])
        vd = "anchor (`0`)" if arm == "doge" else (fmt_boot(vs_doge_broad[arm]) if arm in vs_doge_broad else "n/a")
        lines.append(f"| `{arm}` | {n_c}/{len(cfg['seeds'])} | {fmt_boot(v[f'{t_split}_nll'])} | {fmt_boot(v[f'{b_split}_nll'])} | {vt} | {vd} |")

    if q8a_target:
        lines += [
            "",
            f"## Q8a Primary Contrast Family (`{t_split}`, `m=5` Holm-adjusted)",
            "",
            "| Contrast (candidate minus baseline) | Paired seeds | Target diff [20k boot 95% CI] | Sign-test p | Holm p | Broad diff [20k boot 95% CI] |",
            "|---|---:|---|---:|---:|---|",
        ]
        for k in q8a_target:
            rt, rb = q8a_target[k], q8a_broad[k]
            sp = "n/a" if rt["p_value_sign_test"] is None else f"{rt['p_value_sign_test']:.5g}"
            hp = "n/a" if rt.get("p_value_holm") is None else f"{rt['p_value_holm']:.5g}"
            lines.append(f"| `{k}` | {rt['n']}/{rt['expected_seeds']} | {fmt_boot(rt)} | {sp} | {hp} | {fmt_boot(rb)} |")

    if doge_frontier_arms:
        lines += [
            "",
            f"## Q8b Frontier vs Compact `doge` (`m=6` Holm-adjusted, `{t_split}` & `{b_split}`)",
            "",
            "| Frontier variant (minus `doge`) | Paired seeds | Target diff [20k boot 95% CI] | Target Holm p | Broad diff [20k boot 95% CI] | Broad Holm p |",
            "|---|---:|---|---:|---|---:|",
        ]
        for a in doge_frontier_arms:
            rt, rb = vs_doge_target[a], vs_doge_broad[a]
            thp = "n/a" if rt.get("p_value_holm_m6") is None else f"{rt['p_value_holm_m6']:.5g}"
            bhp = "n/a" if rb.get("p_value_holm_m6") is None else f"{rb['p_value_holm_m6']:.5g}"
            lines.append(f"| `{a} minus doge` | {rt['n']}/{rt['expected_seeds']} | {fmt_boot(rt)} | {thp} | {fmt_boot(rb)} | {bhp} |")

    lines += [
        "",
        f"**TLDR-end:** [zip-mix: exp08 dose-response & frontier] Primary=`{primary_gate['verdict']}`, Q8a=`{q8a_gate['verdict']}`, Q8b=`{q8b_gate['verdict']}` ({counts.get('complete', 0)}/{len(expected_pairs)} runs complete).",
        "",
    ]
    atomic_write(output_dir / "analysis.md", lambda f: f.write("\n".join(lines).encode()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    res = analyze(args.output_dir, write_plots=not args.no_plots)
    print(json.dumps({
        "expected_cells": res["expected_cells"],
        "counts": res["counts"],
        "primary": res["primary_gate"]["verdict"],
        "q8a": res["q8a_gate"]["verdict"],
        "q8b": res["q8b_gate"]["verdict"],
    }))


if __name__ == "__main__":
    main()
