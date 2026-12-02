#!/usr/bin/env python3
"""Confirmatory paired-seed analysis for Experiment 04 expt_v3 with 20,000-draw seed resampling and frozen gate."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, t

import importlib.util

def _load_v2_train():
    name = "_exp04_v2_train"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "expt_v2" / "train.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_v2_train = _load_v2_train()
atomic_json = _v2_train.atomic_json
atomic_write = _v2_train.atomic_write
sha256 = _v2_train.sha256

BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_RNG_SEED = 20261201
PERMUTATION_RNG_SEED = 20261202


def seed_bootstrap_ci(values, n_draws: int = BOOTSTRAP_DRAWS, rng_seed: int = BOOTSTRAP_RNG_SEED):
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return None
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [float(lo), float(hi)]


def sign_flip_pvalue(differences, n_draws: int = BOOTSTRAP_DRAWS, rng_seed: int = PERMUTATION_RNG_SEED):
    arr = np.asarray(differences, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return None, None
    obs = abs(float(arr.mean()))
    # Exact enumeration when n <= 16 (2^12 = 4096, 2^16 = 65536)
    exact_p = None
    if n <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = np.abs((signs * arr[None, :]).mean(axis=1))
        exact_p = float((perm_means >= obs - 1e-15).mean())
    rng = np.random.default_rng(rng_seed)
    mc_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_draws, n))
    mc_means = np.abs((mc_signs * arr[None, :]).mean(axis=1))
    # Phipson-Smyth (+1)/(B+1) Monte Carlo p-value
    mc_p = float((int((mc_means >= obs - 1e-15).sum()) + 1) / (n_draws + 1))
    return exact_p, mc_p


def mean_interval(values, rng_offset: int = 0):
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if not n:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "ci95_boot20k": None}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else None
    half = float(t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n >= 3 else None
    boot = seed_bootstrap_ci(arr, BOOTSTRAP_DRAWS, BOOTSTRAP_RNG_SEED + rng_offset) if n >= 2 else None
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": boot,
        "ci95_boot20k": boot,
        "ci95_t": [mean - half, mean + half] if half is not None else None,
    }


def paired_summary(candidate: dict[int, float], baseline: dict[int, float], expected_seeds: list[int], rng_offset: int = 0):
    seeds = sorted(set(candidate) & set(baseline) & set(expected_seeds))
    differences = np.array([candidate[s] - baseline[s] for s in seeds], dtype=np.float64)
    out = mean_interval(differences, rng_offset=rng_offset)
    nonzero = differences[differences != 0]
    sign_p = (
        float(binomtest(int((nonzero < 0).sum()), len(nonzero), p=0.5, alternative="two-sided").pvalue)
        if len(nonzero)
        else (1.0 if seeds else None)
    )
    exact_flip_p, mc_flip_p = sign_flip_pvalue(differences, BOOTSTRAP_DRAWS, PERMUTATION_RNG_SEED + rng_offset)
    out.update(
        expected_seeds=len(expected_seeds),
        missing_or_failed_seeds=[s for s in expected_seeds if s not in seeds],
        paired_seeds=seeds,
        differences=differences.tolist(),
        negative_seed_count=int((differences < 0).sum()),
        positive_seed_count=int((differences > 0).sum()),
        ties=int((differences == 0).sum()),
        candidate_mean=float(np.mean([candidate[s] for s in seeds])) if seeds else None,
        baseline_mean=float(np.mean([baseline[s] for s in seeds])) if seeds else None,
        p_value_sign_test=sign_p,
        p_value_signflip_exact=exact_flip_p,
        p_value_signflip_20k=mc_flip_p,
        resampling_unit="training_seed",
        bootstrap_draws=BOOTSTRAP_DRAWS,
        subtraction_order="candidate minus baseline (negative favors candidate; lower NLL is better)",
    )
    return out


def evaluate_confirmatory_gate(
    primary_target: dict,
    primary_broad: dict,
    expected_seeds: int,
    full_matrix_complete: bool = True,
) -> dict:
    """Frozen three-way decision rule: SUPPORTED / NOT_ESTABLISHED / NOT_SUPPORTED."""
    n_done = primary_target["n"]
    b_done = primary_broad["n"]
    if n_done < expected_seeds or b_done < expected_seeds or primary_target["ci95_boot20k"] is None or primary_broad["ci95_boot20k"] is None:
        return {
            "verdict": "NOT_ESTABLISHED",
            "reason": f"incomplete paired seeds ({n_done}/{expected_seeds}); failed or missing runs stay in denominator",
            "complete_denominator": False,
        }
    t_mean = primary_target["mean"]
    t_lo, t_hi = primary_target["ci95_boot20k"]
    t_p = primary_target["p_value_sign_test"]
    b_mean = primary_broad["mean"]
    b_lo, _ = primary_broad["ci95_boot20k"]

    if t_mean >= 0.0 or t_lo > -0.010 or (b_mean > 0.020 and b_lo > 0.0):
        return {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                f"{n_done}/{expected_seeds} primary seeds complete; fresh_target mean={t_mean:+.5f}, "
                f"20k-seed-boot CI95=[{t_lo:+.5f}, {t_hi:+.5f}], fresh_broad mean={b_mean:+.5f}"
            ),
            "complete_denominator": bool(full_matrix_complete),
        }
    if not full_matrix_complete:
        return {
            "verdict": "NOT_ESTABLISHED",
            "reason": (
                f"{n_done}/{expected_seeds} primary seeds complete, but full declared matrix is incomplete; "
                f"SUPPORTED requires all declared runs complete"
            ),
            "complete_denominator": False,
        }
    if t_mean <= -0.015 and t_hi < 0.0 and (t_p is not None and t_p < 0.05) and b_mean <= 0.010:
        return {
            "verdict": "SUPPORTED",
            "reason": (
                f"{n_done}/{expected_seeds} paired seeds complete (full matrix complete); fresh_target mean={t_mean:+.5f} <= -0.015, "
                f"20k-seed-boot CI95=[{t_lo:+.5f}, {t_hi:+.5f}] < 0, sign-test p={t_p:.5g} < 0.05, "
                f"fresh_broad mean={b_mean:+.5f} <= +0.010"
            ),
            "complete_denominator": True,
        }
    return {
        "verdict": "NOT_ESTABLISHED",
        "reason": (
            f"{n_done}/{expected_seeds} paired seeds complete; fresh_target mean={t_mean:+.5f}, "
            f"20k-seed-boot CI95=[{t_lo:+.5f}, {t_hi:+.5f}], sign-test p={t_p}, fresh_broad mean={b_mean:+.5f}"
        ),
        "complete_denominator": True,
    }


def fmt_boot(row: dict) -> str:
    if row["mean"] is None:
        return "not measured"
    if row["ci95_boot20k"] is None:
        return f"{row['mean']:.5f} [n<2]"
    lo, hi = row["ci95_boot20k"]
    return f"{row['mean']:.5f} [{lo:.5f}, {hi:.5f}]"


def plot_replication(summary: dict, output_dir: Path):
    primary = summary["primary_contrast"]
    if not primary or "fresh_target" not in primary or not primary["fresh_target"]["paired_seeds"]:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax0, ax1 = axes

    ft = primary["fresh_target"]
    fb = primary["fresh_broad"]
    seeds = ft["paired_seeds"]
    ax0.scatter(seeds, ft["differences"], label="Fresh Target W2 (eval_window2.npz, n=122)", marker="o", zorder=3)
    if "target" in primary and primary["target"]["paired_seeds"] == seeds:
        ax0.scatter(seeds, primary["target"]["differences"], label="Continuity Target W1 (eval.npz, n=128)", marker="s", alpha=0.8, zorder=3)
    ax0.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax0.axhline(-0.015, color="tab:green", linestyle=":", linewidth=1.0, label="Gate threshold (-0.015)")
    ax0.set_xlabel("Fresh Training Seed")
    ax0.set_ylabel("Paired NLL Difference (nats/token, lower is better)")
    ax0.set_title("Per-Seed Within-Stratum Gain (within_domain_conditional - token_proportional)")
    ax0.grid(True, alpha=0.35)
    ax0.legend(fontsize=8)

    arms_order = summary["config_arms"]
    for arm in arms_order:
        a_ft = summary["arms"][arm].get("fresh_target_nll", {})
        a_fb = summary["arms"][arm].get("fresh_broad_nll", {})
        if a_ft.get("mean") is not None and a_fb.get("mean") is not None:
            ax1.scatter([a_fb["mean"]], [a_ft["mean"]], s=60, label=f"{arm} ({a_ft['n']}/{summary['expected_seeds']})", zorder=3)
    ax1.set_xlabel("Held-Out Fresh Broad W2 NLL (nats/token, lower is better)")
    ax1.set_ylabel("Held-Out Fresh Target W2 NLL (nats/token, lower is better)")
    ax1.set_title("Method Means (Fresh Window 2)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=8)

    fig.tight_layout()
    png_path = output_dir / "paired_replication.png"
    pdf_path = output_dir / "paired_replication.pdf"
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {"png": str(png_path.name), "pdf": str(pdf_path.name), "axes_grid_checked": [bool(ax0.xaxis._major_tick_kw.get("gridOn", False)), bool(ax1.xaxis._major_tick_kw.get("gridOn", False))]}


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

    summaries = {}
    repeat_diagnostics = {}
    for idx, arm in enumerate(cfg["arms"]):
        summaries[arm] = {}
        for s_idx, split in enumerate(available_splits):
            for m_idx, metric in enumerate(("nll", "domain_macro_nll", "worst_domain_nll")):
                vals = [
                    records[(arm, seed)]["metrics"][split][metric]
                    for seed in cfg["seeds"]
                    if (arm, seed) in records and split in records[(arm, seed)]["metrics"]
                ]
                summaries[arm][f"{split}_{metric}"] = mean_interval(vals, rng_offset=100 * idx + 10 * s_idx + m_idx)
        seen_fracs = [
            records[(arm, seed)]["stages"]["final"]["unique_chunks_seen"] / 103123.0
            for seed in cfg["seeds"]
            if (arm, seed) in records
        ]
        sampled = [
            records[(arm, seed)]["stages"]["final"]["chunks_sampled"]
            for seed in cfg["seeds"]
            if (arm, seed) in records
        ]
        repeat_diagnostics[arm] = {
            "completed_seeds": len(seen_fracs),
            "mean_unique_pool_fraction_seen": float(np.mean(seen_fracs)) if seen_fracs else None,
            "chunks_sampled_per_run": int(sampled[0]) if sampled else cfg["final_steps"] * cfg["batch_size"],
            "corpus_epochs_per_run": (cfg["final_steps"] * cfg["batch_size"]) / 103123.0,
            "mean_repeats_among_seen_blocks": (
                float(np.mean([(cfg["final_steps"] * cfg["batch_size"]) / records[(arm, seed)]["stages"]["final"]["unique_chunks_seen"] for seed in cfg["seeds"] if (arm, seed) in records]))
                if seen_fracs
                else None
            ),
        }

    def pair_map(cand_arm: str, base_arm: str, offset_base: int):
        if cand_arm not in cfg["arms"] or base_arm not in cfg["arms"]:
            return {}
        out = {}
        for s_idx, split in enumerate(available_splits):
            c_vals = {s: records[(cand_arm, s)]["metrics"][split]["nll"] for s in cfg["seeds"] if (cand_arm, s) in records and split in records[(cand_arm, s)]["metrics"]}
            b_vals = {s: records[(base_arm, s)]["metrics"][split]["nll"] for s in cfg["seeds"] if (base_arm, s) in records and split in records[(base_arm, s)]["metrics"]}
            out[split] = paired_summary(c_vals, b_vals, cfg["seeds"], rng_offset=offset_base + s_idx)
        return out

    primary_contrast = pair_map("within_domain_conditional", "token_proportional", 1000)
    reference_contrasts = {
        "zipmix_domain_bin_minus_domain_matched_zipmix": pair_map("zipmix_domain_bin", "domain_matched_zipmix", 2000),
        "zipmix_domain_bin_minus_token_proportional": pair_map("zipmix_domain_bin", "token_proportional", 3000),
        "domain_matched_zipmix_minus_token_proportional": pair_map("domain_matched_zipmix", "token_proportional", 4000),
    }

    complete = counts.get("complete", 0) == len(expected_pairs)
    t_split = "fresh_target" if "fresh_target" in primary_contrast else "target"
    b_split = "fresh_broad" if "fresh_broad" in primary_contrast else "broad"
    gate = (
        evaluate_confirmatory_gate(primary_contrast[t_split], primary_contrast[b_split], len(cfg["seeds"]), full_matrix_complete=complete)
        if primary_contrast
        else {"verdict": "NOT_ESTABLISHED", "reason": "missing primary arms", "complete_denominator": False}
    )

    recovered = sum(c.get("recoveries", 0) > 0 for c in manifest["cells"])
    clean = complete and recovered == 0
    runtime_dev = frozen.get("runtime", {}).get("device", cfg["device"])
    harness_desc = f"custom PyTorch train.py on {runtime_dev} ({cfg['device']}, {cfg['precision']}); CausalLM d_model={cfg['d_model']}, n_layers={cfg['n_layers']}, n_heads={cfg['n_heads']}, d_ff={cfg['d_ff']}"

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
        "primary_contrast_name": "within_domain_conditional minus token_proportional",
        "primary_split": t_split,
        "primary_gate": gate,
        "primary_contrast": primary_contrast,
        "reference_contrasts": reference_contrasts,
        "arms": summaries,
        "repeat_diagnostics": repeat_diagnostics,
        "unit": "nats per next-token prediction (lower is better)",
        "resampling_unit": "training_seed",
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "missing_policy": "Failed, interrupted, and pending runs remain in expected_cells and expected_seeds denominators; zero imputation.",
    }
    if write_plots:
        plot_meta = plot_replication(summary, output_dir)
        if plot_meta:
            summary["plot"] = plot_meta
    atomic_json(output_dir / "analysis.json", summary)

    lines = [
        f"# Confirmatory Replication Analysis ({cfg.get('metadata', {}).get('condition', 'expt_v3')})",
        "",
        f"- **Harness & architecture:** {harness_desc}",
        f"- **Denominator status:** `{counts.get('complete', 0)}/{len(expected_pairs)}` runs complete (`failed={counts.get('failed', 0)}`, `interrupted={counts.get('interrupted', 0)}`, `running={counts.get('running', 0)}`, `pending={counts.get('pending', 0)}`, `recovered={recovered}`).",
        f"- **Primary gate verdict (`within_domain_conditional` minus `token_proportional` on `{t_split}`, `m=1`):** **`{gate['verdict']}`** — {gate['reason']}",
        f"- **Inference:** 20,000-draw paired-seed percentile bootstrap 95% CI (resampling unit = training seed) and two-sided exact binomial sign test; lower NLL is better.",
        "",
        "## Primary Confirmatory Contrast (`within_domain_conditional` minus `token_proportional`)",
        "",
        "| Split (file, blocks) | Paired seeds | Mean diff [20k seed-boot 95% CI] | Student-t 95% CI | Neg/Pos/Tie | Sign-test p | 20k sign-flip p |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    split_labels = {
        "fresh_target": "fresh_target (eval_window2.npz, n=122 blocks)",
        "fresh_broad": "fresh_broad (eval_window2.npz, n=508 blocks)",
        "target": "target (eval.npz, n=128 blocks)",
        "broad": "broad (eval.npz, n=512 blocks)",
    }
    for sp in available_splits:
        if sp not in primary_contrast:
            continue
        r = primary_contrast[sp]
        t_ci = "n/a" if r["ci95_t"] is None else f"[{r['ci95_t'][0]:.5f}, {r['ci95_t'][1]:.5f}]"
        sp_p = "n/a" if r["p_value_sign_test"] is None else f"{r['p_value_sign_test']:.5g}"
        fp_p = "n/a" if r["p_value_signflip_20k"] is None else f"{r['p_value_signflip_20k']:.5g}"
        lines.append(
            f"| `{split_labels.get(sp, sp)}` | {r['n']}/{r['expected_seeds']} | {fmt_boot(r)} | {t_ci} | "
            f"{r['negative_seed_count']}/{r['positive_seed_count']}/{r['ties']} | {sp_p} | {fp_p} |"
        )

    lines += [
        "",
        "## Per-Method Held-Out NLL (20,000-draw seed-bootstrap 95% CI) and Pool Repeat Counts",
        "",
        "| Method | Complete seeds | Fresh Target W2 NLL | Fresh Broad W2 NLL | Continuity Target W1 NLL | Unique pool seen | Mean repeats (seen) |",
        "|---|---:|---|---|---|---:|---:|",
    ]
    for arm in cfg["arms"]:
        v = summaries[arm]
        rd = repeat_diagnostics[arm]
        ft = fmt_boot(v["fresh_target_nll"]) if "fresh_target_nll" in v else "n/a"
        fb = fmt_boot(v["fresh_broad_nll"]) if "fresh_broad_nll" in v else "n/a"
        t1 = fmt_boot(v["target_nll"])
        uf = "n/a" if rd["mean_unique_pool_fraction_seen"] is None else f"{rd['mean_unique_pool_fraction_seen']*100:.2f}%"
        mr = "n/a" if rd["mean_repeats_among_seen_blocks"] is None else f"{rd['mean_repeats_among_seen_blocks']:.3f}x"
        n_c = v.get("fresh_target_nll", v["target_nll"])["n"]
        lines.append(f"| `{arm}` | {n_c}/{len(cfg['seeds'])} | {ft} | {fb} | {t1} | {uf} | {mr} |")

    lines += [
        "",
        "## Reference Contrasts (descriptive, outside primary `m=1` gate)",
        "",
        "| Contrast (candidate minus baseline) | Split | Paired seeds | Mean diff [20k seed-boot 95% CI] | Sign-test p |",
        "|---|---|---:|---|---:|",
    ]
    for cname, cmap in reference_contrasts.items():
        for sp in [s for s in ("fresh_target", "fresh_broad", "target") if s in cmap]:
            r = cmap[sp]
            sp_p = "n/a" if r["p_value_sign_test"] is None else f"{r['p_value_sign_test']:.5g}"
            lines.append(f"| `{cname}` | `{sp}` | {r['n']}/{r['expected_seeds']} | {fmt_boot(r)} | {sp_p} |")

    lines += [
        "",
        f"**TLDR-end:** [zip-mix: {cfg.get('metadata', {}).get('condition', 'expt_v3')}] Primary contrast `within_domain_conditional` minus `token_proportional` verdict is `{gate['verdict']}` ({counts.get('complete', 0)}/{len(expected_pairs)} runs complete).",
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
        "verdict": res["primary_gate"]["verdict"],
    }))


if __name__ == "__main__":
    main()
