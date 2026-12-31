"""Reproduce the two prespecified tests. Incomplete training gives a census only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ARM = ("tokprop_5pct", "bioqa_50_flat", "bioqa_50_gzip_max_tilt4x",
       "bioqa_50_tfidf_cent_tilt4x", "bioqa_50_dsir_tilt4x")
SEEDS = list(range(320, 325))
BENCH = dict(pubmedqa=1000, medmcqa=1000, mmlu_biomedical=1089, arc_challenge=1172, hellaswag=1000)
COHORT = (("pubmed", "clean_subset_reanalysis_sherlock"),
          ("legal_patent", "clean_subset_reanalysis_mercury2_16gb"),
          ("legal_patent", "clean_subset_reanalysis_sherlock_48gb"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def holm(p):
    p = np.asarray(p, dtype=float)
    require(p.ndim == 1 and p.size and ((0 <= p) & (p <= 1)).all(), "invalid p")
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1., adjusted[np.argsort(order)]).tolist()


def paired(x, null):
    x = np.asarray(x, dtype=float)
    require(x.shape == (5,) and np.isfinite(x).all(), "need five finite seed differences")
    se, mean = float(stats.sem(x)), float(np.mean(x))
    width = float(stats.t.ppf(.975, 4) * se)
    # A degenerate sample cannot supply a Student reference distribution.
    p = float(stats.t.sf((mean - null) / se, 4)) if se else 1.
    return dict(mean=mean, per_seed=x.tolist(), se=se, ci95=[mean-width, mean+width],
                null=null, p_right=p, degenerate=not se)


def margins(audit):
    require(audit["verdicts"]["H24_A_all_4_registered_cohorts_evaluated"], "incomplete audit")
    rows = []
    for target, key in COHORT:
        domain = audit["H24_A_exp21_fullpool_audit"][target]
        cohort = domain[key]
        require(cohort["seeds"] == list(range(210, 215)), "unexpected seed order")
        split = domain["split_counts"]["eval_target"]
        n = split["clean_retained_blocks"]
        require(n > 0 and n + len(set(split["excluded_block_indices"])) == split["total_blocks"] == 1024,
                "invalid mask")
        diff = cohort["contrasts"]["U3_gzip_vs_dsir"]
        row = paired(diff["target_clean_per_seed"], -.005)
        require(np.allclose(row["ci95"], diff["target_clean_paired_t4_ci95"], atol=5.1e-7, rtol=0)
                and abs(row["mean"] - diff["target_clean_mean"]) <= 5.1e-7, "seed mismatch")
        row.update(target=target, cohort=key, n_blocks=n, seeds=cohort["seeds"],
                   worst_lexical_penalty=-row["ci95"][0], two_way95=diff["target_clean_twoway_ci95"])
        rows.append(row)
    for row, p in zip(rows[:2], holm([r["p_right"] for r in rows[:2]])):
        row.update(p_holm=p, passes=p < .025)
    # Same five training seeds on the second accelerator. Descriptive only.
    for key in ("p_right", "null"):
        rows[2].pop(key)
    return dict(contrast="gzip minus DSIR-style target NLL (nats/token)", alpha=.025,
                primary=rows[:2], hardware_sensitivity=rows[2], joint=all(r["passes"] for r in rows[:2]))


def downstream(summary):
    require(summary["seeds"] == SEEDS and summary["completed_arms"] == list(ARM)
            and summary["exact_subdom_count_parity_across_bio50_arms"], "incomplete or unmatched")
    contrasts = summary["contrasts"]
    require([c["id"].split("_")[0] for c in contrasts] == ["Q0", "Q1", "Q2", "Q3a", "Q3b", "Q3c"],
            "unexpected contrasts")
    rows = []
    for c in contrasts[:3]:
        b = c["biomedical_macro_pp"]
        row = paired(b["per_seed"], 0.)
        require(np.allclose(row["ci95"], b["paired_t_ci95"]), "interval mismatch")
        row.update(id=c["id"], two_way95=b["twoway_ci95"])
        rows.append(row)
    for r, p in zip(rows, holm([r["p_right"] for r in rows])):
        r.update(p_holm=p, passes=p < .025 and r["ci95"][0] > 0 and r["two_way95"][0] > 0)
    q0 = rows[0]
    control = q0["passes"] and q0["mean"] >= 1.5 and min(q0["per_seed"]) > 0
    return dict(alpha=.025, tests=rows, positive_control=control,
                gzip_advantage=control and all(r["passes"] for r in rows[1:]))


def harvest(root):
    pool = root / "pool/qa_pool_manifest.json"
    digest = hashlib.sha256(pool.read_bytes()).hexdigest()
    n_broad = json.loads(pool.read_text())["broad_pool_audit"]["clean_eval_broad_blocks"]
    cells = {"base_unmodified": ("base_unmodified", None)}
    cells.update({f"{a}_seed{s}": (a, s) for s in SEEDS for a in ARM})
    completed, missing = {}, []
    for name, (arm, seed) in cells.items():
        path = root / "runs" / name
        if not (path / "metrics.json").exists():
            missing.append(name)
            continue
        m = json.loads((path / "metrics.json").read_text())
        require((m["arm"], m.get("seed"), m["status"]) == (arm, seed, "complete")
                and m["pool_manifest_sha256"] == digest and m["model_id"] == "Qwen/Qwen2.5-0.5B"
                and m["transformers_version"] == "4.51.3" and m["torch_version"] == "2.6.0+cu124"
                and m["nll_reduction_dtype"] == "model", f"wrong cell {name}")
        if seed:
            mix = json.loads((path / "mixture.json").read_text())
            quota = 2930 if arm == ARM[0] else 29296
            require(m["exact_qwen_tokens_trained"] == 29999104 and m["repetition_rate"] == 0
                    and mix["pool_manifest_sha256"] == digest and mix["unique_chunks_trained"] == 58592
                    and mix["bioqa_chunks"] == quota and mix["broad_chunks"] == 58592-quota
                    and mix["subdom_counts_trained"] == {"0": quota//2, "1": quota//2}, f"wrong quota {name}")
        with np.load(path / "downstream_preds.npz", allow_pickle=False) as d:
            for task, n in BENCH.items():
                require(d[task].shape == (n,) and d[task].dtype == bool and
                        abs(100*d[task].mean()-m["downstream"][task]) < .000051, f"{name} {task}")
        with np.load(path / "heldout_nll.npz", allow_pickle=False) as d:
            for key, n in [("target_nll", 1024), ("broad_nll", n_broad)]:
                require(d[key].shape == (n,) and np.isfinite(d[key]).all()
                        and np.isclose(d[key].mean(), m[key+"_mean"]), f"{name} {key}")
        completed[name] = m
    result = dict(manifest=digest, n_training=sum(n != "base_unmodified" for n in completed),
                  n_planned=25, missing=missing, completed=completed, decision=None)
    if not missing:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            subprocess.run([sys.executable, str(next(HERE.parent.glob("23_*/analyze.py"))),
                            "--run-dir", str(root / "runs"), "--out", str(path)], check=True)
            result["summary"] = json.loads(path.read_text())
            result["decision"] = downstream(result["summary"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["margin", "harvest"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = margins(json.loads(args.source.read_text())) if args.phase == "margin" else harvest(args.source)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
