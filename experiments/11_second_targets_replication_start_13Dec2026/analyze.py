# Experiment 11 analysis wrapper: reuses Experiment 09 analyze.py helpers per target, adds G3 and the overall rule.
import importlib.util, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("a9", HERE.parent / "09_doge_stacked_alignment_controls_start_13Dec2026" / "analyze.py")
a9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(a9)
EXPECTED = 9 * 12
def per_target(dirs):
    table, _ = a9.load(dirs)
    if len(table) != EXPECTED:
        raise SystemExit(f"refusing verdict: {len(table)} of {EXPECTED} cells complete")
    out = {"per_arm": {}}
    for arm in sorted({a for a, _ in table}):
        ss = sorted(s for (x, s) in table if x == arm)
        out["per_arm"][arm] = {sp: float(np.mean([table[(arm, k)][sp] for k in ss])) for sp in a9.SPLITS}
    con = {"G1": ("doge_tilt4x", "doge", "fresh_target"), "G2": ("doge_tilt4x", "doge_tilt4x_shuffled", "fresh_target"),
           "G3": ("doge_tilt4x", "doge_tfidf_tilt4x", "fresh_target"), "broad": ("doge_tilt4x", "doge", "fresh_broad"),
           "wdc_vs_tok": ("within_domain_conditional", "token_proportional", "fresh_target"),
           "zip_vs_tfidf_pop": ("within_domain_conditional", "within_tfidf_tilt4x", "fresh_target"),
           "tfidf_doge_vs_doge": ("doge_tfidf_tilt4x", "doge", "fresh_target"),
           "tfidf_doge_vs_doge_broad": ("doge_tfidf_tilt4x", "doge", "fresh_broad"),
           "db_vs_doge_t": ("zipmix_domain_bin", "doge", "fresh_target"), "db_vs_doge_b": ("zipmix_domain_bin", "doge", "fresh_broad"),
           "db_vs_dm_t": ("zipmix_domain_bin", "domain_matched_zipmix", "fresh_target")}
    for k, (a, b, sp) in con.items():
        seeds, d = a9.paired(table, a, b, sp)
        out[k] = {"first": a, "second": b, "split": sp, **a9.stats(d)}
    return out
def main():
    res = {t: per_target([HERE / "results" / "measured" / t / f"shard{k}" for k in (0, 1)]) for t in ("legal_patent", "code_qa")}
    keys = [(t, g) for t in res for g in ("G1", "G2", "G3")]
    adj = a9.holm([res[t][g]["sign_p"] for t, g in keys])
    for (t, g), h in zip(keys, adj):
        res[t][g]["holm_sign_p"] = h
    sig = lambda r: r["holm_sign_p"] < 0.05 and r["ci95"][1] < 0
    T = list(res)
    g1 = all(sig(res[t]["G1"]) for t in T); g2 = all(sig(res[t]["G2"]) for t in T)
    g3 = all(sig(res[t]["G3"]) for t in T); broad = all(res[t]["broad"]["ci95"][1] <= 0.010 for t in T)
    if not g1:
        call = "does_not_generalize"
    elif g2 and broad and g3:
        call = "compression_specific_gain_generalizes"
    elif g2 and not g3:
        call = "alignment_gain_generalizes_not_compression_specific" + ("" if broad else "_with_broad_cost")
    else:
        call = "mixed"
    res["gate"] = {"G1_all": g1, "G2_all": g2, "G3_all": g3, "broad_all": broad, "call": call}
    (HERE / "results" / "measured" / "analysis.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["gate"]))
    for t in T:
        for k in ("G1", "G2", "G3", "broad", "wdc_vs_tok", "zip_vs_tfidf_pop", "tfidf_doge_vs_doge", "tfidf_doge_vs_doge_broad", "db_vs_doge_t", "db_vs_doge_b", "db_vs_dm_t"):
            r = res[t][k]
            print(t, k, "%+.5f [%+.5f, %+.5f] %d/%d sign p %.3g t p %.3g" % (r["mean"], r["ci95"][0], r["ci95"][1], r["neg"], r["pos"], r.get("holm_sign_p", r["sign_p"]), r["paired_t_p"]))
if __name__ == "__main__":
    main()
