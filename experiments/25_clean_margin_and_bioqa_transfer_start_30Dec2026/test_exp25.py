import json
from pathlib import Path
import numpy as np
import pytest
from analyze25 import ARM, SEEDS, downstream, harvest, holm, margins, paired


def test_holm_respects_order_and_monotonicity():
    np.testing.assert_allclose(holm([.02, .015, .5]), [.045, .045, .5])
    np.testing.assert_allclose(holm([.019, .02]), [.038, .038])
    with pytest.raises(ValueError):
        holm([float("nan")])


def test_margin_direction_and_denominator():
    assert paired([-.001, -.002, 0, 0, .001], -.005)["p_right"] < .01
    assert paired([-.006, -.007, -.007, -.006, -.009], -.005)["p_right"] > .95
    for x in [[.1]*4, [.1]*6, [0]*4 + [np.inf]]:
        with pytest.raises(ValueError):
            paired(x, -.005)
    assert paired([0]*5, -.005)["p_right"] == 1


def test_downstream_cannot_pass_without_control():
    summary = dict(seeds=SEEDS, completed_arms=list(ARM),
                   exact_subdom_count_parity_across_bio50_arms=True, contrasts=[])
    for name in ["Q0", "Q1", "Q2", "Q3a", "Q3b", "Q3c"]:
        x = np.arange(5)*.01 + (1.0 if name == "Q0" else .25)
        summary["contrasts"].append(dict(id=name, biomedical_macro_pp=dict(
            per_seed=x.tolist(), paired_t_ci95=paired(x, 0)["ci95"], twoway_ci95=[.1, 2.])))
    assert not downstream(summary)["gzip_advantage"]
    q0 = summary["contrasts"][0]["biomedical_macro_pp"]
    q0["per_seed"] = [v+1 for v in q0["per_seed"]]
    q0["paired_t_ci95"] = paired(q0["per_seed"], 0)["ci95"]
    assert downstream(summary)["gzip_advantage"]
    summary["contrasts"][1]["biomedical_macro_pp"]["twoway_ci95"][0] = -.01
    assert not downstream(summary)["gzip_advantage"]
    summary["seeds"] = SEEDS[:-1]
    with pytest.raises(ValueError):
        downstream(summary)


def test_census_includes_base_and_fails_closed(tmp_path):
    (tmp_path / "pool").mkdir()
    (tmp_path / "pool/qa_pool_manifest.json").write_text(json.dumps(
        {"broad_pool_audit": {"clean_eval_broad_blocks": 100}}))
    r = harvest(tmp_path)
    assert len(r["missing"]) == 26 and r["decision"] is None and r["n_training"] == 0
    with pytest.raises(ValueError):
        margins({"verdicts": {"H24_A_all_4_registered_cohorts_evaluated": False}})
