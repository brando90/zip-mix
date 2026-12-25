"""Unit tests for Experiment 20 downstream MCQ analysis and bootstrap CIs."""
from __future__ import annotations

import numpy as np
from analyze import bootstrap_twoway_ci


def test_twoway_ci_on_binary_accuracy_differences():
    rng = np.random.default_rng(0)
    # 3 seeds x 500 items, arm A beats arm B by ~+5 pp
    base = rng.binomial(1, 0.50, size=(3, 500)).astype(np.float64) * 100.0
    better = base.copy()
    flip = (base == 0) & (rng.uniform(size=(3, 500)) < 0.12)
    better[flip] = 100.0
    D = better - base
    ci = bootstrap_twoway_ci(D, n_draws=3000)
    assert ci[0] > 0.0 and ci[1] > ci[0]
    assert np.isclose(D.mean(), 6.0, atol=2.5)
