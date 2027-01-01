"""Deterministic tests using toy arrays and synthetic panels."""

import json
from hashlib import sha256
from math import sqrt
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import norm, t

import simulate as sim


class ArchiveTests(unittest.TestCase):
    def test_recover_components_from_invented_intervals(self):
        rows = [
            {"id": "Q0_bioqa50_vs_tokprop5", "biomedical_macro_pp": {
                "paired_t_ci95": [1 - 0.2 * t.ppf(0.975, 4), 1 + 0.2 * t.ppf(0.975, 4)],
                "twoway_ci95": [-0.5 * norm.ppf(0.975), 0.5 * norm.ppf(0.975)],
            }},
        ]
        contents = json.dumps({"summary": {"contrasts": rows}}).encode()
        with patch.object(sim, "ARCHIVE_SHA256", sha256(contents).hexdigest()):
            np.testing.assert_allclose(sim.variance_components(contents), [0.2 * sqrt(5), sqrt(0.21)])

    def test_unpinned_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            sim.variance_components(b"{}")


class RuleTests(unittest.TestCase):
    def test_holm_uses_prior_ranks_and_restores_family_order(self):
        probabilities = [[0.009, 0.010, 0.020], [0.018, 0.001, 0.006], [0.012, 0.012, 0.012]]
        expected = [[0.027, 0.027, 0.027], [0.018, 0.003, 0.012], [0.036, 0.036, 0.036]]
        np.testing.assert_allclose(sim.holm(np.array(probabilities)), expected)

    def test_paired_student_uses_sample_variance_and_right_tail(self):
        differences = np.array([[-1, 1, 2, 3, 5], [1.5] * 5])
        mean, lower, p = sim.paired_student(differences)
        se = sqrt(5 / 5)
        np.testing.assert_allclose(mean, [2, 1.5])
        np.testing.assert_allclose(lower, [2 - t.ppf(0.975, 4) * se, 1.5])
        np.testing.assert_allclose(p, [t.sf(2 / se, 4), 1])

    def test_minimum_is_inclusive_and_positivity_is_strict(self):
        differences = np.array([[1.25, 1.75, 1.5, 1.5, 1.5],
                                [1.25, 1.75, 1.5, 1.5, 1.5],
                                [0, 2, 2, 2, 2]])
        checks = sim.gate_checks(differences, np.array([1, 0, 1]), np.ones((3, 2)))
        self.assertTrue(checks[0].all())
        np.testing.assert_array_equal(checks[1], [True, True, True, False, True])
        np.testing.assert_array_equal(checks[2, :2], [True, False])

    def test_holm_threshold_is_strict(self):
        differences = np.tile([1, 2, 2, 2, 3], (2, 1))
        with patch.object(sim, "paired_student", return_value=(
            np.array([2, 2]), np.array([1, 1]), np.array([0.025, 0.024999]),
        )):
            checks = sim.gate_checks(differences, np.ones(2), np.full((2, 2), 0.001))
        np.testing.assert_array_equal(checks[:, -1], [False, True])

    def test_conservative_family_matches_fixed_cutoff(self):
        differences = np.tile([1, 2, 2, 2, 3], (2, 1))
        raw = np.array([0.010, 0.007])
        with patch.object(sim, "paired_student", return_value=(np.full(2, 2), np.ones(2), raw)):
            checks = sim.gate_checks(differences, np.ones(2), np.ones((2, 2)))
        np.testing.assert_array_equal(checks[:, -1], raw < 0.025 / 3)

    def test_overlapping_and_sole_failure_counts(self):
        checks = np.array([[True] * 5, [False, True, True, True, True],
                           [False, True, False, True, True]])
        row = sim.summarize(checks, np.array([True, False, True]))
        self.assertEqual(row["joint_pass"], 1)
        self.assertEqual(row["fail_minimum"], 2)
        self.assertEqual(row["only_fail_minimum"], 1)
        self.assertEqual(row["fail_paired_interval"], 1)
        self.assertEqual(row["only_fail_paired_interval"], 0)
        self.assertEqual(row["simplified_only"], 1)
        self.assertEqual(row["joint_only"], 0)

    def test_wilson_bounds_for_zero_and_all_passes(self):
        np.testing.assert_allclose(sim.wilson(0, 100), [0, 0.0369934982])
        np.testing.assert_allclose(sim.wilson(100, 100), [0.9630065018, 1])


class BootstrapTests(unittest.TestCase):
    def test_weight_normalization_repeatability_and_source_separation(self):
        seed, item = sim.bootstrap_weights(pairs=5, items=7, draws=80)
        np.testing.assert_allclose(seed.sum(axis=1), 1)
        np.testing.assert_allclose(item[:, :7].sum(axis=1), 0.5)
        np.testing.assert_allclose(item[:, 7:].sum(axis=1), 0.5)
        self.assertFalse(np.array_equal(item[:, :7], item[:, 7:]))
        for actual, expected in zip((seed, item), sim.bootstrap_weights(5, 7, 80)):
            np.testing.assert_array_equal(actual, expected)

    def test_additive_bootstrap_matches_explicit_crossed_resampling(self):
        seeds = np.array([[1, 5], [3, 12]])
        items = np.array([[4, 10, -2, 6], [2, 4, -6, 20]])
        seed_draws = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
        first_draws = np.array([[0, 0], [1, 1], [1, 0], [1, 1]])
        second_draws = np.array([[1, 0], [0, 1], [1, 1], [0, 0]]) + 2
        item_draws = np.column_stack((first_draws, second_draws))
        seed_weights = np.eye(2)[seed_draws].mean(axis=1)
        item_weights = np.eye(4)[item_draws].mean(axis=1)
        arrays = seeds[:, :, None] + items[:, None, :]
        explicit = np.array([arrays[:, s[:, None], i].mean(axis=(1, 2))
                             for s, i in zip(seed_draws, item_draws)]).T
        np.testing.assert_allclose(sim.two_way_lower(seeds, items, (seed_weights, item_weights)),
                                   np.quantile(explicit, 0.025, axis=1))

    def test_item_mean_matches_macro_shift_in_both_dependence_models(self):
        for _, seed_rho, item_rho in sim.DEPENDENCE:
            with self.subTest(seed_rho=seed_rho, item_rho=item_rho):
                _, items, _, macro = sim.panel_effects(
                    np.random.default_rng(42), 8, 5, 0.20, 0.34, seed_rho, item_rho
                )
                np.testing.assert_allclose(items.mean(axis=1), 0.34 * macro[:, 0])

    def test_small_end_to_end_grid_repeats_and_accounts_for_all_panels(self):
        rows = list(sim.simulate(0.20, 0.34, trials=9, draws=30))
        self.assertEqual(rows, list(sim.simulate(0.20, 0.34, trials=9, draws=30)))
        self.assertEqual(len(rows), 480)
        for row in rows:
            self.assertEqual(row["trials"], 9)
            self.assertEqual(row["joint_pass"] - row["simplified_pass"],
                             row["joint_only"] - row["simplified_only"])
            self.assertLessEqual(row["mc95_low"], row["power"] + 1e-12)
            self.assertGreaterEqual(row["mc95_high"], row["power"] - 1e-12)
            for criterion in sim.CRITERIA:
                self.assertLessEqual(row[f"fail_{criterion}"], 9 - row["joint_pass"])


if __name__ == "__main__":
    unittest.main()
