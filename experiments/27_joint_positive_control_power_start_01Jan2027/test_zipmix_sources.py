"""Post hoc source-independence checks, separate from the archived E27 tests."""

from importlib.util import module_from_spec, spec_from_file_location
from math import sqrt
from pathlib import Path
import unittest

import numpy as np


spec = spec_from_file_location("zipmix_sources", Path(__file__).parent / "expt_v1/source_sensitivity.py")
sim = module_from_spec(spec)
spec.loader.exec_module(sim)


class SourceSensitivityTests(unittest.TestCase):
    def test_archived_shared_seed_and_distinct_source_streams(self):
        rows = list(sim.simulate(0.2, 0.34, correlations=True, trials=4096))
        self.assertEqual(len(rows), 48)
        for row in rows:
            with self.subTest(row=row):
                if row["source_model"] == "historical_shared":
                    expected = 0.2**2 / (0.2**2 + 2 * row["item_se_pp"]**2)
                    if not row["item_se_pp"]:
                        self.assertAlmostEqual(row["sample_correlation"], 1)
                else:
                    expected = 0
                self.assertAlmostEqual(row["expected_correlation"], expected)
                self.assertAlmostEqual(row["sample_correlation"], expected, delta=0.07)

    def test_source_and_macro_variance_and_nuisance_dependence(self):
        for index, (_, seed_rho, _) in enumerate(sim.archive.DEPENDENCE):
            for sd in (0.2, 0.2 * sqrt(2)):
                with self.subTest(index=index, source_sd=sd):
                    sources = [sim.source_effects(i, 8192, 5, index, sd, 0.34) for i in (0, 1)]
                    for seed, item, _ in sources:
                        self.assertAlmostEqual(seed[:, 0].std(), sd, delta=0.01)
                        self.assertAlmostEqual(item.mean(axis=1).std(), sqrt(2) * 0.34, delta=0.02)
                    seeds, items, nuisance = sim.combine(sources)
                    self.assertAlmostEqual(seeds[:, 0].std(), sd / sqrt(2), delta=0.01)
                    self.assertAlmostEqual(np.corrcoef(seeds[:, :2].T)[0, 1], seed_rho, delta=0.04)
                    self.assertAlmostEqual(items.mean(axis=1).std(), 0.34, delta=0.015)
                    q0 = seeds[:, 0] + items.mean(axis=1)
                    for rho, noise in nuisance.items():
                        contrasts = np.column_stack((q0, noise[:, :, 0]))
                        expected = np.eye(3) * (1 - rho) + rho
                        np.testing.assert_allclose(np.corrcoef(contrasts.T), expected, atol=0.04)
                        self.assertLess(abs(np.corrcoef(sources[0][2][rho][:, 0, 0],
                                                        sources[1][2][rho][:, 0, 0])[0, 1]), 0.04)

    def test_joint_seed_resampling_matches_explicit_source_bootstrap(self):
        sources = [sim.source_effects(i, 4, 5, 1, 0.2, 0.34) for i in (0, 1)]
        seed_weights, item_weights = sim.archive.bootstrap_weights(5, 32, 80)
        explicit = sum(seeds @ seed_weights.T / 2 + items @ weight.T
                       for (seeds, items, _), weight in zip(sources, np.hsplit(item_weights, 2)))
        seeds, items, _ = sim.combine(sources)
        actual = sim.archive.two_way_lower(seeds, items, (seed_weights, item_weights))
        np.testing.assert_allclose(actual, np.quantile(explicit, 0.025, axis=1), rtol=0, atol=1e-14)

    def test_both_scales_replay_the_whole_grid(self):
        rows = list(sim.simulate(0.2, 0.34, trials=9, draws=30))
        self.assertEqual(rows, list(sim.simulate(0.2, 0.34, trials=9, draws=30)))
        cells = {(r["scenario"], r["paired_seeds"], r["dependence"], r["source_model"],
                  r["true_effect_pp"], r["nuisance"]) for r in rows}
        self.assertEqual((len(rows), len(cells)), (960, 960))
        for row in rows:
            self.assertEqual(row["trials"], 9)
            expected = 0.2 if row["source_model"] == "fixed_macro_sd" else 0.2 / sqrt(2)
            self.assertAlmostEqual(row["macro_seed_sd_pp"], expected)
            self.assertEqual(row["joint_pass"] - row["simplified_pass"],
                             row["joint_only"] - row["simplified_only"])
