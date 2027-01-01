"""Replay E27 gates with separate random streams for the two validation sources."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from math import sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm


# Bind the frozen implementation by path without importing an unrelated simulate.py.
spec = spec_from_file_location("zip_mix_27_archive", Path(__file__).resolve().parents[1] / "simulate.py")
archive = module_from_spec(spec)
spec.loader.exec_module(archive)

SCALES = ("fixed_macro_sd", "fixed_source_sd")


def source_effects(source, trials, pairs, dependence, source_sd, item_se):
    """Q0 seed and item terms and Q1/Q2 differences for one source."""
    _, seed_rho, item_rho = archive.DEPENDENCE[dependence]
    rng = np.random.default_rng([archive.OUTER_SEED, pairs, dependence, source])
    seeds, items, z, _ = archive.panel_effects(
        rng, trials, pairs, source_sd, item_se, seed_rho, item_rho
    )
    # The archived generator provides two item blocks. Keep just this source's
    # block from its own stream, with the original per-item scale and clustering.
    source_item_se = sqrt(2) * item_se
    item_z = np.zeros((trials, 1))
    if items is not None:
        items = np.hsplit(items, 2)[source]
        item_z = items.mean(axis=1, keepdims=True) / source_item_se
    nuisance = archive.nuisance_differences(rng, z, item_z, source_sd, source_item_se, seed_rho)
    return seeds, items, nuisance


def combine(sources):
    (a, items_a, noise_a), (b, items_b, noise_b) = sources
    # Shared bootstrap seed indices make this mean equivalent to resampling
    # the two sets of seed effects jointly, even when the draws are independent.
    seeds = (a + b) / 2
    items = None if items_a is None else np.hstack((items_a, items_b))
    nuisance = {rho: (noise_a[rho] + noise_b[rho]) / 2 for rho in noise_a}
    return seeds, items, nuisance


def score(sources, seed_sd, item_se, weights):
    seeds, items, noise = combine(sources)
    errors = seeds if items is None else seeds + items.mean(axis=1, keepdims=True)
    lower = archive.two_way_lower(seeds, items, weights)
    family = {
        name: np.ones((len(seeds), 2)) if mean is None else archive.paired_student(mean + noise[rho])[2]
        for name, mean, rho in archive.NUISANCE
    }
    # The historical comparator always uses the original archived macro SD.
    old_se = sqrt(seed_sd**2 / seeds.shape[1] + item_se**2)
    cutoff = max(archive.MINIMUM_PP, norm.isf(archive.ALPHA / 3) * old_se)
    for effect in archive.EFFECTS_PP:
        differences = effect + errors
        simplified = differences.mean(axis=1) >= cutoff
        for name, nuisance_p in family.items():
            checks = archive.gate_checks(differences, lower + effect, nuisance_p)
            yield dict(nuisance=name, true_effect_pp=effect, **archive.summarize(checks, simplified))


def audit(label, sources, item_se, seed_sd):
    """Source correlation for the first seed pair, one observation per panel."""
    x, y = [s[:, 0] if items is None else s[:, 0] + items.mean(axis=1) for s, items in sources]
    expected = seed_sd**2 / (seed_sd**2 + 2 * item_se**2) if label == "historical_shared" else 0
    return dict(source_model=label, panels=len(x), expected_correlation=expected,
                sample_correlation=np.corrcoef(x, y)[0, 1])


def simulate(seed_sd, archive_item_se, *, correlations=False,
             trials=archive.OUTER_DRAWS, draws=archive.BOOTSTRAP_DRAWS):
    for pairs in archive.PAIRS:
        weights = None if correlations else archive.bootstrap_weights(pairs, archive.ITEMS_PER_SOURCE, draws)
        for scenario, item_se in (("seed_only", 0.0), ("archived_shared_item", archive_item_se)):
            for index, (name, seed_rho, item_rho) in enumerate(archive.DEPENDENCE):
                cell = dict(scenario=scenario, paired_seeds=pairs, dependence=name, item_se_pp=item_se)
                if correlations:
                    rng = np.random.default_rng([archive.OUTER_SEED, pairs, index])
                    seeds, items, _, _ = archive.panel_effects(
                        rng, trials, pairs, seed_sd, item_se, seed_rho, item_rho
                    )
                    blocks = [None, None] if items is None else np.hsplit(items, 2)
                    original = [(seeds, block) for block in blocks]
                    yield dict(**cell, **audit("historical_shared", original, item_se, seed_sd))
                for label in SCALES:
                    source_sd = sqrt(2) * seed_sd if label == "fixed_macro_sd" else seed_sd
                    sources = [source_effects(i, trials, pairs, index, source_sd, item_se) for i in (0, 1)]
                    if correlations:
                        yield dict(**cell, **audit(label, [source[:2] for source in sources], item_se, seed_sd))
                    else:
                        for row in score(sources, seed_sd, item_se, weights):
                            yield dict(**cell, source_model=label, source_seed_sd_pp=source_sd,
                                       macro_seed_sd_pp=source_sd / sqrt(2), **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correlations", action="store_true", help="emit the source dependence audit")
    args = parser.parse_args()
    components = archive.variance_components(sys.stdin.buffer.read())
    rows = simulate(*components, correlations=args.correlations)
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
