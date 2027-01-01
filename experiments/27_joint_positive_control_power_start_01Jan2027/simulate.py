"""Estimate prospective joint gate power from a pinned aggregate on stdin."""

import csv
from hashlib import sha256
import json
from math import sqrt
import sys

import numpy as np
from scipy.stats import norm, t


ARCHIVE_SHA256 = "df17fcecd86487e050c2bf2c328f43769d274c2f99e13560e2287dfaa28dce79"
MINIMUM_PP = 1.5
ALPHA = 0.025
PAIRS = (5, 10, 20, 40)
EFFECTS_PP = (0.0, 1.20, 1.50, 1.58, 1.80, 2.00)
ITEMS_PER_SOURCE = 32
BOOTSTRAP_DRAWS = 20_000
OUTER_DRAWS = 4_096
OUTER_SEED = 20270101
DEPENDENCE = (
    ("independent", 0.0, 0.0),
    ("correlated", 0.25, 0.50),
)
NUISANCE = (
    ("conservative", None, None),
    ("null_independent", 0.0, 0.0),
    ("null_correlated", 0.0, 0.50),
    ("positive_independent", 2.0, 0.0),
    ("positive_correlated", 2.0, 0.50),
)
CRITERIA = ("minimum", "all_positive", "paired_interval", "two_way_interval", "holm")


def variance_components(contents):
    if sha256(contents).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("expected the pinned Experiment 25B census")
    contrasts = json.loads(contents)["summary"]["contrasts"]
    q0 = next(row["biomedical_macro_pp"] for row in contrasts if row["id"] == "Q0_bioqa50_vs_tokprop5")
    paired_se = (q0["paired_t_ci95"][1] - q0["paired_t_ci95"][0]) / (2 * t.ppf(0.975, 4))
    two_way_se = (q0["twoway_ci95"][1] - q0["twoway_ci95"][0]) / (2 * norm.ppf(0.975))
    return paired_se * sqrt(5), sqrt(max(0.0, two_way_se**2 - paired_se**2))


def bootstrap_weights(pairs, items, draws):
    rng = np.random.default_rng(0)
    # Multinomial counts represent sampling with replacement. The same
    # seed-pair counts apply in both sources, while item counts are independent.
    seed = rng.multinomial(pairs, np.full(pairs, 1 / pairs), size=draws) / pairs
    source = [rng.multinomial(items, np.full(items, 1 / items), size=draws) / (2 * items)
              for _ in range(2)]
    return seed, np.concatenate(source, axis=1)


def two_way_lower(seed_effects, item_effects, weights):
    seed_weights, item_weights = weights
    # For an additive array, averaging the crossed sample equals the sum of
    # its resampled seed mean and its resampled equal-source item mean.
    lower = np.empty(len(seed_effects))
    for start in range(0, len(seed_effects), 64):
        batch = slice(start, start + 64)
        draws = seed_effects[batch] @ seed_weights.T
        if item_effects is not None:
            draws += item_effects[batch] @ item_weights.T
        lower[batch] = np.quantile(draws, 0.025, axis=1, overwrite_input=True, method="linear")
    return lower


def panel_effects(rng, trials, pairs, seed_sd, item_se, seed_rho, item_rho):
    # Return standardized seed noise as well as the Q0 item effects, so the
    # nuisance contrasts can share the specified Gaussian noise components.
    seed_noise = (sqrt(1 - seed_rho) * rng.standard_normal((trials, pairs))
                  + sqrt(seed_rho) * rng.standard_normal((trials, 1)))

    group_size = 4
    n_items = 2 * ITEMS_PER_SOURCE
    group_noise = rng.standard_normal((trials, n_items // group_size))
    item_noise = (sqrt(1 - item_rho) * rng.standard_normal((trials, n_items))
                  + sqrt(item_rho) * group_noise.repeat(group_size, axis=1))
    # Var(mean of n unit-variance items) = (1 + (group_size - 1) * rho) / n.
    item_scale = sqrt(n_items / (1 + (group_size - 1) * item_rho))
    panel_item_noise = item_scale * item_noise.mean(axis=1, keepdims=True)
    items = None if item_se == 0 else item_se * item_scale * item_noise
    return seed_sd * seed_noise, items, seed_noise, panel_item_noise


def nuisance_differences(rng, q0_seed, q0_item, seed_sd, item_se, seed_rho):
    trials, pairs = q0_seed.shape
    # Conditional construction: each nuisance correlates rho with Q0 and
    # with the other nuisance, without redrawing Q0 for a new family.
    own_seed = (sqrt(1 - seed_rho) * rng.standard_normal((trials, 3, pairs))
                + sqrt(seed_rho) * rng.standard_normal((trials, 3, 1)))
    own_error = seed_sd * own_seed + item_se * rng.standard_normal((trials, 3, 1))
    q0_error = seed_sd * q0_seed + item_se * q0_item
    return {
        rho: (rho * q0_error[:, None, :] + sqrt(rho * (1 - rho)) * own_error[:, :1, :]
              + sqrt(1 - rho) * own_error[:, 1:, :])
        for rho in (0.0, 0.50)
    }


def paired_student(differences):
    df = differences.shape[-1] - 1
    mean = differences.mean(axis=-1)
    se = differences.std(axis=-1, ddof=1) / sqrt(df + 1)
    nondegenerate = np.ptp(differences, axis=-1) > 0
    statistic = np.divide(mean, se, out=np.zeros_like(mean), where=nondegenerate & (se > 0))
    p = np.where(nondegenerate & (se > 0), t.sf(statistic, df), 1.0)
    return mean, mean - t.ppf(0.975, df) * se, p


def holm(p):
    order = np.argsort(p, axis=-1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=-1)
    adjusted = np.maximum.accumulate(sorted_p * np.arange(p.shape[-1], 0, -1), axis=-1)
    return np.take_along_axis(np.minimum(1, adjusted), np.argsort(order, axis=-1), axis=-1)


def gate_checks(differences, two_way, nuisance_p):
    mean, paired_lower, q0_p = paired_student(differences)
    family = np.column_stack((q0_p, nuisance_p))
    return np.column_stack((
        mean >= MINIMUM_PP,
        differences.min(axis=1) > 0,
        paired_lower > 0,
        two_way > 0,
        holm(family)[:, 0] < ALPHA,
    ))


def wilson(passes, total):
    proportion = passes / total
    z = norm.ppf(0.975)
    scale = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / scale
    width = z * sqrt((proportion * (1 - proportion) + z**2 / (4 * total)) / total) / scale
    return (0.0 if passes == 0 else center - width, 1.0 if passes == total else center + width)


def summarize(checks, simplified):
    failures = ~checks
    num_failures = failures.sum(axis=1)
    full = num_failures == 0
    total = len(full)
    passes = int(full.sum())
    low, high = wilson(passes, total)
    row = dict(
        trials=total, joint_pass=passes, power=passes / total,
        mc95_low=low, mc95_high=high,
        simplified_pass=int(simplified.sum()),
        simplified_only=int((simplified & ~full).sum()),
        joint_only=int((full & ~simplified).sum()),
        joint_minus_simplified=(passes - int(simplified.sum())) / total,
    )
    for col, criterion in enumerate(CRITERIA):
        row[f"fail_{criterion}"] = int(failures[:, col].sum())
        row[f"only_fail_{criterion}"] = int((failures[:, col] & (num_failures == 1)).sum())
    return row


def simulate_cell(pairs, dependence_index, seed_sd, item_se, weights, trials):
    label, seed_rho, item_rho = DEPENDENCE[dependence_index]
    rng = np.random.default_rng([OUTER_SEED, pairs, dependence_index])
    seeds, items, seed_noise, panel_item_noise = panel_effects(
        rng, trials, pairs, seed_sd, item_se, seed_rho, item_rho
    )
    base_differences = seeds + item_se * panel_item_noise
    base_two_way = two_way_lower(seeds, items, weights)

    # Reuse the same synthetic error draws when changing nuisance means or
    # contrast correlation. They affect only the multiplicity calculation.
    nuisance_noise = nuisance_differences(rng, seed_noise, panel_item_noise, seed_sd, item_se, seed_rho)
    family_members = [
        (name, np.ones((trials, 2)) if effect is None else paired_student(effect + nuisance_noise[rho])[2])
        for name, effect, rho in NUISANCE
    ]

    old_se = sqrt(seed_sd**2 / pairs + item_se**2)
    old_cutoff = max(MINIMUM_PP, norm.isf(ALPHA / 3) * old_se)
    for effect in EFFECTS_PP:
        differences = effect + base_differences
        lower = effect + base_two_way
        simplified = differences.mean(axis=1) >= old_cutoff
        for nuisance, nuisance_p in family_members:
            yield dict(
                paired_seeds=pairs, dependence=label, nuisance=nuisance, true_effect_pp=effect,
                **summarize(gate_checks(differences, lower, nuisance_p), simplified)
            )


def simulate(seed_sd, archive_item_se, trials=OUTER_DRAWS, draws=BOOTSTRAP_DRAWS):
    for pairs in PAIRS:
        weights = bootstrap_weights(pairs, ITEMS_PER_SOURCE, draws)
        for scenario, item_se in (("seed_only", 0.0), ("archived_shared_item", archive_item_se)):
            for dependence_index in range(len(DEPENDENCE)):
                for row in simulate_cell(pairs, dependence_index, seed_sd, item_se, weights, trials):
                    yield dict(scenario=scenario, seed_sd_pp=seed_sd, item_se_pp=item_se, **row)


def main():
    try:
        components = variance_components(sys.stdin.buffer.read())
    except ValueError as error:
        raise SystemExit(str(error)) from error
    rows = simulate(*components)
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
