#!/usr/bin/env python3
"""Audit a prospective train/validation split or plan from the archived Q0 variance."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re
from statistics import NormalDist, median
import sys
import unicodedata
import zlib


SOURCES = ("medmcqa_train", "pubmedqa_artificial")
PROTECTED_COUNTS = {
    "pubmedqa_labeled": 1000,
    "medmcqa_validation": 1000,
    "mmlu_biomedical": 1089,
    "arc_challenge_test": 1172,
    "hellaswag_validation": 1000,
    "exp25b_dev": 64,
    "exp25b_target": 1024,
    "exp25b_broad": 1864,
}
MIN_GROUPS_PER_CELL = 25
ARCHIVE_SHA256 = "df17fcecd86487e050c2bf2c328f43769d274c2f99e13560e2287dfaa28dce79"
ARCHIVE_COMMIT = "68f79b9810281c95427a51cbb42f50c21c959a9e"
MINIMUM_PP = 1.5
ALPHA = 0.025 / 3
STUDENT_T_975_DF4 = 2.7764451051977987
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}")
DIGEST = re.compile(r"[0-9a-f]{64}")
WORD = re.compile(r"[^\W_]+")


class InputError(ValueError):
    """An input cannot establish the specified audit coverage."""


def require(condition, message):
    if not condition:
        raise InputError(message)


def strict_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON object field")
    return result


def decode_json(contents, label):
    try:
        return json.loads(contents.decode("utf-8"), object_pairs_hook=strict_object)
    except (json.JSONDecodeError, UnicodeError):
        raise InputError(f"{label} contains invalid JSON") from None


def fields(row, names, label):
    require(isinstance(row, dict) and row.keys() == set(names), f"{label} has unexpected fields")


def token(value, pattern=ID):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def read_provenance(path):
    receipt = decode_json(path.read_bytes(), "provenance receipt")
    fields(
        receipt,
        ("schema", "kind", "candidates_sha256", "protected_sha256", "source_revisions", "protected_revisions"),
        "provenance receipt",
    )
    require(receipt["schema"] == "exp26-v1", "unknown provenance receipt schema")
    require(receipt["kind"] in ("synthetic", "owner_approved"), "unknown input kind")
    for key in ("candidates_sha256", "protected_sha256"):
        require(token(receipt[key], DIGEST), f"invalid {key}")
    fields(receipt["source_revisions"], SOURCES, "source revisions")
    fields(receipt["protected_revisions"], PROTECTED_COUNTS, "protected revisions")
    for revisions in (receipt["source_revisions"], receipt["protected_revisions"]):
        require(all(token(value) for value in revisions.values()), "invalid revision identifier")
    return receipt


def read_rows(path, expected_sha256, label):
    digest = sha256()
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            yield decode_json(line, f"{label} line {line_number}")
    require(digest.hexdigest() == expected_sha256, f"{label} digest does not match provenance receipt")


def question_words(question):
    require(isinstance(question, str), "question must be text")
    words = WORD.findall(unicodedata.normalize("NFKC", question).casefold())
    require(words, "question has no normalized words")
    return words


def text_digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def fingerprints(words):
    exact = text_digest(" ".join(words))
    eightgrams = {text_digest(" ".join(words[start : start + 8])) for start in range(len(words) - 7)}
    return exact, eightgrams


def read_candidates(rows):
    candidates = []
    for row in rows:
        fields(row, ("source", "origin_id", "question"), "candidate")
        require(row["source"] in SOURCES, "ineligible candidate source")
        require(token(row["origin_id"]), "invalid candidate origin identifier")
        candidates.append((row["source"], row["origin_id"], question_words(row["question"])))
    return sorted(candidates)


def checked_tokens(values, label, pattern=ID):
    require(isinstance(values, list) and all(token(value, pattern) for value in values), f"invalid {label}")
    unique = set(values)
    require(len(unique) == len(values), f"repeated value in {label}")
    return unique


def read_protected(rows):
    units = {suite: set() for suite in PROTECTED_COUNTS}
    index = {suite: {"origin": set(), "exact": set(), "eightgram": set()} for suite in PROTECTED_COUNTS}
    for row in rows:
        fields(row, ("suite", "unit_id", "origin_ids", "exact", "eightgrams"), "protected unit")
        suite = row["suite"]
        require(isinstance(suite, str) and suite in units, "unexpected protected suite")
        require(token(row["unit_id"]), "invalid protected unit identifier")
        require(row["unit_id"] not in units[suite], f"repeated protected unit in {suite}")
        units[suite].add(row["unit_id"])
        origin_ids = checked_tokens(row["origin_ids"], "protected origin identifiers")
        exact = checked_tokens(row["exact"], "protected whole-question fingerprints", DIGEST)
        eightgrams = checked_tokens(row["eightgrams"], "protected eight-word fingerprints", DIGEST)
        require(origin_ids and (exact or eightgrams), f"unindexed protected unit in {suite}")
        if suite == "exp25b_dev" or suite == "exp25b_target":
            require(exact, f"missing whole-question fingerprints in {suite}")
        elif suite != "exp25b_broad":
            require(len(exact) == 1, f"expected one whole-question fingerprint per unit in {suite}")
        index[suite]["origin"].update(origin_ids)
        index[suite]["exact"].update(exact)
        index[suite]["eightgram"].update(eightgrams)
    counts = {suite: len(unit_ids) for suite, unit_ids in units.items()}
    require(
        counts == PROTECTED_COUNTS,
        f"protected coverage mismatch: observed {counts}, expected {PROTECTED_COUNTS}",
    )
    return index


def check_overlaps(candidates, protected):
    # Counts are candidate rows that match at least one earlier candidate of
    # the indicated source relationship, or a protected unit in the named suite.
    hits = Counter()
    source_bits = {source: 1 << i for i, source in enumerate(SOURCES)}
    seen = {kind: defaultdict(int) for kind in ("origin", "exact", "eightgram")}
    protected_hits = {suite: Counter() for suite in protected}
    for source, origin, words in candidates:
        source_bit = source_bits[source]
        exact, eightgrams = fingerprints(words)
        features = {"origin": {origin}, "exact": {exact}, "eightgram": eightgrams}
        for kind, values in features.items():
            previous_sources = 0
            for value in values:
                previous = seen[kind][value]
                previous_sources |= previous
                seen[kind][value] = previous | source_bit
            hits[f"{kind}_within_source"] += bool(previous_sources & source_bit)
            hits[f"{kind}_across_sources"] += bool(previous_sources & ~source_bit)
        for suite, index in protected.items():
            for kind, values in features.items():
                protected_hits[suite][kind] += not index[kind].isdisjoint(values)
    return dict(hits), {suite: dict(counts) for suite, counts in protected_hits.items()}


def compression(words):
    uncompressed = " ".join(words).encode("utf-8")
    compressed = zlib.compress(uncompressed, level=9, wbits=31)
    return Fraction(len(compressed), len(uncompressed)), len(uncompressed)


def split_balance(candidates):
    require(candidates, "candidate export is empty")
    measurements = [(source, origin, *compression(words)) for source, origin, words in candidates]
    ratios = sorted(ratio for _, _, ratio, _ in measurements)
    cuts = [ratios[(len(ratios) * quartile + 3) // 4 - 1] for quartile in (1, 2, 3)]
    cells = {(source, bin_number): [] for source in SOURCES for bin_number in range(1, 5)}
    for source, origin, ratio, byte_count in measurements:
        bin_number = bisect_left(cuts, ratio) + 1
        cells[source, bin_number].append((origin, byte_count))

    rows = [
        {
            "source": source,
            "compression_bin": bin_number,
            "groups": len(members),
            "median_normalized_question_bytes": median(size for _, size in members) if members else None,
        }
        for (source, bin_number), members in cells.items()
    ]
    balance = {"upper_bin_edges_exact": [str(cut) for cut in cuts], "cells": rows}
    if len(set(cuts)) != 3 or any(row["groups"] < MIN_GROUPS_PER_CELL for row in rows):
        return balance, "fewer than four distinct bins or fewer than 25 groups in a source-by-bin cell"

    validation_ids = []
    for row, members in zip(rows, cells.values()):
        ordered = sorted(
            (origin for origin, _ in members),
            key=lambda origin: (text_digest("zip-mix-exp26-v1:" + origin), origin),
        )
        n_validation = len(ordered) // 5
        validation_ids.extend(ordered[:n_validation])
        row["validation_groups"] = n_validation
        row["training_groups"] = len(ordered) - n_validation
        row["validation_fraction"] = n_validation / len(ordered)
    validation_total = len(validation_ids)
    training_total = len(candidates) - validation_total
    balance["joint_total_variation_distance"] = sum(
        abs(row["training_groups"] / training_total - row["validation_groups"] / validation_total)
        for row in rows
    ) / 2
    balance["training_groups"] = training_total
    balance["validation_groups"] = validation_total
    balance["validation_origin_ids"] = sorted(validation_ids)
    return balance, None


def audit(candidates_path, protected_path, provenance_path):
    receipt = read_provenance(provenance_path)
    protected = read_protected(read_rows(protected_path, receipt["protected_sha256"], "protected index"))
    candidates = read_candidates(read_rows(candidates_path, receipt["candidates_sha256"], "candidate export"))
    duplicate_hits, protected_hits = check_overlaps(candidates, protected)
    result = {
        "kind": receipt["kind"],
        "provenance": receipt,
        "candidate_rows": len(candidates),
        "protected_units": PROTECTED_COUNTS,
        "candidate_duplicate_hits": duplicate_hits,
        "protected_candidate_hits": protected_hits,
        "unicode_version": unicodedata.unidata_version,
        "zlib_runtime_version": zlib.ZLIB_RUNTIME_VERSION,
    }
    if any(duplicate_hits.values()) or any(any(counts.values()) for counts in protected_hits.values()):
        return dict(result, status="blocked", reason="candidate duplicates or protected overlaps detected")
    balance, issue = split_balance(candidates)
    result["balance"] = balance
    if issue:
        return dict(result, status="blocked", reason=issue)
    status = "synthetic_checks_passed" if receipt["kind"] == "synthetic" else "input_checks_passed"
    return dict(result, status=status)


def planning(paired_ci, two_way_ci):
    normal = NormalDist()
    paired_half_width = (paired_ci[1] - paired_ci[0]) / 2
    archived_seed_se = paired_half_width / STUDENT_T_975_DF4
    seed_sd = archived_seed_se * sqrt(5)
    two_way_half_width = (two_way_ci[1] - two_way_ci[0]) / 2
    two_way_se = two_way_half_width / normal.inv_cdf(0.975)
    item_se = sqrt(max(0, two_way_se**2 - archived_seed_se**2))
    z_alpha = normal.inv_cdf(1 - ALPHA)
    z_power = normal.inv_cdf(0.80)
    rows = []
    for pairs in (5, 10, 20, 40):
        for scenario, item_component in (("seed_only", 0), ("archive_item_sensitivity", item_se)):
            se = sqrt(seed_sd**2 / pairs + item_component**2)
            rows.append({
                "paired_seeds": pairs,
                "scenario": scenario,
                "standard_error_pp": se,
                "detectable_against_zero_pp": (z_alpha + z_power) * se,
                "detectable_with_observed_minimum_pp": max(MINIMUM_PP, z_alpha * se) + z_power * se,
                "probability_to_clear_simplified_rule_at_true_1_5_pp": normal.cdf(
                    (MINIMUM_PP - max(MINIMUM_PP, z_alpha * se)) / se
                ),
            })
    return {
        "planning_only": True,
        "approximate_power": 0.80,
        "one_sided_zero_test_alpha": ALPHA,
        "observed_minimum_pp": MINIMUM_PP,
        "archived_paired_seed_sd_pp": seed_sd,
        "archived_two_way_normal_equivalent_se_pp": two_way_se,
        "assumed_shared_item_se_pp": item_se,
        "scenarios": rows,
    }


def power(contents):
    require(sha256(contents).hexdigest() == ARCHIVE_SHA256, "input is not the pinned Experiment 25B census")
    archive = decode_json(contents, "archived census")
    contrasts = archive["summary"]["contrasts"]
    q0 = next(row for row in contrasts if row["id"] == "Q0_bioqa50_vs_tokprop5")
    macro = q0["biomedical_macro_pp"]
    paired_ci = macro["paired_t_ci95"]
    two_way_ci = macro["twoway_ci95"]
    report = planning(paired_ci, two_way_ci)
    report["archive"] = {
        "commit": ARCHIVE_COMMIT,
        "sha256": ARCHIVE_SHA256,
        "contrast": "uniform 50% minus uniform 5%",
        "metric": "equal-weight held-out biomedical benchmark accuracy difference, percentage points",
        "benchmark_question_counts": {"pubmedqa": 1000, "medmcqa": 1000, "mmlu_biomedical": 1089},
        "paired_seed_count": len(archive["summary"]["seeds"]),
        "training_runs_validated": archive["n_training"],
        "training_runs_planned": archive["n_planned"],
        "mean_pp": macro["mean"],
        "paired_seed_ci95_pp": paired_ci,
        "seed_and_item_ci95_pp": two_way_ci,
        "registered_positive_control_passed": archive["decision"]["positive_control"],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit", help="audit approved local exports and derive train/validation IDs")
    for name in ("candidates", "protected", "provenance"):
        audit_parser.add_argument("--" + name, type=Path, required=True)
    commands.add_parser("power", help="read the pinned Experiment 25B census from standard input")
    args = parser.parse_args()

    try:
        if args.command == "audit":
            result = audit(args.candidates, args.protected, args.provenance)
        else:
            result = power(sys.stdin.buffer.read())
    except (InputError, OSError) as error:
        result = {"status": "blocked", "reason": str(error)}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 1 if result.get("status") == "blocked" else 0


if __name__ == "__main__":
    sys.exit(main())
