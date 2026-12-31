"""Synthetic tests only. The archived outcomes are never inputs to these tests."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import calibrate


HERE = Path(__file__).resolve().parent
SOURCE_A, SOURCE_B = calibrate.SOURCES


def synthetic_candidates():
    # Widths produce four disjoint compression ranges. The proportions of
    # the four ranges differ by source while each pooled quartile has 80 rows.
    rows = []
    for source_index, source in enumerate(calibrate.SOURCES):
        counts = ((30, 35, 40, 45), (50, 45, 40, 35))[source_index]
        for group_index, (width, count) in enumerate(zip((0, 16, 70, 245), counts)):
            for index in range(count):
                item_id = f"{source_index}{group_index}{index:02d}"
                rows.append({
                    "source": source,
                    "origin_id": f"catalogue:{item_id}",
                    "question": f"Which shelf has item A{item_id}{'x' * width}?",
                })
    return rows


def synthetic_protected():
    # Exercise the actual suite counts with invented question IDs and text.
    rows = []
    for suite, count in calibrate.PROTECTED_COUNTS.items():
        for index in range(count):
            exact, eightgrams = calibrate.fingerprints(
                calibrate.question_words(f"Where is the synthetic exhibit {suite} {index}?")
            )
            rows.append({
                "suite": suite,
                "unit_id": str(index),
                "origin_ids": [f"museum:{suite}:{index}"],
                "exact": [exact],
                "eightgrams": sorted(eightgrams),
            })
    return rows


def candidate(source, origin_id, question):
    return (source, origin_id, calibrate.question_words(question))


class SplitAndOverlapTests(unittest.TestCase):
    def test_normalization_and_fingerprint_width(self):
        self.assertEqual(calibrate.question_words("ＣＡＦÉ_12—Straße!"), ["café", "12", "strasse"])
        self.assertEqual(calibrate.fingerprints(["one"] * 7)[1], set())
        self.assertEqual(len(calibrate.fingerprints(["one"] * 8)[1]), 1)

    def test_source_compression_cells_match_between_splits(self):
        candidates = calibrate.read_candidates(synthetic_candidates())
        report, error = calibrate.split_balance(candidates)
        self.assertIsNone(error)
        self.assertEqual([cell["groups"] for cell in report["cells"]], [45, 40, 35, 30, 35, 40, 45, 50])
        self.assertEqual([cell["validation_groups"] for cell in report["cells"]], [9, 8, 7, 6, 7, 8, 9, 10])
        self.assertEqual(report["training_groups"], 256)
        self.assertEqual(report["validation_groups"], 64)
        self.assertEqual(len(set(report["validation_origin_ids"])), 64)
        self.assertEqual(report["joint_total_variation_distance"], 0.0)
        self.assertEqual(calibrate.split_balance(list(reversed(candidates))), (report, error))

    def test_sparse_source_and_tied_bins_cannot_produce_assignments(self):
        records = calibrate.read_candidates(synthetic_candidates())
        for cases in (records[:30], [candidate(SOURCE_A, str(i), "Same width") for i in range(100)]):
            with self.subTest(size=len(cases)):
                report, error = calibrate.split_balance(cases)
                self.assertIn("fewer than", error)
                self.assertNotIn("validation_origin_ids", report)

    def test_candidate_duplicates_across_sources(self):
        records = [
            candidate(SOURCE_A, "catalogue:1", "Which print is blue?"),
            candidate(SOURCE_B, "catalogue:1", "Ｗhich print is BLUE"),
        ]
        hits, _ = calibrate.check_overlaps(records, {})
        self.assertEqual(hits["origin_across_sources"], 1)
        self.assertEqual(hits["exact_across_sources"], 1)
        self.assertEqual(hits["exact_within_source"], 0)

    def test_candidate_shared_eight_words_within_source(self):
        records = [
            candidate(SOURCE_A, "catalogue:1", "Which red print hangs beside the wooden clock today?"),
            candidate(SOURCE_A, "catalogue:2", "Which red print hangs beside the wooden clock tomorrow?"),
        ]
        hits, _ = calibrate.check_overlaps(records, {})
        self.assertEqual(hits["eightgram_within_source"], 1)
        self.assertEqual(hits["exact_within_source"], 0)

    def test_protected_origin_exact_and_eightgram_hit_independently(self):
        sentence = "Which framed print hangs beside the wooden clock today?"
        exact, grams = calibrate.fingerprints(calibrate.question_words(sentence))
        protected = {"target": {"origin": {"museum:1"}, "exact": {exact}, "eightgram": grams}}
        examples = [
            ("museum:1", "What color is it?", {"origin": 1, "exact": 0, "eightgram": 0}),
            ("museum:2", sentence, {"origin": 0, "exact": 1, "eightgram": 1}),
            ("museum:3", sentence.replace("today", "tomorrow"), {"origin": 0, "exact": 0, "eightgram": 1}),
        ]
        for origin_id, question, expected in examples:
            with self.subTest(origin_id=origin_id):
                _, counts = calibrate.check_overlaps([candidate(SOURCE_B, origin_id, question)], protected)
                self.assertEqual(counts["target"], expected)

    def test_answer_fields_ineligible_sources_and_duplicate_json_keys_rejected(self):
        row = synthetic_candidates()[0]
        with self.assertRaisesRegex(calibrate.InputError, "unexpected fields"):
            calibrate.read_candidates([dict(row, answer="fixture only")])
        with self.assertRaisesRegex(calibrate.InputError, "ineligible candidate source"):
            calibrate.read_candidates([dict(row, source="medmcqa_validation")])
        with self.assertRaisesRegex(calibrate.InputError, "duplicate JSON object field"):
            calibrate.decode_json(b'{"source":"a","source":"b"}', "fixture")


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protected = synthetic_protected()

    def run_audit(self, *, candidates=None, protected=None, omit_protected=False, corrupt_digest=False):
        if candidates is None:
            candidates = synthetic_candidates()
        if protected is None:
            protected = self.protected
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            candidate_file = root / "candidates.jsonl"
            protected_file = root / "protected.jsonl"
            provenance_file = root / "provenance.json"
            candidate_file.write_text("".join(json.dumps(row) + "\n" for row in candidates), encoding="utf-8")
            protected_bytes = "".join(json.dumps(row) + "\n" for row in protected).encode("utf-8")
            if not omit_protected:
                protected_file.write_bytes(protected_bytes)
            provenance_file.write_text(json.dumps({
                "schema": "exp26-v1",
                "kind": "synthetic",
                "source_revisions": dict.fromkeys(calibrate.SOURCES, "fixture-v1"),
                "protected_revisions": dict.fromkeys(calibrate.PROTECTED_COUNTS, "fixture-v1"),
                "candidates_sha256": "0" * 64 if corrupt_digest else hashlib.sha256(candidate_file.read_bytes()).hexdigest(),
                "protected_sha256": hashlib.sha256(protected_bytes).hexdigest(),
            }), encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable, "-B", str(HERE / "calibrate.py"), "audit",
                    "--candidates", str(candidate_file),
                    "--protected", str(protected_file),
                    "--provenance", str(provenance_file),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(completed.stderr, "")
        return completed.returncode, json.loads(completed.stdout)

    def test_full_synthetic_audit(self):
        code, output = self.run_audit()
        self.assertEqual(code, 0)
        self.assertEqual(output["status"], "synthetic_checks_passed")
        self.assertEqual(output["candidate_rows"], 320)
        self.assertEqual(sum(output["protected_units"].values()), 8213)
        self.assertEqual(len(output["balance"]["validation_origin_ids"]), 64)

    def test_missing_protected_export_blocks(self):
        code, output = self.run_audit(omit_protected=True)
        self.assertEqual(code, 1)
        self.assertEqual(output["status"], "blocked")
        self.assertNotIn("balance", output)

    def test_missing_protected_unit_blocks(self):
        code, output = self.run_audit(protected=self.protected[:-1])
        self.assertEqual(code, 1)
        self.assertIn("protected coverage mismatch", output["reason"])
        self.assertNotIn("balance", output)

    def test_duplicate_protected_unit_cannot_replace_missing_unit(self):
        rows = [*self.protected[:-1], self.protected[-2]]
        with self.assertRaisesRegex(calibrate.InputError, "repeated protected unit"):
            calibrate.read_protected(rows)

    def test_unindexed_protected_unit_blocks(self):
        rows = [dict(self.protected[0], exact=[], eightgrams=[]), *self.protected[1:]]
        with self.assertRaisesRegex(calibrate.InputError, "unindexed protected unit"):
            calibrate.read_protected(rows)

    def test_digest_mismatch_blocks(self):
        code, output = self.run_audit(corrupt_digest=True)
        self.assertEqual(code, 1)
        self.assertIn("candidate export digest does not match", output["reason"])
        self.assertNotIn("balance", output)

    def test_protected_overlap_blocks_even_with_complete_coverage(self):
        rows = synthetic_candidates()
        rows[0]["origin_id"] = self.protected[0]["origin_ids"][0]
        code, output = self.run_audit(candidates=rows)
        self.assertEqual(code, 1)
        self.assertEqual(output["protected_candidate_hits"]["pubmedqa_labeled"]["origin"], 1)
        self.assertNotIn("balance", output)

    def test_candidate_duplicate_blocks_even_with_complete_coverage(self):
        rows = synthetic_candidates()
        rows[-1]["question"] = rows[0]["question"].upper()
        code, output = self.run_audit(candidates=rows)
        self.assertEqual(code, 1)
        self.assertEqual(output["candidate_duplicate_hits"]["exact_across_sources"], 1)
        self.assertNotIn("balance", output)

    def test_unpinned_archive_blocks(self):
        completed = subprocess.run(
            [sys.executable, "-B", str(HERE / "calibrate.py"), "power"],
            input="{}",
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 1)
        self.assertIn("pinned Experiment 25B census", json.loads(completed.stdout)["reason"])


class PlanningTests(unittest.TestCase):
    def test_detectable_effects_and_nonvanishing_item_sensitivity(self):
        # These synthetic intervals encode a five-pair SE of 0.1 and a
        # two-way normal-equivalent SE of 0.5.
        report = calibrate.planning(
            (-0.2776445105197799, 0.2776445105197799),
            (-0.979981992270027, 0.979981992270027),
        )
        self.assertAlmostEqual(report["archived_paired_seed_sd_pp"], 0.223606797749979)
        self.assertAlmostEqual(report["assumed_shared_item_se_pp"], 0.489897948556636)
        self.assertEqual(report["observed_minimum_pp"], 1.5)
        seed_only, item_sensitive = report["scenarios"][:2]
        self.assertAlmostEqual(seed_only["detectable_with_observed_minimum_pp"], 1.5841621233572914)
        self.assertAlmostEqual(item_sensitive["detectable_with_observed_minimum_pp"], 1.920810616786457)
        self.assertAlmostEqual(item_sensitive["probability_to_clear_simplified_rule_at_true_1_5_pp"], 0.5)
        self.assertGreater(report["scenarios"][-1]["standard_error_pp"], 0.48)

    def test_floored_item_variance(self):
        report = calibrate.planning((-0.4, 0.4), (-0.15, 0.15))
        self.assertEqual(report["assumed_shared_item_se_pp"], 0)
        self.assertEqual(report["scenarios"][0]["standard_error_pp"], report["scenarios"][1]["standard_error_pp"])


if __name__ == "__main__":
    unittest.main()
