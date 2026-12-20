"""Regression tests for the released paper checks."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_short_evidence import check_ties, read
from table4 import RESULT, history_counts, matches_paper, table


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.tie = read("results/current/qilin_timestamp_tie.json")
        self.core = read("results/current/qilin_matched_pair.json")
        self.rows = list(table(json.loads(RESULT.read_text())))

    def test_stale_sensitivity_scores(self):
        self.tie["per_seed_ap"]["official"][0] += 0.03
        with self.assertRaisesRegex(ValueError, "exclusion AP drift"):
            check_ties(self.tie, self.core)

    def test_wrong_scores_even_if_rounded_aps_match(self):
        self.tie["score_sha256"]["strict_seed_20261028"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "different scores"):
            check_ties(self.tie, self.core)

    def test_equal_time_does_not_count_as_pending(self):
        data = {(3, i): (1, 12) for i in range(13)}
        self.assertEqual(history_counts(data, {(3, 12): 1}), {(3, 12): (0, 10)})

    def test_different_refit(self):
        self.rows[0] = (*self.rows[0][:3], "0.240", "0.251", "-0.011")
        self.assertFalse(matches_paper(self.rows, strict=False))
        with self.assertRaisesRegex(ValueError, "printed precision"):
            matches_paper(self.rows, strict=True)

    def test_changed_population_is_always_rejected(self):
        self.rows[0] = ("0", 6314, *self.rows[0][2:])
        with self.assertRaisesRegex(ValueError, "counts"):
            matches_paper(self.rows, strict=False)


if __name__ == "__main__":
    unittest.main()
