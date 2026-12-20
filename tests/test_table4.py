import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from table4 import average_precision, pending_counts, read_csv


class Table4Test(unittest.TestCase):
    def test_fixed_history_and_equal_clock(self):
        # Time 0 leaves the window. Time 1 resolves exactly at the anchor.
        history = {(1, i): (0, 20) for i in range(12)}
        history[1, 1] = (0, 11)
        history[2, 9] = (1, 21)
        self.assertEqual(pending_counts(history, {(1, 11): 0, (2, 9): 1}),
                         {(1, 11): 9, (2, 9): 0})

    def test_tied_scores_use_one_threshold(self):
        scores = dict(a=0.9, b=0.9, c=0.2)
        labels = dict(a=1, b=0, c=1)
        for keys in (list(labels), list(reversed(labels))):
            self.assertAlmostEqual(average_precision(keys, labels, scores), (0.5 + 2/3)/2)

    def test_inconsistent_targets(self):
        with self.assertRaises(ValueError):
            pending_counts({(1, 2): (0, 5)}, {(1, 2): 1})
        with self.assertRaises(ValueError):
            pending_counts({}, {(1, 2): 1})

    def test_invalid_predictions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            for data in ("1,2,1,nan", "1,2,1,0.2\n1,2,1,0.3"):
                path.write_text("user_id,request_time_ms,label,score\n" + data)
                with self.assertRaises(ValueError):
                    read_csv(path, "score", float)


if __name__ == "__main__":
    unittest.main()
