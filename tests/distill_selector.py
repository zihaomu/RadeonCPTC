"""Run with Python and NumPy, independently of HIP and the checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "selector", Path(__file__).resolve().parents[1] / "tools" / "distill_selector.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


class Selector(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "teacher.txt"
        # Four verified positions, including one from the last policy band.
        self.rows = np.array([[seq, 0, pos, 0, *(a for i in range(16) for a in (i, -i, 0))]
                              for seq in range(1, 13) for pos in range(4)], dtype=float)

    def test_holdout_untouched(self):
        np.savetxt(self.path, self.rows)
        initial, _ = selector.distill(self.path, 4, 8)
        self.rows[-1, 3] = 17  # off-shortlist miss at the end of the last request
        np.savetxt(self.path, self.rows)
        actual, report = selector.distill(self.path, 4, 8)
        np.testing.assert_array_equal(initial, actual)
        self.assertEqual(report[2]["holdout"], 4)
        self.assertEqual(report[2]["reachable"], 3)
        self.assertEqual(report[2]["distilled"]["correct"], 3)
        with self.assertRaises(ValueError):
            selector.distill(self.path, 4, 12)

    def test_invalid_labels(self):
        for col, value in [(3, -1), (3, 1), (4, 0.25), (4, 1), (4, 248320),
                           (5, np.nan), (0, 4), (2, 2)]:
            with self.subTest(col=col, value=value):
                bad = self.rows.copy()
                bad[0, col] = value
                np.savetxt(self.path, bad)
                with self.assertRaises(ValueError):
                    selector.read(self.path)


if __name__ == "__main__":
    unittest.main()
