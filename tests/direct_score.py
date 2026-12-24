"""Portable checks for ID comparisons and the timing denominator."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'benchmarks'), str(root/'python')]
from direct import mismatch, rates, read


class Score(unittest.TestCase):
    row = dict(input_tokens=4, ids=[1, 2, 248046], stop='eos',
               prefill_us=200000, decode_us=50000)

    def test_rates(self):
        self.assertEqual(rates([self.row]),
                         dict(prefill_tps=20, decode_tps=40, ttft_ms=200, end_ms=250))

    def test_comparison(self):
        self.assertIsNone(mismatch(self.row, self.row))
        self.assertEqual(mismatch(self.row, dict(self.row, ids=[1, 3, 248046])), 2)
        self.assertEqual(mismatch(self.row, dict(self.row, ids=[1, 2])), 3)

    def test_fail_closed(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'out.jsonl'
            for overrides in [dict(stop='length'), dict(ids=[]), dict(input_tokens=5),
                              dict(ids=[-1, 248046]), dict(decode_us=0)]:
                path.write_text(json.dumps(dict(self.row, **overrides)))
                with self.assertRaises(ValueError):
                    read(path, [[1, 2, 3, 4]])
            path.write_text(json.dumps(self.row))
            self.assertEqual(read(path, [[1, 2, 3, 4]]), [self.row])
            with self.assertRaises(ValueError):
                read(path, [[1, 2, 3, 4]] * 2)


if __name__ == '__main__':
    unittest.main()
