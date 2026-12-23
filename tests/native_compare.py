"""Portable negative controls for the five-run parity gate."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks'))
from native_compare import check


class Parity(unittest.TestCase):
    def setUp(self):
        base = dict(tp=1, size=8192, ids=list(range(32)), input='b'*64, stop='length',
                    logits=['a'*64]*32, ordered_qsa=True, layout='input', transport='local',
                    blocks=[['c'*64 for _ in range(40)] for _ in range(4)])
        cpp = dict(base, match=True, graphs=35, replays=1050, prefill_us=1000000,
                   decode_us=1000000, wall_s=2.0, peak_bytes=[10])
        self.rows = dict(tp1=base, repeat=deepcopy(base),
                         tp2=deepcopy(dict(base, tp=2, layout='output', transport='peer')),
                         cpp1=cpp, cpp2=deepcopy(dict(cpp, tp=2, graphs=0, peer_qsa_tiles=1,
                                                     peer_moe=40, peer_gdn=30, peak_bytes=[5, 5])))

    def test_decode_excludes_first_id(self):
        row = check(self.rows, 8192)
        self.assertEqual(row['comparisons']['cpp2']['decode_tps'], 31)

    def test_unchanged_argmax_is_insufficient(self):
        self.rows['cpp2']['logits'][7] = 'f'*64
        with self.assertRaises(ValueError):
            check(self.rows, 8192)

    def test_incomplete_layer_record(self):
        self.rows['repeat']['blocks'][2].pop()
        with self.assertRaises(ValueError):
            check(self.rows, 8192)

    def test_no_worker(self):
        self.rows['cpp2']['peer_gdn'] = 0
        with self.assertRaises(ValueError):
            check(self.rows, 8192)


if __name__ == '__main__':
    unittest.main()
