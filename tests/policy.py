from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
from rcptc_native.policy import Profile, Policy, select, calibrated


class Checks(unittest.TestCase):
    def test_admit(self):
        options = [Profile('model', kv, 2, 131072, (1000, 2000), speed, quality)
                   for kv, speed, quality in [('bf16', 1, True), ('i4r', 2, True), ('i4r', .1, False)]]
        self.assertEqual(select(options, 131072, [4<<30, 2000]).kv, 'bf16')
        self.assertEqual(select(options, 131072, [1<<30, 2000]).kv, 'i4r')
        with self.assertRaises(BufferError):
            select(options, 131072, [4<<30, 1999])

    def test_identity_and_holdout(self):
        key = {'model': 'm', 'tp': 1}
        record = dict(schema=1, key=key, max_context=64, baseline_s=0.1,
                      samples=[dict(depth=1, seconds=.05, tokens=2, same=True)]*3,
                      holdout={'1': False})
        with self.assertRaises(ValueError):
            calibrated(record, dict(key, tp=2), 64)
        with self.assertRaises(ValueError):
            calibrated(record, key, 65)
        self.assertEqual(calibrated(record, key, 64).banned, {1})
        record['holdout']['1'] = True
        self.assertIn(1, calibrated(record, key, 64).cost)

    def test_step(self):
        p = Policy(.01, 2)
        self.assertEqual(p.choose(4, 4), 0)
        p.observe(3, .02, 4, True)
        self.assertEqual(p.choose(4, 4), 0)
        p.observe(3, .02, 4, True)
        self.assertEqual(p.choose(4, 4), 3)
        self.assertEqual(p.choose(1, 4), 0)
        p.observe(3, .02, 4, False)
        self.assertEqual(p.choose(4, 4), 0)
        self.assertNotIn(3, p.cost)


if __name__=='__main__':
    unittest.main()
