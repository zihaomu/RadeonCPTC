from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
from rcptc_native.policy import Profile, Policy, select


class Checks(unittest.TestCase):
    def test_admit(self):
        options = [Profile('model', kv, 2, 131072, (1000, 2000), speed, quality)
                   for kv, speed, quality in [('bf16', 1, True), ('i4r', 2, True), ('i4r', .1, False)]]
        self.assertEqual(select(options, 131072, [4<<30, 2000]).kv, 'bf16')
        self.assertEqual(select(options, 131072, [1<<30, 2000]).kv, 'i4r')
        with self.assertRaises(BufferError):
            select(options, 131072, [4<<30, 1999])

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
