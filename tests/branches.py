"""No GPU required. Verify branch authority and stale tickets."""
import sys
import unittest
from pathlib import Path
from collections import namedtuple
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
from rcptc_native.branches import Branches

Item = namedtuple('Item', 'scope history')


class Checks(unittest.TestCase):
    def test_fork(self):
        b = Branches()
        start = Item('team', (1, 2))
        parent = b.open(start)
        point = b.checkpoint(parent)
        a, c = [b.fork(point, 'team') for _ in range(2)]
        b.close(parent)
        with self.assertRaises(PermissionError):
            b.fork(point, 'other')
        job, frame = b.begin(a)
        self.assertIs(frame, b.begin(c)[1])
        self.assertTrue(b.commit(job, Item('team', (1, 2, 3))))
        child = b.checkpoint(a)
        with self.assertRaises(PermissionError):
            b.rollback(c, child)
        stale, value = b.begin(a)
        b.rollback(a, point)
        self.assertFalse(b.commit(stale, value))
        self.assertIs(b.begin(a)[1], start)
        b.close(a)
        self.assertFalse(b.commit(job, value))
        self.assertIs(b.begin(c)[1], start)


if __name__=='__main__':
    unittest.main()
