"""Portable checks for scheduling semantics with a deterministic executor."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
from rcptc_native.scheduler import Scheduler


class Choice(int):
    def argmax(self):
        return self

    def item(self):
        return int(self)


class Fake:
    callback = None

    def batch(self, batch):
        if self.callback:
            self.callback()
        return [dict(length=s.get('length', 0)+len(tokens), logits=Choice(tokens[-1]+1))
                for s, tokens, _ in batch]


class Checks(unittest.TestCase):
    def test_mixed(self):
        s = Scheduler(Fake(), rows=3, chunk=2, queue=1, prefixes=3)
        a = s.submit('A', [1, 2, 3, 4], 2)
        b = s.submit('B', [1], 1)
        self.assertEqual(s.tick(), 2)
        self.assertEqual(s.drain(b), ([2], 'length', 0))
        s.tick()
        c = s.submit('A', [1, 2, 9], 1)
        d = s.submit('C', [1, 2, 9], 1)
        s.tick()
        self.assertEqual(s.drain(c), ([10], 'length', 2))
        self.assertEqual(s.drain(a), ([5], '', 0))
        s.tick()
        self.assertEqual(s.drain(a), ([6], 'length', 0))
        self.assertEqual(s.drain(d), ([10], 'length', 0))
        self.assertFalse(s.live)

    def test_reuse_after_cancel(self):
        model = Fake()
        s = Scheduler(model, capacity=1)
        old = s.submit('A', [1], 1)
        with self.assertRaises(BufferError):
            s.submit('A', [1], 1)
        def interrupt():
            self.assertTrue(s.cancel(old))
            self.assertFalse(s.cancel(old))
            self.assertEqual(s.drain(old), ([], 'cancel', 0))
            self.new = s.submit('A', [5], 1)
        model.callback = interrupt
        s.tick()
        self.assertFalse(s.cache)
        model.callback = None
        s.tick()
        self.assertEqual(s.drain(self.new), ([6], 'length', 0))


if __name__ == '__main__':
    unittest.main()
