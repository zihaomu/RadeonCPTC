"""Portable checks for scheduling semantics with a deterministic executor."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
from rcptc_native.scheduler import Scheduler
from rcptc_native.prefix import PrefixCache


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
    def test_complete_prefix(self):
        cache = PrefixCache(3)
        prompt = tuple(range(8192))
        short = dict(length=6144)
        cache.insert('a', prompt+(7,), dict(length=8193))
        cache.insert('a', prompt+(8,), dict(length=8193))
        cache.insert('a', prompt[:6144], short)
        self.assertIs(cache.match('a', prompt), short)
        self.assertIsNone(cache.match('b', prompt))
        self.assertIsNone(cache.match('a', prompt[:6144]))
        cache.insert('a', prompt, dict(length=8192, logits=Choice(1)))
        self.assertEqual(cache.match('a', prompt)['length'], 8192)
        self.assertEqual(cache.match('a', prompt+(7, 1))['length'], 8192)
        self.assertEqual(cache.match('a', prompt+(8, 1))['length'], 8193)

    def test_radix_eviction(self):
        import random
        from collections import OrderedDict
        rng = random.Random(72)
        cache, oracle = PrefixCache(9), OrderedDict()
        for i in range(2000):
            scope = rng.randrange(1, 4)
            seq = tuple(rng.randrange(3) for _ in range(rng.randrange(1, 10)))
            if i%2:
                state = dict(length=len(seq), step=i)
                if i%5:
                    state['logits'] = Choice(1)
                cache.insert(scope, seq, state)
                oracle[scope, seq] = state
                oracle.move_to_end((scope, seq))
                if len(oracle)>9:
                    oracle.popitem(last=False)
            else:
                key = max((k for k, v in oracle.items() if k[0]==scope and
                           seq[:len(k[1])]==k[1] and ('logits' in v or seq!=k[1])),
                          key=lambda k:len(k[1]), default=None)
                self.assertIs(cache.match(scope, seq), oracle.get(key))
                if key:
                    oracle.move_to_end(key)
            self.assertEqual(len(cache), len(oracle))
            self.assertEqual(set(cache.roots), {k[0] for k in oracle})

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
