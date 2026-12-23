"""CPU tests with torch and safetensors. No model or ROCm device required."""
from contextlib import ExitStack
import argparse
import unittest
from collections import Counter
import torch
from safetensors.torch import save
from rcptc_native.lookahead import Lookahead, add_options, checked_groups, from_options
from rcptc_native.model import Qwen4
from rcptc_native.paging import Pager, Page, candidate_pages


class MockStore:
    key = dict(kv='i4r')

    def __init__(self):
        self.data = {}
        self.attempts = Counter()

    def _get(self, name, size):
        self.attempts[name] += 1
        if name=='retry' and self.attempts[name]==1:
            raise OSError('failed speculative read')
        if name=='bad':
            raise ValueError('failed checksum')
        return save(dict(x=self.data[name]))


class Selection(unittest.TestCase):
    def test_config(self):
        p = argparse.ArgumentParser()
        add_options(p, paged=True)
        with ExitStack() as stack:
            self.assertIsNone(from_options(p, p.parse_args([]), stack))
            probe = from_options(p, p.parse_args(['--kv-lookahead', '2', '--kv-targets', '3,7']), stack)
            self.assertEqual(probe.sources, {1:3, 5:7})
            self.assertEqual(probe.mode, 'shadow')
            self.assertEqual(probe.summary()['total']['queries'], 0)
            self.assertIsNone(probe.summary()['total']['recall'])
        self.assertEqual(Lookahead(4).sources[3], 7)
        for kwargs in [dict(distance=40), dict(distance=0), dict(distance=4, targets=[3]),
                       dict(distance=2, targets=[4]), dict(distance=2, topk=513),
                       dict(distance=1, mode='replace'), dict(distance=1, max_pages=0)]:
            with self.assertRaises(ValueError):
                Lookahead(**kwargs)

    def test_no_oracle_and_exact_reference(self):
        events = []
        def custom(q):
            self.assertEqual((q.source, q.target, q.position, q.count), (5, 7, 2051, 2))
            # Neither the newly sealed group nor the true selection is available yet.
            self.assertEqual(len(q.keys), 512)
            q.keys.zero_()
            q.hidden.zero_()
            return torch.tensor([511, 100])
        hook = Lookahead(2, predictor=custom, topk=2, targets=(7,),
                         on_predict=lambda **e:events.append(e), trace=events.append)
        keys = torch.ones(512, 128)
        prev = {'length':2051, 7:{'keys':(keys,), 'kv':()}}
        h = torch.ones(1, 4, 2048)
        self.assertIsNone(hook.predict(5, 0, h, {'length':2049}, [], None))
        self.assertIsNone(hook.predict(5, 0, h.expand(2, -1, -1), prev, [], None))
        item = hook.predict(5, 2, h, prev, [], None)
        self.assertTrue(h.all() and keys.all())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['groups'], (511, 100))
        self.assertIsNone(item.staging)
        exact = torch.arange(1, 513).view(1, -1)
        item.observe(exact)
        item.close()
        self.assertEqual(events[1]['actual'], list(range(1, 513)))
        c = hook.summary()['total']
        self.assertEqual((c['hits'], c['selected'], c['newly_sealed']), (2, 512, 1))
        self.assertEqual(c['recall'], 2/512)
        self.assertEqual(c['precision'], 1)
        self.assertEqual(c['exact_sets'], 0)
        self.assertGreaterEqual(c['mean_prediction_ms'], 0)
        self.assertGreaterEqual(c['mean_lead_ms'], 0)
        for bad in ([1, 1], [-1], [512], [0, 2, 3], [True], [1.1]):
            with self.assertRaises(ValueError):
                checked_groups(bad, 2, 512)

    def test_recent_has_no_future_groups(self):
        hook = Lookahead(1, predictor='recent', topk=3)
        prev = {'length':2051, 3:{'keys':(torch.ones(512, 128),), 'kv':()}}
        item = hook.predict(2, 0, torch.ones(1,4,2048), prev, [], None)
        self.assertEqual(item.groups, (511, 510, 509))


class Staging(unittest.TestCase):
    def setUp(self):
        self.store = MockStore()
        self.pager = Pager(self.store, 'a', 8*520, device='cpu')
        self.addCleanup(self.pager.close)

    def page(self, name, n, v):
        self.store.data[name] = torch.full((n, 2, 260), v, dtype=torch.uint8)
        return Page(self.pager, name, n)

    def test_split_and_reorder(self):
        pages = (self.page('a', 3, 1), self.page('b', 5, 2), self.page('c', 4, 3))
        self.assertEqual(list(candidate_pages(pages, [0, 1])), list(pages[:2]))
        ticket = self.pager.stage(pages, [0, 1, 2], 3)
        self.assertEqual(self.pager.staged, self.pager.budget)
        self.assertFalse(self.pager.retained)
        ids = torch.tensor([[10, 4, 0, 3, 10]])
        result = self.pager.collect(pages, ids, ticket)
        ticket.close()
        self.assertEqual(result[:, 0, 0].tolist(), [3, 2, 1, 2, 3])
        self.assertEqual(self.pager.prefetch['used'], 2)
        self.assertEqual(self.pager.staged, 0)
        self.assertLessEqual(self.pager.used, self.pager.budget)

    def test_retry_and_unused(self):
        pages = (self.page('retry', 4, 4), self.page('bad', 4, 5))
        ticket = self.pager.stage(pages, [0, 1], 2)
        ticket.reads['retry'][1].exception()
        self.assertEqual(self.pager.collect(pages, torch.tensor([[2]]), ticket)[0, 0, 0], 4)
        ticket.close()
        self.assertEqual(self.store.attempts['retry'], 2)
        self.assertNotIn('bad', self.pager.retained)
        self.assertEqual(self.pager.staged, 0)
        with self.assertRaises(ValueError):
            self.pager.collect(pages, torch.tensor([[5]]))

    def test_unused_never_evicts(self):
        pages = (self.page('keep', 4, 2), self.page('unused', 4, 3))
        self.pager.collect(pages, torch.tensor([[0]]))
        ticket = self.pager.stage(pages, [0, 1], 1)
        ticket.reads['unused'][1].result()
        ticket.close()
        self.assertEqual(list(self.pager.retained), ['keep'])
        self.assertEqual(self.pager.prefetch['unused_bytes'], 4*520)
        self.assertEqual(self.pager.staged, 0)

    def test_aborted_batch_drains_prefetch(self):
        pg = self.page('history', 2052, 3)
        pager = self.pager
        pager.budget = pg.rows*520
        prev = {'length':2052, 3:{'kv':(pg,)}}
        hook = Lookahead(2, mode='prefetch', predictor='recent')
        def interrupted(work, trace, forecasts):
            forecasts[3, 0] = hook.predict(1, 0, torch.ones(1, 4, 2048), prev, [], None)
            self.assertGreater(pager.staged, 0)
            raise RuntimeError('cancelled')
        model = object.__new__(Qwen4)
        model._batch = interrupted
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            model.batch([])
        self.assertEqual(pager.staged, 0)
        self.assertFalse(pager.retained)


if __name__=='__main__':
    unittest.main()
