"""Portable checks for ID comparisons and the timing denominator."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'benchmarks'), str(root/'python')]
from direct import mismatch, rates, read
from direct_parallel import check_counters, compare
from service_trace import summarize
from service_pairs import paired
from direct_decode import score as score_decode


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

    def test_mtp_accounting(self):
        # One accepted draft was EOS, so no bonus token was emitted.
        row = dict(self.row, rounds=1, proposed=3, accepted=2, replays=2, capture_us=500)
        check_counters(row, 3, True)
        self.assertTrue(compare([self.row], [row], 3, True)['same_ids_and_stop'])
        for updates in (dict(accepted=4), dict(proposed=2), dict(replays=1),
                        dict(stop='length'), dict(rounds=0)):
            with self.assertRaises(ValueError):
                check_counters(dict(row, **updates), 3, True)
        # Two ordinary positions after a completely rejected block.
        check_counters(dict(row, ids=[1, 2, 3, 4], stop='length',
                            accepted=0, replays=4), 3, True)
        with self.assertRaises(ValueError):
            check_counters(dict(row, replays=0, proposed=0, accepted=0, rounds=0), 1, False)

    def test_scheduler_trace(self):
        def trace(*entries):
            return ['scheduler ' + json.dumps(event) for event in entries]
        admit = dict(event='admit', handle=16, queued_us=3, shared_pages=0, restored=0)
        step = dict(event='step', batch=1, decode=False, rows=4, step_us=100, wall_us=101,
                    items=[dict(handle=16, position=4, count=1)])
        end = dict(event='cancel', handle=16, position=4)
        self.assertEqual(summarize(trace(admit, step, end))['events']['cancel'], 1)
        for events in [(admit, step), (admit, step, dict(end, position=3)),
                       (admit, step, end, admit), (admit, dict(step, batch=2), end)]:
            with self.assertRaises(ValueError):
                summarize(trace(*events))

    def test_pair_denominators_and_output_parity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def write(name, rows):
                (folder / (name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            rows = [dict(self.row, input_tokens=n) for n in [128]+[8192,131072]*5]
            for name in ('a1','b1','b2','a2'):
                write(name, rows)
            for result in paired(folder).values():
                self.assertEqual(result['candidate_over_cli']['decode']['values'], [1.0]*10)
            rows[-1]['ids'] = [2,3,248046]
            write('b2', rows)
            with self.assertRaises(ValueError):
                paired(folder)

    def test_decode_fixture(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture = folder / "fixture.txt"
            sizes = [128,128,2112,128,2112,128,8192,8192]
            fixture.write_text("".join("1 "*n+"\n" for n in sizes))
            launches = ["a0","b0","b1","a1"]
            for name in launches:
                t = 2000 if name[0]=="a" else 1000
                rows = [dict(input_tokens=n, ids=[2]*96, stop="length", rounds=0,
                             accepted=0, proposed=0, capture_us=0, replays=0,
                             prefill_us=t, decode_us=t if i else 5000)
                        for i,n in enumerate(sizes)]
                dest = folder / (name+".jsonl")
                dest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            result = score_decode(folder, fixture, launches, 0, False)
            self.assertEqual(result["speedup"]["all"]["decode"]["n"],14)
            self.assertEqual(result["speedup"]["8192"]["seconds"]["values"],[2.0]*4)
            reverse = ["b0","a0","a1","b1"]
            other = score_decode(folder, fixture, reverse, 0, False, baab=True)
            self.assertEqual(other["order"], reverse)
            self.assertEqual(other["speedup"], result["speedup"])
            rows[-1]["ids"][-1] = 8
            dest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaises(ValueError):
                score_decode(folder,fixture,launches,0,False)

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
