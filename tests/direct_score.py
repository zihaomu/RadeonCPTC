"""Portable checks for ID comparisons and the timing denominator."""
import json
from pathlib import Path
from statistics import median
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
from direct_windows import calls as count_windows, analyze as analyze_windows
from direct_tp2 import expert_bytes, expected_traffic


class Score(unittest.TestCase):
    row = dict(input_tokens=4, ids=[1, 2, 248046], stop='eos',
               prefill_us=200000, decode_us=50000)

    def test_adaptive_windows(self):
        row = dict(self.row, ids=list(range(8)), rounds=2, proposed=10, accepted=4,
                   replays=5, capture_us=0, stop='length')
        self.assertEqual(count_windows(row), 3)
        self.assertEqual(count_windows(dict(row, stop='eos', accepted=5)), 3)
        self.assertIsNone(count_windows(dict(row, stop='eos', replays=0)))
        with self.assertRaises(ValueError):
            count_windows(dict(row, replays=6))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'adaptive.jsonl'
            path.write_text((json.dumps(row)+'\n')*2)
            log = path.with_suffix('.log')
            log.write_text(('verify_width=8 calls=1 tokens=4 us=10\n'
                            'verify_width=4 calls=1 tokens=2 us=5\n'
                            'verify_width=1 calls=1 tokens=1 us=3\n')*2)
            result = analyze_windows([row, row], path)
            self.assertFalse(result['differences'])
            self.assertEqual(result['warm']['calls'], 3)
            log.write_text('verify_width=8 calls=6 tokens=14 us=40\n')
            with self.assertRaises(ValueError):
                analyze_windows([row, row], path)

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

    def test_compact_packets(self):
        self.assertEqual([expert_bytes(i,False) for i in range(1,5)],
                         [49664,95744,141824,188416])
        self.assertEqual([expert_bytes(i,True) for i in range(1,5)],
                         [32256,62976,94208,124928])
        row = dict(input_tokens=128,stop='length',output=8,rounds=2,accepted=4)
        for tokens, extra in ((128, 0), (513, 17408)):
            rows = [dict(row,input_tokens=tokens)]
            before = expected_traffic(rows,3,False)
            after = expected_traffic(rows,3,True)
            self.assertEqual(before['bytes']-after['bytes'], (2*63488+17408+extra)*40)
            self.assertEqual(before['projections'], 1+81+2*84+80*((tokens+511)//512))
        with self.assertRaises(ValueError):
            expected_traffic([dict(row,stop='eos')],3,True)

    def test_previous_peer_counters(self):
        # Compare the packet model against physical runs before compact routing.
        root_dir = root/'benchmarks/results'
        layout = json.loads((root_dir/'20261224-gdn/packet-layout.json').read_text())
        for item in layout['bytes']:
            n = item['rows']
            self.assertEqual(item['previous'],expert_bytes(n,False))
            self.assertEqual(item['current'],expert_bytes(n,True))
            self.assertEqual(item['saved'],item['previous']-item['current'])
        totals = layout['full_fixture_including_prefill_and_vocabulary']
        for label, depth in [('tp2',0), ('spec',3)]:
            report = json.loads((root_dir/'20261224-decode'/(label+'.json')).read_text())
            rows = report['launches'][label+'-b0']
            self.assertEqual(expected_traffic(rows,depth,False), totals[str(depth)]['previous'])
            self.assertEqual(expected_traffic(rows,depth,True), totals[str(depth)]['current_estimate'])

    def test_gdn_service_and_split_graph(self):
        folder = root/'benchmarks/results/20261224-gdn'
        matrix = json.loads((folder/'matrix.json').read_text())
        before = json.loads((folder.parent/'20261224-decode/matrix.json').read_text())
        split = json.loads((folder/'two-stream.json').read_text())
        self.assertEqual((split['physical_devices'],split['peer_to_peer']), (1,False))
        self.assertEqual(split['indices'],[0,5,6,7,10])
        self.assertEqual(set(split['modes']), {'graph-0','graph-1','graph-2','graph-3',
                                               'explicit-0','explicit-3'})
        fields = ['input','output','ids_sha256','stop','accepted','proposed','rounds','replays']
        for depth in range(4):
            name = 'final-tp1-'+str(depth)
            svc = matrix[name]
            self.assertTrue(svc['same_ids_and_stop'] and svc['repeat_128'])
            self.assertEqual(len(svc['requests']),11)
            for row, old in zip(svc['requests'],before[name]['requests'],strict=True):
                self.assertEqual([row[k] for k in fields],[old[k] for k in fields])
            selected = [svc['requests'][i] for i in split['indices']]
            rows = [dict(r,input_tokens=r['input']) for r in selected]
            traffic = expected_traffic(rows,depth,True)
            for mode in ('graph','explicit') if depth in (0,3) else ('graph',):
                run = split['modes'][mode+'-'+str(depth)]
                self.assertEqual(run['counter'],traffic)
                for result, row in zip(run['requests'],selected,strict=True):
                    expected = {k:row[k] for k in fields}
                    if mode=='explicit':
                        expected['replays'] = 0
                    self.assertEqual(result,expected)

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
            with self.assertRaises(ValueError):
                score_decode(folder,fixture,launches,0,False,candidate_graph=True)
            for name in ('b0','b1'):
                path = folder / (name+'.jsonl')
                signals = [dict(json.loads(line),replays=95) for line in path.read_text().splitlines()]
                path.write_text("".join(json.dumps(r)+"\n" for r in signals))
            mixed = score_decode(folder,fixture,launches,0,False,candidate_graph=True)
            self.assertEqual(mixed["speedup"], result["speedup"])
            rows[-1]["ids"][-1] = 8
            dest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaises(ValueError):
                score_decode(folder,fixture,launches,0,False,candidate_graph=True)

    def test_published_decode(self):
        # Check the public timings independently without weights or prompt text.
        folder = root / 'benchmarks/results/20261224-decode'
        oracle = None
        fixture = None
        ratios = {}
        gdn = folder.parent/'20261224-gdn'
        old = [('tp2', 0, False), ('repeat', 0, False), ('spec', 3, False), ('tp1', 0, True)]
        for mode, depth, graph in old + [('gdn-inputs', 0, True), ('gdn-full', 0, True)]:
            is_gdn = mode.startswith('gdn-')
            name = 'tp1' if mode == 'gdn-full' else mode
            report = json.loads(((gdn if is_gdn else folder) / (name + '.json')).read_text())
            self.assertEqual((report['mtp'], report['graph']), (depth, graph))
            self.assertTrue(report['all_ids_stops_counters_match'])
            fixture = fixture or report['fixture_sha256']
            self.assertEqual(report['fixture_sha256'], fixture)
            baab = mode == 'repeat'
            self.assertEqual(report['design'], 'BAAB' if baab else 'ABBA')
            order = ('b0','a0','a1','b1') if baab else ('a0','b0','b1','a1')
            names = ['aa1','gf0','gf1','aa2'] if mode=='gdn-inputs' else [name+'-'+s for s in order]
            self.assertEqual(report['order'], names)
            runs = [report['launches'][key] for key in report['order']]
            counters = None
            for rows in runs:
                self.assertEqual([r['input_tokens'] for r in rows],
                                 [128,128,2112,128,2112,128,8192,8192])
                outputs = [r['output_sha256'] for r in rows]
                oracle = oracle or outputs
                self.assertEqual(outputs, oracle)
                current = [(r['accepted'],r['proposed'],r['rounds']) for r in rows]
                counters = counters or current
                self.assertEqual(current, counters)
                for row in rows:
                    self.assertEqual((row['stop'],row['output']), ('length',96))
                    self.assertEqual(row['proposed'], depth*row['rounds'])
                    self.assertLessEqual(row['accepted'], row['proposed'])
                    self.assertEqual(row['replays'], 95 if graph else 0)
            if baab:
                runs = [runs[1],runs[0],runs[3],runs[2]]
            pairs = list(zip(runs[0][1:],runs[1][1:])) + list(zip(runs[3][1:],runs[2][1:]))
            self.assertEqual(set(report['speedup']), {'128','2112','8192','all'})
            for key, data in report['speedup'].items():
                samples = [(x,y) for x,y in pairs if key=='all' or str(x['input_tokens'])==key]
                for metric, fields in [('prefill',('prefill_us',)), ('decode',('decode_us',)),
                                       ('seconds',('prefill_us','decode_us'))]:
                    values = [sum(x[f] for f in fields)/sum(y[f] for f in fields) for x,y in samples]
                    entry = data[metric]
                    group = 'tp2' if mode == 'repeat' else mode
                    if not is_gdn:
                        ratios.setdefault((group, key, metric), []).extend(values)
                    self.assertEqual(entry['n'], len(values))
                    for a,b in zip(values, entry['values'], strict=True):
                        self.assertAlmostEqual(a,b)
                    self.assertAlmostEqual(median(values), entry['median'])
                    self.assertAlmostEqual(sorted(values)[1], entry['inner_range'][0])
                    self.assertAlmostEqual(sorted(values)[-2], entry['inner_range'][1])

        pooled = json.loads((folder/'pooled.json').read_text())
        for (group, key, metric), values in ratios.items():
            entry = pooled[group][key]['paired'][metric]
            self.assertEqual(entry['n'], len(values))
            self.assertAlmostEqual(entry['median'], median(values))
            self.assertEqual(entry['wins'], sum(x > 1 for x in values))

    def test_decode_service_results(self):
        folder = root / 'benchmarks/results/20261224-decode'
        matrix = json.loads((folder/'matrix.json').read_text())
        self.assertEqual(len(matrix),8)
        windows = json.loads((folder/'window.json').read_text())
        tasks = json.loads((folder/'tasks.json').read_text())
        for groups, count in [(matrix,11),(windows,4)]:
            reference = None
            for key, data in groups.items():
                self.assertTrue(data['same_ids_and_stop'])
                self.assertEqual(len(data['requests']),count)
                output = [(r['ids_sha256'],r['output'],r['stop']) for r in data['requests']]
                reference = reference or output
                self.assertEqual(output,reference)
                checks = tasks['window-'+key if count==4 else key]
                self.assertEqual(checks, [True]*(4 if count==4 else 3))
        for a,b in zip(windows['base']['requests'],windows['optimized']['requests']):
            for key in ('accepted','proposed','rounds'):
                self.assertEqual(a[key],b[key])
        stream = json.loads((folder/'sse-tp2.json').read_text())
        self.assertEqual([r['input_tokens'] for r in stream],[128,8192,131072])
        for row in stream:
            self.assertTrue(row['text_and_stop_match'] and row['addition_ast'])
            self.assertEqual((row['tp'],row['cli_mtp'],row['server_mtp']),(2,0,3))
            self.assertTrue(0 < row['first_content_s'] <= row['done_s'])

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
