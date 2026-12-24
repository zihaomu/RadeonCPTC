"""Small, deterministic regression checks for the paired speed report."""
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from summarize import LENGTHS, cases, compare, interval
from kernel_summary import summary
import depth_probe
import native_diff
from acceptance import evaluate, quality_checks, speed


class ReportTest(unittest.TestCase):
    def test_native_snapshot_diff(self):
        def state(handle):
            layers = {str(i): {} for i in range(40)}
            layers['3']['kv'] = ['first', handle]
            return dict(state=layers, pending=1, emitted=1, stop='', history=[1, 2],
                        scope='test', key=dict(tp=1))
        result = native_diff.compare(state('left'), state('right'))
        self.assertEqual(result['first_page'], {'3.kv': 1})
        self.assertEqual(result['changed_layers'], [dict(layer=3, fields=['kv'])])
        self.assertTrue(result['cursor_equal'])
        with self.assertRaises(ValueError):
            native_diff.compare(state('a'), dict(state('b'), history=[3, 4]))

    def test_depth_margins(self):
        def row(i):
            return dict(id=i, logprob=-0.4, top_logprobs=[
                dict(id=i, logprob=-0.4), dict(id=3-i, logprob=-0.5)])
        a = ([1,1], [row(1),row(1)], 0)
        b = ([1,2], [row(1),row(2)], 6)
        report = depth_probe.compare(a,b)
        self.assertEqual(report["first_difference"],1)
        self.assertAlmostEqual(report["mtp3"]["margin"]["chosen_minus_other"],0.1)
        for invalid in ((b[0],a[1],6),(b[0],b[1],0),([1],[row(1)],6)):
            self.assertNotIn("margin",depth_probe.compare(a,invalid)["mtp0"])
        self.assertIsNone(depth_probe.margin(row(1),9)["chosen_minus_other"])
        with self.assertRaises(ValueError):
            depth_probe.margin(dict(row(1),logprob=-0.8),2)

    def test_windows(self):
        self.assertEqual(LENGTHS["windows"],(8192,131072,1048256))
        observed = cases("windows",1) + cases("windows",2)
        self.assertEqual(observed,["zh211","code212","en213","find214"])
        self.assertEqual(observed,[cases(s,b)[0] for s in ("long","extended") for b in (1,2)])
        for block in (1,2):
            self.assertEqual(len(set(cases("short",block))),8)
        with self.assertRaises(ValueError):
            cases("windows",0)

    def test_ratios(self):
        def row(rate, wall):
            return dict(prefill=rate, decode=rate, ttft=wall/2, e2e=wall, output=13,
                        accepted=3, submitted=9, steps_decode=7, step_ns_decode=63000000)
        pairs = [dict(A=row(x, wall), N=row(y, wall*2), block=b)
                 for x,y,b,wall in [(1,4,1,5),(20,20,1,7),(10,30,2,12)]]
        result = compare(pairs)
        self.assertEqual(result["decode"]["ratio"],3)
        self.assertEqual(result["e2e"]["ratio"],.5)
        self.assertEqual(result["N"]["step_ms"],9.)
        self.assertIsNone(result["e2e"]["interval"])
        self.assertEqual(interval([1.0]*16),[1.,1.])

    def test_direct_service_reports(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks/results"
        for path in root.glob("*/online.json"):
            with self.subTest(report=path.parent.name):
                online = json.loads(path.read_text())
                for run in online["sse"]:
                    for name in ("first_ms", "total_ms"):
                        self.assertEqual(run[name]["n"], run["requests"])
                    for name in ("first_ms", "gap_ms", "total_ms"):
                        metric = run[name]
                        self.assertLessEqual(metric["p50"], metric["p95"])
                        self.assertLessEqual(metric["p95"], metric["p99"])
                for trace in online["trace"].values():
                    events = trace["events"]
                    self.assertEqual(events["admit"], events["finish"] + events["cancel"])
                    decodes = sum(trace["decode_batches_by_requests"].values())
                    self.assertEqual(decodes, trace["decode_step_us"]["n"])
                    self.assertEqual(events["step"], decodes + trace["prefill_step_us"]["n"])
                pairs = json.loads(path.with_name("pairs.json").read_text())
                for group in pairs.values():
                    for metric in group["candidate_over_cli"].values():
                        values = sorted(metric["values"])
                        self.assertEqual(len(values), metric["n"])
                        self.assertEqual(median(values), metric["median"])
                        self.assertEqual([values[1], values[-2]], metric["interval"])
                restore = json.loads(path.with_name("restore.json").read_text())
                for mode in ("ram", "warm_file", "cold_file"):
                    self.assertEqual(restore[mode]["restored_tokens"], restore["input_tokens"])
                    self.assertEqual(restore[mode]["replayed_prefix_tokens"], 0)
                    self.assertEqual(restore[mode]["consumed"], restore["recompute"]["consumed"])
                self.assertEqual(restore["ram"]["read_bytes"], 0)
                self.assertEqual(restore["cold_file"]["read_bytes"], restore["save"]["written_bytes"])

    def test_published_pairs(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks/results"
        for file in [*root.glob("*/service.json"),*root.glob("*/extended.json"),
                     *root.glob("*/packaged.json")]:
            groups = json.loads(file.read_text())
            for name, group in groups.items():
                with self.subTest(report=file.parent.name, group=name):
                    pairs = group["data"]
                    checks = speed(group)
                    if len(pairs) < 8:
                        self.assertTrue(all(c["uncertain"] for c in checks.values()))

    def test_full_checkpoint_evidence(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks/results/20261222-full"
        def read(name):
            return json.loads((root/(name+".json")).read_text())
        gsm, holdout, quality = read("gsm"), read("holdout"), read("quality")
        extra = read("confirm-top1")
        rows = extra["paired_counts"]
        self.assertEqual(len(rows),128)
        self.assertEqual(extra["positions"],len(rows)*256)
        for arm in ("iqr","candidate"):
            self.assertEqual(sum(r[arm] for r in rows)/extra["positions"],extra["arms"][arm]["overall"])
            for family,rate in extra["arms"][arm]["by_family"].items():
                scores = [r[arm] for r in rows if r["family"]==family]
                self.assertEqual(len(scores),32)
                self.assertEqual(sum(scores)/(32*256),rate)
        self.assertEqual(extra["difference"],extra["arms"]["candidate"]["overall"]-
                         extra["arms"]["iqr"]["overall"])
        self.assertEqual(extra["within_budget"],extra["interval"][0]>=-0.005)
        paired = read("paired")
        self.assertEqual(evaluate(paired,quality,"windows"),read("verdict"))
        for name, group in paired.items():
            suite, n = name.split("-")
            expected = {(i,f"n{n}-{key}") for i in (1,2) for key in cases(suite,i)}
            self.assertEqual({(p["block"],p["case"]) for p in group["data"]},expected)
            if name in ("windows-8192","windows-131072"):
                speed(group)
        original = read("inspection")["sha256"]
        recovery = read("recovery")
        self.assertEqual(original,recovery["source_sha256"])
        self.assertEqual(original,recovery["restored_sha256"])
        self.assertEqual(recovery["kept"],recovery["reused"])
        self.assertEqual(recovery["removed"],sum(recovery["removed_by_scheme"].values()))
        probes, depth = read("margins"), read("depth")
        for d in ("0","3"):
            self.assertEqual(depth["builtin"+d],depth["host"+d])
            self.assertEqual(depth["builtin"+d],[r["mtp"+d]["plain_sha"]
                                                 for r in probes["i4r-wht6"]["samples"]])
        self.assertEqual(quality["difference"],holdout["intervals"]["iqr"])
        self.assertEqual(quality["gsm8k_ci"],gsm["paired"]["iqr"]["ci"])
        for key, issues in gsm["issue_ids"].items():
            for field, ids in issues.items():
                self.assertEqual(gsm["arms"][key][field],len(set(ids)))
                self.assertTrue(all(0 <= i < 1319 for i in ids))
        for arm, comparison in gsm["paired"].items():
            self.assertEqual(comparison["pairs"],1319)
            self.assertTrue(set(comparison["regressed"]).isdisjoint(comparison["gained"]))
            self.assertEqual(gsm["arms"][arm]["correct"]+len(comparison["gained"])
                             -len(comparison["regressed"]),gsm["arms"]["candidate"]["correct"])
        for key, bursts in [("tp1",300),("tp2",60)]:
            run = read("traffic")[key]
            self.assertTrue(run["post_traffic_replay"])
            s = run["summary"]
            self.assertEqual(s["counts"],dict(complete=7*bursts, disconnected=bursts))
            self.assertEqual(s["peak_running"],4)
            self.assertEqual(s["initial"],s["final"])
            self.assertFalse(any(s["final"].values()))

    def test_quality_bounds(self):
        data = dict(difference=dict(kl=[0.9,1.05],top1=[-0.005,0.002]),
                    gsm8k_ci=[-0.01,0.01])
        self.assertTrue(all(c["within_budget"] for c in quality_checks(data).values()))
        data["difference"]["top1"][0] = -0.0051
        self.assertFalse(quality_checks(data)["top1_difference"]["within_budget"])
        data["difference"]["kl"] = [1.1,0.9]
        with self.assertRaises(ValueError):
            quality_checks(data)

    def test_kernel_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"down.txt"
            lines = [f"{m} {r} {label} {v}\n" for m in (1,4,257,2048)
                     for r in range(9) for label,v in zip("ANS",(4,2,1))]
            p.write_text("".join(lines))
            self.assertEqual(summary(p)[257]["speedup_vs_A"], {"N":2,"S":4})
            for broken in (lines[1:],lines+[lines[0]]):
                p.write_text("".join(broken))
                with self.assertRaises(ValueError):
                    summary(p)


if __name__ == "__main__":
    unittest.main()
