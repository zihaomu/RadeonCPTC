#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute Direct rates, output parity and control spreads from the numeric archive."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
data = json.loads((root/"runs.json").read_text())
for name, ex in data.items():
    plan = ex["plan"]
    runs = ex["runs"]
    assert ex["commit"].startswith(ex["build"]) and len(ex["commit"]) == 40
    assert all(len(h) == 64 for h in ex["sha256"].values())
    for artifact in ["draft", "model"]:
        assert ex["sha256"][artifact] == data["long128"]["sha256"][artifact]
    assert [r["arm"] for r in runs] == plan["order"]
    if name in ("extra128", "large128"):
        assert plan["input_sha256"] == data["long128"]["plan"]["input_sha256"]
        oracle = data["long128"]["runs"][0]["results"][0]["output_sha256"]
    elif name == "million":
        oracle = ex["historical_control"]["output_sha256"]
        for side, series in ex["progress_ms"].items():
            assert [p for p, _ in series] == [i*131072 for i in range(1, 8)] + [1048448]
            prev, start = 0, 0
            for pos, end in series:
                assert end > start
                print(side, pos, f"{1000*(pos-prev)/(end-start):.1f} tok/s")
                prev, start = pos, end
    else:
        assert runs[0]["arm"] == runs[-1]["arm"] == "base"
        oracle = runs[0]["results"][0]["output_sha256"]
    control = {r["arm"]: r["results"][0]["output_sha256"] for r in runs}
    if "historical_control" in ex:
        assert oracle == ex["historical_control"]["output_sha256"]
    print(name, ex["build"], "TP", plan["tp"])
    for run in runs:
        arm = run["arm"]
        replies = run["results"]
        assert [r["input_tokens"] for r in replies] == plan["lengths"]
        for row in replies:
            assert row["generated"] == plan["max_new"] and row["stop"] == "length"
            assert row["prefill_us"] > 0 and row["decode_us"] > 0 and row["replays"] > 0
            assert 0 <= row["accepted"] <= row["proposed"] <= 7*row["rounds"]
            assert (row["first_diff"] is None) == (row["output_sha256"] == oracle)
            if arm == "pack":
                assert row["output_sha256"] == control["i8"]
            elif arm == "i8" or (name == "audit" and arm in ("trunk1k", "trunk2k")):
                assert row["first_diff"] == (1 if arm == "i8" else 9)
            else:
                assert row["output_sha256"] == oracle
        if name in ("fix1", "warm") and arm not in ("i8", "pack"):
            assert oracle == data["audit"]["runs"][0]["results"][0]["output_sha256"]
        if plan["audit"]:
            n = replies[0]["generated"]-1
            assert run["meta"]["greedy_suffix_ids"] == n
            if arm in {"six", "four", "eight", "register"}:
                expected = plan["arms"][arm]["env"]["RCPTC_DFLASH_WIDTH"]
                assert max(t["rows"] for t in run["widths"]) == int(expected)
            if arm == "auto":
                assert {k["variant"] for k in run["kernels"]} == {0, 1} or plan["tp"] == 2
            assert sum(t["tokens"] for t in run["widths"]) == n
            assert sum(t["calls"] for t in run["widths"] if t["rows"] > 1) == replies[0]["rounds"]
        else:
            assert not run["widths"] and "greedy_suffix_ids" not in run["meta"]
        measured = replies[1:] if name == "warm" else replies
        assert len(measured) == run["summary"]["n"]
        values = dict(prefill=median(r["input_tokens"]*1e6/r["prefill_us"] for r in measured),
                      decode=median((r["generated"]-1)*1e6/r["decode_us"] for r in measured),
                      ttft=median(r["prefill_us"]/1e6 for r in measured),
                      e2e=median((r["prefill_us"]+r["decode_us"])/1e6 for r in measured),
                      kept=median(1+r["accepted"]/r["rounds"] if r["rounds"] else 1 for r in measured))
        for key, value in values.items():
            assert abs(value-run["summary"][key]) < 0.000051
        print(f'{arm:10s}', " ".join(f"{k}={v:.3f}" for k, v in values.items()))
    if name in ("extra128", "large128", "million"):
        continue
    for metric in ["prefill", "decode"]:
        a, b = (r["summary"][metric] for r in [runs[0], runs[-1]])
        print(f"{metric} baseline relative range {abs(b-a)/median([a,b]):.2%}")

quality = json.loads((root/"quality.json").read_text())
assert quality["warm_total"] == sum(len(r["results"]) for r in data["warm"]["runs"])
assert 0 <= quality["warm_addition_passed"] <= quality["warm_total"]
for name, check in quality["checks"].items():
    case, = check["cases"]
    if name == "extended":
        assert 128 <= case["length"] <= 2048 and case["input_tokens"] == 131072
        print("extended prefix matches", case["first_128_sha256"] == data["large128"]["runs"][0]["results"][0]["output_sha256"])
    else:
        req = data[name]["runs"][0]["results"][0]
        assert case["length"] == req["generated"] and case["stop"] == req["stop"]
    assert case["complete_blocks"] >= case["parseable"] >= 0
    print(name, "receipt in first line", case["first_line_contains_receipt"],
          "functions", case["code_functions"], "tests", case["test_functions"])
