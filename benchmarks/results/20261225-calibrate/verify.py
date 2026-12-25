"""Recompute the published Direct results using the Python standard library."""
import hashlib
import json
from pathlib import Path
from statistics import median


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def stats(runs, only=None):
    """One warm prompt per restart. Request times are in microseconds. Progress uses milliseconds."""
    samples = [row for run in runs for row in run["rows"][run["warmup"]:]
               if only is None or row["input"] == only]
    n = sum(r["n"] - 1 for r in samples)
    calls = sum(r["replays"] - r["rounds"] for r in samples)
    rounds = sum(r["rounds"] for r in samples)
    single = calls - rounds
    us = sum(r["decode_us"] for r in samples)
    wide = [r["widths"]["8"] for r in samples if "8" in r["widths"]]
    four = sum(sum(row["kept"][3:]) for row in samples)
    return dict(four=four, four_pct=100*four / calls, prefill=sum(r["input"] for r in samples) * 1e6 / sum(r["prefill_us"] for r in samples),
                decode=n * 1e6 / us, tokens=n / calls, accepted=sum(r["accepted"] for r in samples) / rounds,
                per_round=(n - single) / rounds, ms=us / calls / 1000, calls=calls,
                eight=sum(t[2] for t in wide) / max(1, sum(t[0] for t in wide)) / 1000,
                decode_tokens=n, rounds=rounds, single=single)


def segments(run):
    """Approximate speeds at 128K boundaries. CLI progress uses a process clock."""
    row, = run["rows"]
    prev, elapsed = 0, 0
    points = run["prefill_progress"]
    check(points[-1][0] == row["input"], "missing last progress sample")
    start = points[-1][1] - row["prefill_us"]/1000
    result = []
    for pos, ms in points:
        if pos % 131072 and pos != row["input"]:
            continue
        check(pos > prev and ms > start + elapsed, "nonmonotonic prefill progress")
        result.append(1000 * (pos - prev) / (ms - start - elapsed))
        prev, elapsed = pos, ms - start
    check(len(result) == 8, "missing 128K interval")
    return result


def teacher_summary(data):
    for name in ("fit.json", "distilled.txt"):
        raw = Path(__file__).with_name(name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == data["sha"][name], name + " hash")
    bands = json.loads(Path(__file__).with_name("fit.json").read_text())
    check([b["band"] for b in bands] == [0, 1, 2], "position bands")
    n = sum(b["holdout"] for b in bands)
    output = {"holdout": n, "reachable": sum(b["reachable"] for b in bands)}
    for policy in ("original", "distilled"):
        check(all(0 <= b[policy]["correct"] <= b["reachable"] <= b["holdout"] and
                  0 <= b[policy]["brier"] <= 1 for b in bands), "conditional hits")
        output[policy] = dict(correct=sum(b[policy]["correct"] for b in bands),
                              brier=sum(b[policy]["brier"]*b["holdout"] for b in bands)/n)
    return output


def validate_all(data):
    teacher_summary(data)
    for name, run in data["runs"].items():
        check(run["monitor"] != "sampled" or run["foreign_samples"] == 0, name + " co-tenancy")
        check("TEACHER_TRACE" not in run["flags"], name + " teacher overhead")
        if "DRAFT_POLICY" in run["flags"]:
            check(run["flags"]["DRAFT_POLICY"] == "distilled.txt", name + " policy")
        if "TRACE_BALANCE" in run["flags"]:
            windows, remote, gap = run["balance"]
            count = sum(r["widths"].get("8", [0])[0] for r in run["rows"])
            check(0 < windows == 40*count and 0 <= remote <= windows*64 and
                  abs(windows*64-2*remote) <= gap <= windows*64, name + " owner loads")
        lengths = data["inputs"][run["fixture"]]
        check(run["outputs"] == data["outputs"][run["fixture"]], name + " target disagreement")
        check([row["input"] for row in run["rows"]] == lengths, name + " prompt lengths")
        check(run["warmup"] == int(len(lengths) > 1), name + " warmup")
        check(len(run["outputs"]) == 64, name + " output digest")
        check(run["binary"] in data["binaries"], name + " no build provenance")
        check(len(run["gpus"]) in (1, 2), name + " wrong GPU count")
        if run["fixture"] == "code-1m":
            segments(run)
        calls = 0
        for row in run["rows"]:
            n = row["n"] - 1
            check(row["prefill_us"] > 0 and row["decode_us"] > 0 and n > 0, name + " invalid time")
            check(row["input"] + n <= run["capacity"] <= 1048576, name + " capacity")
            widths = row["widths"]
            check(set(widths) <= {"1", "2", "4", "8"}, name + " width")
            total = proposed = emitted = 0
            for w, (num, tokens, us) in widths.items():
                check(0 < num <= tokens <= int(w)*num and us > 0, name + " invalid width totals")
                total += num
                proposed += (int(w)-1)*num
                emitted += tokens
            rounds = total - widths.get("1", [0])[0]
            check(row["rounds"] == rounds and row["replays"] == total + rounds, name + " graph")
            check(row["proposed"] == proposed and n == emitted, name + " width counters")
            check(0 <= row["shortened"] <= rounds, name + " shortened rounds")
            check(0 <= row["accepted"] <= proposed and
                  0 <= row["accepted"] + total - n <= int(row["eos"]), name + " matched EOS")
            check(row["head"] == proposed + 4*row["shortened"], name + " draft head")
            check(len(row["kept"]) == 8 and min(row["kept"]) >= 0 and sum(row["kept"]) == total and
                  sum(i * k for i, k in enumerate(row["kept"], 1)) == n, name + " committed lengths")
            calls += total
            if "AUDIT_GREEDY" in run["flags"]:
                check(row["audited"] == n and row["audit_us"] > 0, name + " eager audit")
                calls += n
        if len(run["gpus"]) == 2:
            layers = 40 - 5 * run["flags"].get("LOCAL_SPAN", 0)
            expected = sum((m+511)//512 * layers + 1 for m in lengths) + (layers+1)*calls
            check(run["peer"][0] == expected, name + " peer exchanges")
    if "owner_study" in data:
        study = data["owner_study"]
        layout = "".join("1" if r[4] < r[2] else "0" for r in study["fit"]["layers"])
        check(layout == study["layout"] and len(layout) == 40, "trained owner map")
        for kind, run in [("fit", "owner_fit"), ("evaluation", "owner_eval")]:
            rows = study[kind]["layers"]
            calls = sum(r["widths"].get("8", [0])[0] for r in data["runs"][run]["rows"])
            check(len(rows) == 40 and all(r[0] == calls for r in rows), "missing routes")
            for label, mask in [("contiguous", "0"*40), ("striped", "1"*40), ("selected", layout)]:
                m = study[kind][label]
                remote = sum(r[1+2*int(b)] for r, b in zip(rows, mask))
                gap = sum(r[2+2*int(b)] for r, b in zip(rows, mask))
                n = 40*calls*64
                check((m["routes"], m["remote"], m["absolute_gap"]) == (n, remote, gap) and
                      (m["remote_share"], m["normalized_gap"]) == (remote/n, gap/n), "route totals")
    for group in data.get("fixed", []):
        def decisions(key):
            return [(r["accepted"], r["proposed"], r["rounds"], r["replays"], r["kept"])
                    for r in data["runs"][key]["rows"]]
        check(all(decisions(key) == decisions(group[0]) for key in group), "fixed widths differ")
    for group in data.get("groups", {}).values():
        first = data["runs"][group[0]]
        for key in group:
            other = data["runs"][key]
            check(other["monitor"] == "sampled" and not other["foreign_samples"], key + " contention")
            check(all(other[k] == first[k] for k in ["binary", "flags", "fixture", "gpus", "capacity"]),
                  key + " different experimental arm")
    for label, pairs in data["operators"].items():
        check(len(pairs) == 10 and all(len(p) == 2 and min(p) > 0 for p in pairs), label + " bad pair")


if __name__ == "__main__":
    record = json.loads(Path(__file__).with_name("runs.json").read_text())
    validate_all(record)
    print("Teacher conditional holdout", teacher_summary(record))
    print("run                    prefill   decode  IDs/call  IDs/round    hits   ms/8   timing")
    for label, result in record["runs"].items():
        s = stats([result])
        print(f"{label:20} {s['prefill']:9.2f} {s['decode']:8.2f} {s['tokens']:9.3f} "
              f"{s['per_round']:10.3f} {s['accepted']:7.3f} {s['eight']:6.2f}   {result['monitor']}")
        if result["fixture"] == "code-1m":
            print(label, "prefill by 128K segment", *(round(rate) for rate in segments(result)))
    for label, names in record.get("groups", {}).items():
        print(label, {k: round(v, 3) for k, v in stats([record["runs"][n] for n in names]).items()})
    print("operator                 baseline / variant (median us)")
    for label, pairs in record["operators"].items():
        print(f"{label:20}", *(round(median(column), 2) for column in zip(*pairs)))
