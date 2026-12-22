"""Audit paired TP2 runs, then publish compact data without prompts or completions."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics as stats


def read(path):
    return json.loads(path.read_text())


def cases(suite, block):
    if suite == "extended":
        return [["en213"], ["find214"]][block-1]
    if suite == "long":
        return [["zh211"], ["code212"]][block-1]
    return [f"{t}{seed}" for seed in (209 + 2*block, 210 + 2*block)
            for t in ("zh", "en", "find", "code")]


def collect(folder, length, block, suite):
    info = read(folder/"info.json")
    engine = info["engine"]
    observed = (engine["arch"], engine["tensor_parallel"], engine["tp_wire"],
                engine["prefix_cache"], engine["max_num_batched_tokens"],
                engine["speculation"]["depth"], info["server"]["max_num_seqs"],
                info["server"]["max_model_len"])
    if observed != ("qwen4exp", 2, "wht6", False, 2048, 3, 1, 1048576):
        raise ValueError(f"configuration mismatch in {folder} {observed}")
    expected = {f"n{length}-{c}" for c in cases(suite, block)}
    files = sorted(folder.glob(f"n{length}-*-audit.json"))
    if {p.name[:-11] for p in files} != expected:
        raise ValueError(f"incomplete case set in {folder}")
    result = {}
    for path in files:
        r = read(path)
        case = r["case"]
        if (not r["valid"] or not all(r["checks"].values()) or r["forced"] or r["cap"] != 256
                or r["context"] != length or r["hit_gap"] or r["depth3_gap"]
                or any(not (math.isfinite(r[k]) and r[k] > 0)
                       for k in ["prefill", "decode", "ttft", "e2e"])
                or path.name != case + "-audit.json"):
            raise ValueError(f"invalid sample {path}")
        meta = read(folder / (case + ".json"))
        delta = {k: meta["stats_after"][k]-meta["stats_before"][k]
                 for k in ("step_ns_decode", "steps_decode")}
        if min(delta.values()) <= 0:
            raise ValueError(f"missing decode stats in {path}")
        result[case] = {k: r[k] for k in ("prompt_sha", "output_sha", "output", "prefill",
                                          "decode", "e2e", "ttft", "accepted", "submitted",
                                          "positions", "finish")}
        result[case].update(delta)
    return result


def interval(xs):
    if len(xs) < 8:
        return None
    rng = random.Random(9387)
    boot = sorted(stats.median(rng.choices(xs, k=len(xs))) for _ in range(10000))
    return [boot[249], boot[9749]]


def compare(pairs):
    result = {"pairs": len(pairs)}
    for arm in ("A", "N"):
        rows = [p[arm] for p in pairs]
        summary = {k: stats.median(r[k] for r in rows) for k in ("prefill","decode","ttft","e2e")}
        summary.update({k: sum(r[k] for r in rows) for k in
                        ("accepted", "submitted", "output", "steps_decode", "step_ns_decode")})
        summary["acceptance"] = summary["accepted"]/summary["submitted"]
        summary["step_ms"] = summary["step_ns_decode"]/summary["steps_decode"]/1e6
        result[arm] = summary
    for key in ("prefill", "decode", "e2e"):
        a, n = ("A", "N") if key == "e2e" else ("N", "A")
        ratios = [p[a][key]/p[n][key] for p in pairs]
        result[key] = {"ratio": stats.median(ratios), "interval": interval(ratios),
                       "wins": sum(x >= 1 for x in ratios),
                       "by_start": [stats.median(x for x, p in zip(ratios,pairs) if p["block"]==b)
                                    for b in [1,2]]}
    return result


def summarize(root, suites, reference=None):
    report = {}
    for suite in suites:
        for n in (8192, 131072 if suite == "short" else 1048256):
            pairs = []
            for i in (1,2):
                arms = {}
                for arm in "AN":
                    folder = Path(f"{suite}-{i}-{arm}")/"0"
                    arms[arm] = collect(root/folder, n, i, suite)
                    if reference:
                        original = collect(reference/folder, n, i, suite)
                        for name, sample in arms[arm].items():
                            sample["matches_reference"] = all(
                                sample[k] == original[name][k] for k in
                                ("prompt_sha","output_sha","output","submitted","accepted","positions"))
                for key, a in arms["A"].items():
                    candidate = arms["N"][key]
                    if a["prompt_sha"] != candidate["prompt_sha"]:
                        raise ValueError(f"prompt mismatch at {key}")
                    pairs.append(dict(case=key, block=i, A=a, N=candidate))
            report[f"{suite}-{n}"] = dict(summary=compare(pairs), data=pairs)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--suite", choices=("short", "long", "extended"), action="append")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.suite or ["short", "long"], args.reference),
                     indent=2, allow_nan=False))
