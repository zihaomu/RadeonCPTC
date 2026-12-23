"""Audit the TP2 DFlash2 study. Works offline and exports no completion text."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_probe import compare as compare_probe
from mtp_prompts import score, task_for
from summarize import cases, read
from run_mtp import audit, SHORT, LONG

DEPTH = dict(A=3, B=7, C=7, D=7, O=0, K=7, W=7)
TIMES = ("decode", "prefill", "ttft", "e2e")
COUNTERS = ("step_ns_decode", "steps_decode", "steps_mixed")
ARMS = "ABCD"
CONTEXTS = (8192, SHORT, LONG)


def require(ok, where):
    if not ok:
        raise ValueError(f"failed check: {where}")


def prep(folder, arm):
    info = read(folder / "info.json")
    e = info["engine"]
    server = info["server"]
    spec = e["speculation"]
    depth = DEPTH[arm]
    log = (folder / "server.log").read_text()
    threshold = 32 if arm in "DW" else 128
    require((e["arch"], e["tensor_parallel"], e["tp_wire"], e["tp_wire_min_kb"],
             e["prefix_cache"], e["max_num_batched_tokens"], server["max_num_seqs"],
             server["max_model_len"], spec.get("depth", 0)) ==
            ("qwen4exp", 2, "wht6", threshold, False, 2048, 1, 1048576, depth), folder)
    require("kv-cache-dtype i4r" in log, folder)
    if depth:
        require(spec["drafter"] == ("mtp" if arm == "A" else "dflash2"), folder)
    tree = re.findall(r"RCPTC tree steps=(\d+) branches=(\d+) reroots=(\d+) changed=(\d+)", log)
    require(bool(tree) == (arm in "CDKW"), folder)
    out = dict(depth=depth, wire_min_kib=threshold)
    if tree:
        pitch = 25 if arm in "DK" else 24
        require(f"RCPTC adaptive tree enabled: pitch {pitch}," in log, folder)
        counts = list(map(int, tree[-1]))
        require(counts == sorted(counts, reverse=True) and counts[1], folder)
        out["last_tree_snapshot"] = dict(zip(("steps", "branches", "reroots", "changed"), counts))
    return out


def sample(folder, name, depth):
    meta = read(folder / (name + ".json"))
    stream = (folder / (name + ".sse.jsonl")).read_text().splitlines()
    events = [json.loads(line) for line in stream]
    r = audit(meta, events)
    arrivals = [ev["ns"] for ev in events if isinstance(ev["event"], dict)
                and any(c.get("token_ids") for c in ev["event"].get("choices", []))]
    max_update_gap_ms = max(((b-a)/1e6 for a, b in zip(arrivals, arrivals[1:])), default=0)
    old = read(folder / (name + "-audit.json"))
    require(r["valid"] and r["cap"] == 256 and not r["forced"] and
            name == r["case"] and name.startswith(f"n{r['context']}-") and
            all(old[k] == r[k] for k in ("prompt_sha", "output_sha", *TIMES)) and
            all(math.isfinite(r[k]) and r[k] > 0 for k in TIMES), name)
    require(math.isclose(r["decode"] * r["decode_s"], r["output"] - 1, rel_tol=1e-6), name)
    positions = r["positions"]
    require(not r["hit_gap"] and len(positions) >= depth and
            r["submitted"] == (positions[0][0] * depth if depth else 0), name)
    stats = {k: meta["stats_after"][k] - meta["stats_before"][k] for k in COUNTERS}
    require(stats["steps_mixed"] == 0 and min(stats["steps_decode"], stats["step_ns_decode"]) > 0, name)
    task = task_for(name.split("-", 1)[1])
    require(task["require"] == read(folder / (name + "-task.json"))["require"], name)
    keys = ("prompt_sha", "output_sha", "output", "finish", "accepted", "submitted", "decode_s", *TIMES)
    return dict(**{k: r[k] for k in keys}, **stats, missing=len(score(r["answer"], task)),
                required=len(task["require"]), max_update_gap_ms=max_update_gap_ms,
                accepted_by_position=[a for _, a in positions])


def aggregate(rows):
    def total(k):
        return sum(r[k] for r in rows)
    n = len(rows)
    steps = total("steps_decode")
    tokens = total("output") - n
    med = {k: median(r[k] for r in rows) for k in TIMES}
    return dict(n=n, **med, tokens=tokens, steps=steps, tokens_per_step=tokens/steps,
                step_ms=total("step_ns_decode") / steps / 1e6,
                elapsed_per_step_ms=1000 * total("decode_s") / steps,
                pooled_decode=tokens / total("decode_s"),
                acceptance=total("accepted") / total("submitted") if total("submitted") else None,
                required_pass=sum(r["missing"] == 0 for r in rows),
                at_cap=sum(r["finish"] == ["length"] for r in rows),
                over400=sum(r["decode"] >= 400 for r in rows))


def paired(left, right):
    require(left.keys() == right.keys(), "case names")
    for k, v in left.items():
        require(v["prompt_sha"] == right[k]["prompt_sha"], k)
    return dict(n=len(left), identical=sum(left[k]["output_sha"] == right[k]["output_sha"] for k in left),
                **{metric: median(right[k][metric] / left[k][metric] for k in left) for metric in TIMES})


def betterbench(folder):
    j = read(folder / "bb.json")
    config = j["config"]
    weights = config["weights"]
    require((config["seed"], config["warmup"], config["runs_per_category"], config["temperature"],
             config["top_p"], config["top_k"]) == (0, 1, 5, 0.7, 0.95, 20), folder)
    categories = j["single_stream"]
    rows = [r for cat in categories.values() for r in cat]
    require(weights == dict(code=.30, reasoning=.20, prose=.15, json=.15, file_edit=.10, summarization=.10)
            and j["betterbench_version"] == "26.12.1.1", folder)
    require(len(rows) == 40 and all(len(r) == 5 for r in categories.values()) and
            all(r["ok"] and not r["cached_tokens"] and r["decode_tps"] > 0 for r in rows), folder)
    rates = {k: median(r["decode_tps"] for r in v) for k, v in categories.items()}
    signature = [(r["prompt_id"], r["prompt_tokens"]) for r in rows]
    gaps = [g for r in rows for g in r["update_gaps_ms"]]
    samples = {cat: [r["decode_tps"] for r in records] for cat, records in categories.items()}
    return dict(weighted=sum(weights[k]*rates[k] for k in weights), categories=rates,
                samples=samples, weights=weights, max_update_gap_ms=max(gaps),
                gaps_over_100ms=sum(g > 100 for g in gaps),
                n=len(rows), over400=sum(r["decode_tps"] >= 400 for r in rows),
                min_input=min(r["prompt_tokens"] for r in rows), max_input=max(r["prompt_tokens"] for r in rows),
                batched_chunks=sum(bool(r["chunk_token_mismatch"]) for r in rows),
                truncated_in_reasoning=sum(bool(r["truncated_in_reasoning"]) for r in rows)), signature


def study(root, partial=False):
    result = dict(runs={}, pairs={}, replays={})
    reference, repeats, data = None, {}, defaultdict(dict)
    for trial, arms in [("1", ARMS), ("2", "A"), ("bb", ARMS), ("bb2", ARMS), ("check", "O"), ("control", "CDKW")]:
        for arm in arms:
            label = arm + "-" + trial
            folder = root / label
            if not folder.is_dir() and partial:
                continue
            if partial and not (folder / "info.json").exists():
                continue
            out = {"contexts": {}}
            for n in CONTEXTS if trial in ("1", "2") else (8192,):
                tasks = cases("windows" if n == LONG else "short", 1)
                expected = {f"n{n}-{t}" for t in tasks}
                if {p.name[:-11] for p in folder.glob(f"n{n}-*-audit.json")} != expected:
                    if partial:
                        continue
                    raise ValueError(f"incomplete suite {label}/{n}")
                rows = {k: sample(folder, k, DEPTH[arm]) for k in sorted(expected)}
                data[label][n] = rows
                out["contexts"][n] = dict(aggregate(list(rows.values())), samples=rows)
            if not out["contexts"] and partial:
                continue
            out.update(prep(folder, arm))
            if trial.startswith("bb"):
                out["bb"], signature = betterbench(folder)
                reference = reference or signature
                require(signature == reference, f"different BetterBench inputs at {folder}")
            if (folder / "quality.json").exists():
                q = read(folder / "quality.json")
                require(len(q["ids"]) == len(q["again"]) == 4, folder)
                out["stable_probes"] = sum(a == b for a, b in zip(q["ids"], q["again"]))
                repeats[label] = q["ids"]
            elif not partial and label not in ("A-1", "C-bb"):
                raise ValueError(f"missing replays in {label}")
            result["runs"][label] = out
    for x, xs in data.items():
        for y, ys in data.items():
            if x >= y:
                continue
            # Keep matched blocks together, including primary-vs-repeat comparisons.
            if not (x[0] == y[0] or x[2:] == y[2:] or {x[2:], y[2:]} <= {"1", "2", "check"}):
                continue
            result["pairs"][x + "/" + y] = {n: paired(xs[n], ys[n]) for n in xs.keys() & ys.keys()}
    if "O-check" in repeats:
        for k, seqs in repeats.items():
            result["replays"][k] = sum(a == b for a, b in zip(repeats["O-check"], seqs))
    oracle = root / "O-check/probes.json"
    if not partial or oracle.exists():
        original = read(oracle)
        require(len(original) == 4, oracle)
        result["margins"] = {}
        for arm in ARMS:
            path = root / f"{arm}-bb2/probes.json"
            if partial and not path.exists():
                continue
            probes = read(path)
            require(len(probes) == 4, path)
            observations = []
            for a, b in zip(original, probes):
                pair = compare_probe(a, b)
                observations.append({"first_difference": pair["first_difference"],
                                     "reference": pair["mtp0"], "candidate": pair["mtp3"]})
            result["margins"][arm] = observations
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--partial", action="store_true", help="preview completed windows only")
    args = cli.parse_args()
    output = study(args.root, args.partial)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for label, r in output["runs"].items():
        print(label, round(r.get("bb", {}).get("weighted", 0), 2),
              [(n, round(v["decode"], 2), v["required_pass"]) for n, v in r["contexts"].items()])
