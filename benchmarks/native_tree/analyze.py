"""Audit greedy probes and time each arm using the service's decode step counter."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

COUNTERS = re.compile(r"RC tree steps=(\d+) fork=(\d+) hit=(\d+) side=(\d+) deep=(\d+)")
DISPATCH = re.compile(r"recorded pass: draft pass 1 at 8 token\(s\) -- (\d+) records")


def load(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def first(x, y):
    for i, (a, b) in enumerate(zip(x, y), start=1):
        if a != b:
            return i
    return min(len(x), len(y)) + 1 if len(x) != len(y) else None


def collect(folder, reference, prompts):
    raw = load(folder / "probe.json")
    ids = raw["ids"]
    if len(ids) != 4 or not all(ids) or len(raw["probes"]) != len(ids):
        raise ValueError(f"incomplete probes in {folder}")
    spec = load(folder / "info.json")["engine"]["speculation"]
    depth = spec.get("depth", 0)
    if spec["enabled"] and (spec["drafter"] != "dflash2" or depth != 7):
        raise ValueError(spec)
    scores = []
    for x, (rows, drafts) in zip(ids, raw["probes"]):
        if x != [r["id"] for r in rows] or bool(depth) != bool(drafts):
            raise ValueError(f"probe mismatch in {folder}")
        scores.append([[r["id"], r["logprob"]] for r in rows])
    log = (folder / "server.log").read_text()
    counters = COUNTERS.findall(log)
    summary = dict(depth=depth, reverse_replay=ids == raw["again"], ids_sha256=digest(ids),
                   selected_logprobs_sha256=digest(scores),
                   probe_tokens=sum(map(len, ids)),
                   first_difference=[first(a, b) for a, b in zip(ids, reference)],
                   fused="RC fused TP2" in log,
                   draft_dispatches=sorted(set(map(int, DISPATCH.findall(log)))))
    if summary["fused"] and summary["draft_dispatches"] != [82]:
        raise ValueError(f"unexpected fused recording in {folder}")
    if counters:
        summary["last_snapshot"] = dict(zip(
            ("steps", "forks", "side_hits", "side_tokens", "multi_edge"), map(int, counters[-1])))
    edges = {}
    for f in sorted(folder.glob("edge*-audit.json")):
        x = load(f)
        length = int(x["case"][4:])
        if length != x["context"] or not x["valid"] or x["prompt_sha"] != prompts.setdefault(
                x["case"], x["prompt_sha"]):
            raise ValueError(f"invalid boundary request in {folder}")
        edges[length] = {k: x[k] for k in ("prompt_sha", "output_sha", "output", "finish")}
    if edges:
        if set(edges) != {n + i for n in (2048, 4096, 8192) for i in range(-1, 3)}:
            raise ValueError(f"incomplete boundary checks in {folder}")
        summary["edges"] = edges
    samples = {}
    for f in sorted(folder.glob("n*-audit.json")):
        x = load(f)
        meta = load(folder / (x["case"] + ".json"))
        if not x["valid"] or x["prompt_sha"] != prompts.setdefault(x["case"], x["prompt_sha"]):
            raise ValueError(f"inconsistent input or failed audit in {f}")
        def delta(key):
            return meta["stats_after"][key] - meta["stats_before"][key]
        row = {key: x[key] for key in ("case", "prompt_sha", "output_sha", "output", "finish",
                                       "submitted", "accepted", "decode", "decode_s",
                                       "prefill", "ttft", "e2e")}
        row.update(steps=delta("steps_decode"), step_ns=delta("step_ns_decode"))
        if min(row["steps"], row["step_ns"]) <= 0:
            raise ValueError("missing engine statistics")
        samples.setdefault(x["context"], []).append(row)
    summary["contexts"] = {}
    for length, rows in samples.items():
        if len(rows) != (8 if length == 8192 else 2):
            raise ValueError(f"incomplete window in {folder}")
        steps = sum(r["steps"] for r in rows)
        count = sum(r["output"] - 1 for r in rows)
        summary["contexts"][length] = dict(
            median_decode=statistics.median(r["decode"] for r in rows),
            pooled_decode=count / sum(r["decode_s"] for r in rows),
            tokens_per_step=count / steps,
            engine_ms_per_step=sum(r["step_ns"] for r in rows) / steps / 1e6,
            samples=rows)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path, help="unassisted run directory")
    ap.add_argument("arms", type=Path, nargs="+")
    args = ap.parse_args()
    folders = [args.reference, *args.arms]
    if len({p.name for p in folders}) != len(folders):
        ap.error("use a unique directory name for each arm")
    prompts = {}
    reference = load(args.reference / "probe.json")["ids"]
    result = {p.name: collect(p, reference, prompts) for p in folders}
    if result[args.reference.name]["depth"]:
        ap.error("reference has speculation enabled")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
