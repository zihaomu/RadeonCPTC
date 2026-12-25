#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Alternating Direct kernel controls on a fixed token-ID workload. Dry run by default."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from statistics import median
import subprocess

COMMON = """GRAPH_COPY GDN_REPLAY WIDE_VERIFY HC_JOIN DRAFT_Q4 HEAD_SCREEN ADAPTIVE
LOCAL_NORM QSA_PROJECT COMMIT_FUSE SCREEN_WMMA SCREEN_REDUCE PREFIX_WIDTH QSA_WAVES"""
TP2 = "TP_EXPERTS MOE_FUSE TP_SPARSE_REPLY ROUTE_FUSE LATE_JOIN VOCAB_STRIPE"
ARMS = {
    "base": {},
    "gu": dict(GU_REUSE=1),
    "trunk1k": dict(TRUNK_ROWS=512),
    "trunk2k": dict(TRUNK_ROWS=512),
    "trunk4k": dict(TRUNK_ROWS=512),
    "pair2k": dict(TRUNK_ROWS=512, QSA_PAIR=1),
    "eight": dict(DFLASH_WIDTH=8),
    "register": dict(DFLASH_WIDTH=8, REGISTER_DOWN8=1),
    "hc": dict(HC_PACK=1),
    "i8": dict(INT8="hc", HC_PREFILL_I8=1),
    "pack": dict(INT8="hc", HC_PREFILL_I8=1, HC_PACK=1),
    "pair": dict(QSA_PAIR=1),
    "six": dict(DFLASH_WIDTH=6),
    "four": dict(DFLASH_WIDTH=4),
    "w2": dict(DRAFT_Q4=0, DRAFT_Q2=1),
    "auto": dict(REGISTRY="auto"),
}
CONTROLS = {"pair2k": "trunk2k", "register": "eight", "six": "eight", "four": "eight", "pack": "i8"}
CHUNK = {"trunk1k": 1024, "trunk2k": 2048, "pair2k": 2048, "trunk4k": 4096}


def plan(tp, names, audit):
    flags = COMMON.split() + (TP2.split() if tp == 2 else [])
    if audit:
        flags += ["AUDIT_GREEDY", "TRACE_WIDTHS", "TRACE_PHASES"]
    result = {}
    for name in names:
        if name not in ARMS:
            raise ValueError(f"unknown arm {name}")
        if tp == 2 and name in ("gu", "register"):
            raise ValueError(f"{name} is local-only, TP2 owner dispatch already uses cached experts")
        cfg = {**dict.fromkeys(flags, 1), **ARMS[name]}
        result[name] = dict(chunk=CHUNK.get(name, 512),
                            env={"RCPTC_"+k: str(v) for k, v in cfg.items()})
    for name in names:
        if CONTROLS.get(name, "base") not in result:
            raise ValueError(f"missing matched control for {name}")
    return result


def schedule(arms, repeats):
    # Two independent startup baselines per repetition. Reverse order on
    # alternate passes so that warm filesystem and clock drift are visible.
    for i in range(repeats):
        trials = [a for a in arms if a != "base"]
        yield from ["base", *(reversed(trials) if i % 2 else trials), "base"]


def metrics(row, ref, n, limit, trace=None):
    ids = row["ids"]
    if not (0 < len(ids) <= limit and row["input_tokens"] == n and
            all(type(t) is int and 0 <= t < 248320 for t in ids) and
            row["stop"] == ("eos" if ids[-1] in (248044, 248046) else "length")
            and (row["stop"] == "eos" or len(ids) == limit)):
        raise ValueError("invalid reply or incomplete generation")
    pp, dec = row["prefill_us"], row["decode_us"]
    rounds, accepted = row["rounds"], row["accepted"]
    if not (pp > 0 and dec >= 0 and (dec or len(ids) == 1) and
            0 <= accepted <= row["proposed"] <= 7*rounds and
            0 <= rounds and rounds+accepted <= len(ids)-1+int(row["stop"] == "eos")):
        raise ValueError("invalid timing or acceptance metrics")
    # Accepted EOS can end a round without a bonus token. When the trace
    # is off, suppress ambiguous estimates in that case.
    committed = (1+accepted/rounds if rounds and row["stop"] == "length" else None)
    if trace is not None:
        if sum(calls for w, calls, _, _ in trace if w > 1) != rounds:
            raise ValueError("missing verifier trace")
        if sum(tokens for _, _, tokens, _ in trace) != len(ids)-1:
            raise ValueError("unaccounted generated tokens")
        if rounds:
            committed = sum(tokens for w, _, tokens, _ in trace if w > 1)/rounds
    diff = next((i for i, (x, y) in enumerate(zip(ids, ref), 1) if x != y), None)
    if diff is None and len(ids) != len(ref):
        diff = min(len(ids), len(ref))+1
    return dict(prefill=n*1e6/pp, decode=(len(ids)-1)*1e6/dec if dec else None,
                ttft_s=pp/1e6, e2e_s=(pp+dec)/1e6, first_difference=diff,
                committed_per_round=committed,
                rounds=rounds, generated=len(ids), capture_us=row["capture_us"], replays=row["replays"],
                output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--binary", default="rcptc-direct")
    arg.add_argument("--model")
    arg.add_argument("--draft")
    arg.add_argument("--ids", type=Path)
    arg.add_argument("--out", type=Path)
    arg.add_argument("--tp", type=int, choices=[1, 2], default=1)
    arg.add_argument("--arms", nargs="+", choices=ARMS)
    arg.add_argument("--context", type=int, default=131200)
    arg.add_argument("--max-new", type=int, default=128)
    arg.add_argument("--repeat", type=int, default=3)
    arg.add_argument("--audit", action="store_true", help="separate correctness/trace run")
    arg.add_argument("--run", action="store_true", help="requires idle, reserved R9700s")
    a = arg.parse_args()
    # Large windows can require more VRAM. Keep the extended controls explicit.
    names = a.arms or [k for k in ARMS if k not in ("trunk4k", "pair2k") and
                       (a.tp == 1 or k not in ("gu", "register"))]
    if a.repeat < 1 or len(names) != len(set(names)):
        arg.error("use distinct arms and positive repeat count")
    arms = plan(a.tp, names, a.audit)
    if a.tp == 1 and a.context >= 1048576:
        for config in arms.values():
            config["env"]["RCPTC_ARENA_PREFILL"] = "1"
    manifest = dict(arms=arms, order=list(schedule(arms, a.repeat)), audit=a.audit,
                    context=a.context, tp=a.tp, max_new=a.max_new)
    if not a.run:
        print(json.dumps(manifest, indent=2))
        return
    if not all([a.model, a.draft, a.ids, a.out]):
        arg.error("execution needs --model --draft --ids --out")
    data = a.ids.read_bytes()
    lengths = [len(line.split()) for line in data.splitlines()]
    if not lengths or min(lengths) == 0 or max(lengths)+a.max_new-1 > a.context:
        arg.error("invalid token-ID lines or insufficient context")
    a.out.mkdir(parents=True, exist_ok=False)
    manifest.update(input_sha256=hashlib.sha256(data).hexdigest(), lengths=lengths,
                    binary=a.binary, draft=a.draft, model=a.model)
    (a.out/"plan.json").write_text(json.dumps(manifest, indent=2)+"\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RCPTC_")}
    refs, samples, summary = {}, [], []
    for idx, arm in enumerate(manifest["order"]):
        cfg = arms[arm]
        cmd = [a.binary, a.model, "--tp", str(a.tp), "--graph", "--bf16-index", "--context",
               str(a.context), "--chunk", str(cfg["chunk"]), "--dflash2", a.draft,
               "--max-new", str(a.max_new)]
        prefix = a.out/f"{idx:03d}-{arm}"
        path = prefix.with_suffix(".jsonl")
        with path.open("wb") as out, prefix.with_suffix(".log").open("wb") as log:
            subprocess.run(cmd, input=data, env={**env, **cfg["env"]}, check=True, stdout=out, stderr=log)
        rows = [json.loads(r) for r in path.read_text().splitlines()]
        if len(rows) != len(lengths):
            raise ValueError(f"missing replies in {path}")
        traces = [None]*len(rows)
        if a.audit:
            # Requests that stop on their first token produce no width trace.
            detail = prefix.with_suffix(".log").read_text().split("draft_rows=")[1:]
            active = [i for i, row in enumerate(rows) if len(row["ids"]) > 1]
            if len(detail) != len(active):
                raise ValueError(f"incomplete width trace in {prefix}")
            for i, text in zip(active, detail):
                traces[i] = [tuple(map(int, vals)) for vals in re.findall(
                    r"verify_width=(\d+) calls=(\d+) tokens=(\d+) us=(\d+)", text)]
        for j, (row, length) in enumerate(zip(rows, lengths)):
            refs.setdefault((arm, j), row["ids"])
            ctrl = CONTROLS.get(arm, "base")
            sample = metrics(row, refs["base", j], length, a.max_new, traces[j])
            samples.append(dict(sample, index=idx, arm=arm, request=j, input_tokens=length, control=ctrl))
        (a.out/"samples.json").write_text(json.dumps(samples, indent=2)+"\n")
    for arm in arms:
        for j in range(len(lengths)):
            group = [s for s in samples if s["arm"] == arm and s["request"] == j]
            baseline = refs[CONTROLS.get(arm, "base"), j]
            same = all(s["output_sha256"] == hashlib.sha256(json.dumps(baseline).encode()).hexdigest()
                       for s in group)
            med = {k: median(s[k] for s in group) if all(s[k] is not None for s in group) else None
                   for k in ("prefill", "decode", "ttft_s", "e2e_s", "committed_per_round")}
            spread = {k: (max(s[k] for s in group)-min(s[k] for s in group))/med[k]
                      for k in ("prefill", "decode") if med[k] and len(group) > 1}
            summary.append(dict(arm=arm, request=j, n=len(group), relative_range=spread,
                                control=group[0]["control"],
                                same_as_control=same, same_as_base=all(s["first_difference"] is None
                                                                       for s in group), **med))
    (a.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))
    if any(not r["same_as_control"] for r in summary):
        raise SystemExit("output mismatch, see samples.json and per-run logs")


if __name__ == "__main__":
    main()
