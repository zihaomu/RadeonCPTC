"""Run one isolated Qwen4 TP2 experiment. The caller reserves the Radeon pair."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth import PROMPTS, replay
from depth_probe import sample
from serve import client, prompt, server

ARMS = ("off", "block", "chain", "auto", "always", "fused", "control", "mirror", "poison")
TASKS = ("zh211", "en211", "find211", "code211", "zh212", "en212", "find212", "code212")


def run(args):
    for key in ("RC_TREE", "RC_FUSE", "RC_MATH", "RC_SNAP", "FREETOKEN_IQR_CPU_PANEL"):
        os.environ.pop(key, None)
    if args.mode not in ("off", "block"):
        os.environ["RC_TREE"] = "auto" if args.mode == "fused" else args.mode
    if args.mode == "fused":
        os.environ["RC_FUSE"] = "1"
    if args.precise:
        os.environ["RC_MATH"] = "1"
    depth = 0 if args.mode == "off" else 7
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    with server(folder, args.build.resolve(), args.model.resolve(),
                depth=depth, context=args.context) as url:
        ids = [replay(url, p) for p in PROMPTS]
        client.save(folder / "ids.json", ids)
        repeat = [replay(url, p) for p in reversed(PROMPTS)][::-1]
        probes = [sample(url, p) for p in PROMPTS]
        client.save(folder / "probe.json", dict(ids=ids, again=repeat, probes=probes))
        if repeat != ids or any([r["id"] for r in rows] != x
                                for x, (rows, _) in zip(ids, probes)):
            raise RuntimeError("greedy replay changed under reversal or logprob collection")
        if args.edges:
            # Keep the same prefix and question. Vary page offsets around
            # QSA's budget and the prefill chunk boundaries.
            q, _ = prompt(url, "qwen4", "zh212", 8194)
            for n in (2048, 4096, 8192):
                for length in range(n - 1, n + 3):
                    ids = q[:length - 192] + q[-192:]
                    client.measure(url, "qwen4", folder, f"edge{length}", ids, "boundary", 64)
        for size in args.length:
            for task in TASKS if size == 8192 else ("zh211", "code212"):
                q, _ = prompt(url, "qwen4", task, size)
                client.measure(url, "qwen4", folder, f"n{size}-{task}", q, "task:" + task)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=ARMS)
    ap.add_argument("build", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--context", type=int, default=1048576)
    ap.add_argument("--precise", action="store_true", help="use with the precision patch on all arms")
    ap.add_argument("--edges", action="store_true", help="test twelve page and chunk boundaries")
    ap.add_argument("--length", type=int, nargs="+", default=[])
    args = ap.parse_args()
    if args.edges and args.context < 8194 + 64:
        ap.error("boundary runs need at least 8258 context tokens")
    if args.length and max(args.length) + 256 > args.context:
        ap.error("reserve at least 256 tokens for generation")
    run(args)
