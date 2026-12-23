"""Run one opt-in TP2 arm on cards reserved by the caller. Never changes product defaults."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import CONTEXTS, DEPTH, prep
from depth import PROMPTS, replay
from serve import client, prompt, server
from summarize import cases


def run(args):
    arm = args.arm
    folder = args.root.resolve() / f"{arm}-{args.trial}"
    model = args.model.resolve()
    build = args.build.resolve()
    depth = DEPTH[arm]
    threshold = 32 if arm in "DW" else 128
    os.environ.pop("RCPTC_TREE_MODE", None)
    if arm in "CDKW":
        os.environ["RCPTC_TREE_MODE"] = "D" if arm in "DK" else "C"
    folder.mkdir(parents=True, exist_ok=False)
    with server(folder, build, model, depth=depth, wire_min_kib=threshold) as url:
        if args.trial.startswith("bb"):
            subprocess.run([sys.executable, "-u", "-m", "betterbench.cli", "run",
                            "--no-update-check", "--endpoint", url + "/v1", "--model", "qwen4",
                            "--corpus", "corpus/v1", "--quick", "--seed", "0", "--decode",
                            "--out", str(folder / "bb.json")], cwd=args.betterbench, check=True)
        for n in CONTEXTS if args.trial in ("1", "2") else (8192,):
            for warm in {8192: [8192], 131072: [32768, 131072]}.get(n, []):
                client.measure(url, "qwen4", folder, f"warm-{warm}",
                               client.checksum(url, "qwen4", warm), "checksum", 32)
            for task in cases("windows" if n == CONTEXTS[-1] else "short", 1):
                key = f"n{n}-{task}"
                ids, meta = prompt(url, "qwen4", task, n)
                client.save(folder / (key + "-task.json"), meta)
                client.measure(url, "qwen4", folder, key, ids, "task:" + task)
        ids = [replay(url, p) for p in PROMPTS]
        again = [replay(url, p) for p in reversed(PROMPTS)][::-1]
        client.save(folder / "quality.json", dict(ids=ids, again=again, stable=ids == again))
        if args.trial in ("check", "bb2"):
            from depth_probe import sample
            probes = [(tokens, *sample(url, text)) for tokens, text in zip(ids, PROMPTS)]
            client.save(folder / "probes.json", probes)
    print(prep(folder, arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=DEPTH)
    parser.add_argument("trial", choices=("1", "2", "bb", "bb2", "control", "check"))
    parser.add_argument("root", type=Path)
    parser.add_argument("build", type=Path, help="installation prefix with bin/rc-engine")
    parser.add_argument("model", type=Path)
    parser.add_argument("--betterbench", type=Path, help="pinned BetterBench checkout for bb and bb2")
    args = parser.parse_args()
    allowed = {"check": "O", "control": "CDKW", "2": "A"}.get(args.trial, "ABCD")
    if args.arm not in allowed or (args.trial.startswith("bb") and not args.betterbench):
        parser.error("check arm, trial and BetterBench path")
    run(args)
