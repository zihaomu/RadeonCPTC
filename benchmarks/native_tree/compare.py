"""Compare a pair of audited runs without reading generated text."""
import argparse
import json
from pathlib import Path


def compare(a, b):
    out = dict(ids_equal=a["ids_sha256"] == b["ids_sha256"],
               selected_logprobs_equal=a["selected_logprobs_sha256"] == b["selected_logprobs_sha256"],
               reverse_stable=a["reverse_replay"] and b["reverse_replay"])
    if a.get("edges") or b.get("edges"):
        out["edges_equal"] = a.get("edges") == b.get("edges")
    if a["contexts"].keys() != b["contexts"].keys():
        raise ValueError("inconsistent test windows")
    for n, left in a["contexts"].items():
        right = b["contexts"][n]
        x, y = [{r["case"]: r for r in t["samples"]} for t in (left, right)]
        if x.keys() != y.keys() or any(x[k]["prompt_sha"] != y[k]["prompt_sha"] for k in x):
            raise ValueError("inconsistent prompts")
        changed = [k for k in x if (x[k]["output_sha"], x[k]["finish"]) !=
                   (y[k]["output_sha"], y[k]["finish"])]
        out[n] = dict(count=len(x), different=changed,
                      ms_saved=left["engine_ms_per_step"] - right["engine_ms_per_step"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("measurements", type=Path)
    ap.add_argument("left")
    ap.add_argument("right")
    ap.add_argument("--require-match", action="store_true")
    args = ap.parse_args()
    data = json.loads(args.measurements.read_text())
    diff = compare(data[args.left], data[args.right])
    print(json.dumps(diff, indent=2))
    if args.require_match and not all(
            not value["different"] if isinstance(value, dict) else value
            for value in diff.values()):
        raise SystemExit(1)
