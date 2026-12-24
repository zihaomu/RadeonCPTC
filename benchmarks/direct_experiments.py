"""Score matched Direct CLI runs, including speculative methods with different depths."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from direct import mismatch, read


def metrics(rows):
    inputs = sum(r["input_tokens"] for r in rows)
    generated = sum(len(r["ids"]) - 1 for r in rows)
    prefill = sum(r["prefill_us"] for r in rows)
    decode = sum(r["decode_us"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    rounds = sum(r["rounds"] for r in rows)
    proposed = sum(r["proposed"] for r in rows)
    return dict(n=len(rows), prefill=round(inputs * 1e6 / prefill, 2),
                decode=round(generated * 1e6 / decode, 2) if decode else None,
                decode_tokens=generated, rounds=rounds, accepted=accepted, proposed=proposed,
                accepted_per_round=round(accepted / rounds, 3) if rounds else None,
                e2e_seconds=round((prefill + decode) / 1e6, 4))


def score(prompts, reference, path):
    rows = read(path, prompts)
    diffs = []
    for i, (a, b) in enumerate(zip(reference, rows), 1):
        first = mismatch(a, b)
        if first:
            diffs.append(dict(request=i, first_token=first))
        if not 0 <= b["accepted"] <= b["proposed"] or b["rounds"] + b["accepted"] > len(b["ids"]):
            raise ValueError(f"invalid speculation counters in {path}")
    warm = rows[1:]
    lengths = sorted({r["input_tokens"] for r in warm})
    return dict(sha256=sha256(path.read_bytes()).hexdigest(), differences=diffs,
                emitted=sum(len(r["ids"]) for r in rows), warm=metrics(warm),
                by_length={n: metrics([r for r in warm if r["input_tokens"] == n]) for n in lengths})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--allow-drift", action="store_true")
    args = p.parse_args()
    prompts = [line.split() for line in args.inputs.read_text().splitlines()]
    if len(prompts) < 2:
        p.error("expected warmup and at least one measured request")
    ref = read(args.reference, prompts)
    paths = [args.reference, *args.runs]
    results = {path.stem: score(prompts, ref, path) for path in paths}
    if len(results) != len(paths):
        p.error("use a unique base name for each run")
    print(json.dumps(dict(inputs=sha256(args.inputs.read_bytes()).hexdigest(),
                          reference=args.reference.stem, runs=results), indent=2))
    if not args.allow_drift and any(run["differences"] for run in results.values()):
        raise SystemExit("target output drift")


if __name__ == "__main__":
    main()
