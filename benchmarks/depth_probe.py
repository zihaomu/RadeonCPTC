"""Inspect raw log probability margins at the first different greedy output."""
import argparse
import json
import math
from pathlib import Path

from run_mtp import api, digest, save


def sample(url, text):
    body = dict(model="qwen4", prompt=text, temperature=0, seed=0, stream=False,
                max_tokens=64, return_token_ids=True, logprobs=8)
    reply = api(url, "/v1/completions", body)
    choice = reply["choices"][0]
    ids = choice["token_ids"]
    rows = choice["logprobs"]["content"]
    if not ids or len(ids) != reply["usage"]["completion_tokens"]:
        raise ValueError("incomplete logprob response")
    if [r["id"] for r in rows] != ids:
        raise ValueError("token and logprob rows disagree")
    timing = reply["timings"]
    if timing["cache_n"]:
        raise ValueError("unexpected prefix reuse")
    return rows, timing.get("draft_n", 0)


def margin(row, other):
    alts = row["top_logprobs"]
    scores = {a["id"]: a["logprob"] for a in alts}
    if len(scores) != len(alts) or len(scores) < 2 or not all(map(math.isfinite, scores.values())):
        raise ValueError("invalid alternatives")
    chosen = row["id"]
    values = sorted(scores.values(), reverse=True)
    if chosen not in scores or not math.isclose(scores[chosen], row["logprob"], abs_tol=1e-5):
        raise ValueError("selected logprob missing or mismatched")
    return dict(is_max=scores[chosen] == values[0], top_gap=values[0]-values[1],
                chosen_minus_other=scores[chosen]-scores[other] if other in scores else None)


def compare(a, b):
    from depth import diff
    output = {}
    for key, data in (("mtp0", a), ("mtp3", b)):
        plain, rows, submitted = data
        output[key] = dict(plain_sha=digest(plain), submitted=submitted,
                           probe_matches=[r["id"] for r in rows] == plain)
    first = diff(a[0], b[0])
    output["first_difference"] = first
    if (first is not None and first < min(len(a[0]),len(b[0]))
            and output["mtp0"]["probe_matches"] and output["mtp3"]["probe_matches"]
            and a[2] == 0 and b[2] > 0):
        output["mtp0"]["margin"] = margin(a[1][first], b[0][first])
        output["mtp3"]["margin"] = margin(b[1][first], a[0][first])
    return output


def run(args):
    from depth import PROMPTS, replay
    from serve import server
    arms = []
    for depth in (0, 3):
        folder = args.out / str(depth)
        folder.mkdir(parents=True)
        with server(folder, args.prefix, args.model, context=8192, depth=depth,
                    kv=args.kv, wire=args.wire) as url:
            records = [(replay(url, p), *sample(url, p)) for p in PROMPTS]
            save(folder / "raw.json", records)
            arms.append(records)
    report = dict(kv=args.kv, wire=args.wire,
                  samples=[compare(a, b) for a, b in zip(*arms)])
    save(args.out / "margins.json", report)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("prefix", "model", "out"):
        parser.add_argument("--"+opt, type=Path, required=True)
    parser.add_argument("--kv", choices=("i4r", "bf16"), required=True)
    parser.add_argument("--wire", choices=("wht6", "exact"), required=True)
    run(parser.parse_args())
