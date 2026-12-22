"""Recheck the numerical roadmap criteria on one paired run. Never publish a release."""
import argparse
import json
import math
from pathlib import Path

from summarize import compare


def speed(group):
    pairs = group["data"]
    if not pairs or len({p["case"] for p in pairs}) != len(pairs):
        raise ValueError("missing or repeated benchmark cases")
    for p in pairs:
        if p["A"]["prompt_sha"] != p["N"]["prompt_sha"]:
            raise ValueError("different prompt hashes for "+p["case"])
        for arm in "AN":
            for metric in ("prefill","decode","e2e"):
                value = p[arm][metric]
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("invalid timing for "+p["case"])
    summary = compare(pairs)
    if summary != group["summary"]:
        raise ValueError("recorded summary does not match the paired rows")
    return {key:dict(ratio=summary[key]["ratio"],
                     at_target=summary[key]["ratio"]>=1,
                     interval=summary[key]["interval"],
                     uncertain=summary[key]["interval"] is None or
                         summary[key]["interval"][0] <= 1 <= summary[key]["interval"][1])
            for key in ("prefill","decode","e2e")}


def quality_checks(data):
    checks = {}
    for name,ci,limit,upper in (
            ("kl_ratio",data["difference"]["kl"],1.05,True),
            ("top1_difference",data["difference"]["top1"],-0.005,False),
            ("gsm8k_difference",data["gsm8k_ci"],-0.01,False)):
        if len(ci)!=2 or not all(map(math.isfinite,ci)) or ci[0]>ci[1]:
            raise ValueError("invalid confidence interval for "+name)
        checks[name] = dict(interval=ci,limit=limit,bound="upper" if upper else "lower",
                            within_budget=ci[1]<=limit if upper else ci[0]>=limit)
    return checks


def evaluate(groups,quality,long_suite='long'):
    speeds = {key:speed(groups[key]) for key in ("short-8192","short-131072",f"{long_suite}-1048256")}
    metrics = [item for group in speeds.values() for item in group.values()]
    checks = quality_checks(quality)
    return dict(speed=speeds,quality=checks,
                all_medians_at_target=all(m["at_target"] for m in metrics),
                intervals_inconclusive=any(m["uncertain"] for m in metrics),
                all_quality_bounds_met=all(m["within_budget"] for m in checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired",type=Path)
    parser.add_argument("quality",type=Path)
    parser.add_argument("--long-suite", choices=("long", "windows"), default="long")
    parser.add_argument("--require",action="store_true",
                        help="exit 1 on a missed median, uncertain speed interval or missed quality budget")
    args = parser.parse_args()
    result = evaluate(json.loads(args.paired.read_text()),json.loads(args.quality.read_text()),args.long_suite)
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.require and (not result["all_medians_at_target"] or result["intervals_inconclusive"]
                         or not result["all_quality_bounds_met"]):
        raise SystemExit(1)
