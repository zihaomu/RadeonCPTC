"""Recompute request rates and TP2 payloads for the owner-routed DFlash2 runs."""
import json
from pathlib import Path
from statistics import median


def aligned(size):
    return (size + 255) // 256 * 256


def packet(m, direct):
    """Aggregate the 40 MoE packets for m tokens, without the LM head."""
    routes = m * 8
    metadata = 2 * aligned(4 * routes) + 1024 + aligned(64 * m)
    if m > 8:
        tiles = min(routes, (routes + 15 * 256) // 16)
        metadata += aligned(8 * (1 + tiles)) + aligned(4 * routes)
    # Only five layers have protected BF16 overrides in this checkpoint.
    omitted = 35 * 1024 if m <= 8 and direct else 0
    return (metadata + 2048 * m) * 40 - omitted, routes * 40


def traffic(record, inputs):
    if record["tp"] == 1:
        if record.get("peer"):
            raise ValueError("unexpected TP1 traffic")
        return {}
    widths = {int(w): r["calls"] for w, r in record["trace"].items()}
    calls, requested, routes = 0, 0, 0
    for n in inputs:
        for pos in range(0, n, 512):
            sent, count = packet(min(n - pos, 512), False)
            requested += sent
            routes += count
            calls += 40
        # One 2048-element BF16 row and one (value, id) pair for last prompt row.
        requested += 4104
        calls += 1
    prompt_routes = routes
    for width, steps in widths.items():
        sent, count = packet(width, "ROUTE_FUSE" in record["flags"])
        requested += (sent + width * 4104) * steps
        routes += count * steps
        calls += 41 * steps
    peer = record["peer"]
    if calls != peer["projections"]:
        raise ValueError("unaccounted rank dispatch")
    rows, tail = divmod(peer["bytes"] - requested, 4096)
    if tail or not 0 <= rows <= routes:
        raise ValueError("invalid number of returned BF16 rows")
    if "TP_SPARSE_REPLY" not in record["flags"] and rows != routes:
        raise ValueError("incomplete full reply")
    # The ledger only stores one cumulative counter. Even if *every*
    # decode route had been omitted, the rest must be prompt savings.
    prefill_min = max(0, prompt_routes - rows) * 4096
    return dict(prefill_omitted_min=prefill_min, sent_and_head=requested, total_bytes=peer["bytes"], routed=routes, returned=rows,
                omitted_bytes=(routes - rows) * 4096, projections=calls)


def audit(record, inputs):
    rows = record["rows"]
    if len(rows) != len(inputs) or record["emitted"] != 96 * len(inputs) or record["differences"]:
        raise ValueError("output mismatch against greedy reference")
    for pp, dec, proposed, accepted, rounds, replays in rows:
        if (min(pp, dec) <= 0 or not 0 <= accepted <= proposed or not 0 <= rounds <= proposed <= 7 * rounds
                or accepted + rounds > 95 or replays != 95 - accepted + rounds):
            raise ValueError("invalid row")
    trace = {int(w): r for w, r in record["trace"].items()}
    if (not set(trace).issubset({1, 4, 8})
            or any(r["us"] <= 0 or not r["calls"] <= r["tokens"] <= w * r["calls"]
                   for w, r in trace.items())
            or sum(r["tokens"] for r in trace.values()) != 95 * len(inputs)
            or sum(r["calls"] for r in trace.values()) != sum(95 - r[3] for r in rows)
            or sum(r["calls"] * (w - 1) for w, r in trace.items()) != sum(r[2] for r in rows)
            or sum(r["calls"] for w, r in trace.items() if w > 1) != sum(r[4] for r in rows)):
        raise ValueError("invalid per-width trace")
    return traffic(record, inputs)


def metrics(records, inputs):
    samples = [(n, r) for rec in records for n, r in zip(inputs[1:], rec["rows"][1:])]
    pp = sum(r[0] for _, r in samples)
    dec = sum(r[1] for _, r in samples)
    steps = sum(95 - r[3] for _, r in samples)
    long = [r[1] for n, r in samples if n == 8192]
    return dict(prefill=sum(n for n, _ in samples) * 1e6 / pp, decode=len(samples) * 95e6 / dec,
                decode_8k=len(long) * 95e6 / sum(long), step_ms=dec / (1000 * steps),
                tokens_per_step=95 * len(samples) / steps, seconds=(pp + dec) / (1e6 * len(records)))


def main():
    data = json.loads(Path(__file__).with_name("runs.json").read_text())
    inputs = data["inputs"]
    print("run, prefill, decode, 8K decode, ms/call, tokens/call, seconds, GB, returned rows, minimum omitted prefill GB")
    for name, rec in data["runs"].items():
        payload = audit(rec, inputs)
        result = metrics([rec], inputs)
        print(name, *(round(v, 3) for v in result.values()), round(payload.get("total_bytes", 0) / 1e9, 3),
              payload.get("returned", 0), round(payload.get("prefill_omitted_min", 0) / 1e9, 3), sep=", ")
    if set(data["short"]) != {"short-mtp", "short-split"}:
        raise ValueError("missing eager comparison")
    for name, rec in data["short"].items():
        if rec["differences"] or rec["emitted"] != 238:
            raise ValueError(f"{name} failed short oracle comparison")
    rates = {}
    for label, names in data["groups"].items():
        group = [data["runs"][name] for name in names]
        if len({(tuple(r["flags"]), r["tp"], r["binary"]) for r in group}) != 1:
            raise ValueError("incompatible group")
        numbers = metrics(group, inputs)
        rates[label] = numbers
        print(label, *(round(v, 3) for v in numbers.values()), sep=", ")
    controls, candidates = data["groups"]["TP2 baseline"], data["groups"]["TP2 candidate"]
    by_run = {k: traffic(data["runs"][k], inputs) for k in controls + candidates}
    before, after = rates["TP2 baseline"], rates["TP2 candidate"]
    for k in before:
        print(k, "%+.2f%%" % (100 * (after[k] / before[k] - 1)))
    old = sum(by_run[n]["total_bytes"] for n in controls) / len(controls)
    new = sum(by_run[n]["total_bytes"] for n in candidates) / len(candidates)
    saved = sum(by_run[n]["omitted_bytes"] for n in candidates)
    prompt_min = sum(by_run[n]["prefill_omitted_min"] for n in candidates)
    print("mean GB %.3f -> %.3f (%+.2f%%)" % (old / 1e9, new / 1e9, 100 * (new / old - 1)))
    print("minimum prefill share of skipped returns %.1f%%" % (100 * prompt_min / saved))
    fixed = data["groups"]["fixed-base"]
    for label in ("fixed-new", "fixed-tune"):
        group = data["groups"][label]
        if len(group) != len(fixed) or len(group) != 2:
            raise ValueError("expected two fixed-width starts")
        ratios = []
        for a, b in zip(fixed, group):
            controls = [data["runs"][k] for k in (a, b)]
            if any("ADAPTIVE" in r["flags"] or r["tp"] != 2 or "4" in r["trace"] for r in controls):
                raise ValueError("expected fixed TP2 pair")
            if controls[0]["binary"] != controls[1]["binary"]:
                raise ValueError("mismatched fixed builds")
            x, y = (r["rows"][1:] for r in controls)
            if any(i[2:] != j[2:] for i, j in zip(x, y)):
                raise ValueError("fixed-width control has different draft decisions")
            ratios.extend(i[1] / j[1] for i, j in zip(x, y))
            print(a, b, "pooled gain %+.2f%%" % (100 * (sum(i[1] for i in x) / sum(j[1] for j in y) - 1)))
        gain = rates[label]["decode"] / rates["fixed-base"]["decode"] - 1
        print(label, "both starts %+.2f%%, median paired gain %+.2f%%" %
              (100 * gain, 100 * (median(ratios) - 1)))
    for a, b in zip(data["groups"]["fixed-new"], data["groups"]["fixed-tune"]):
        if data["runs"][a]["peer"] != data["runs"][b]["peer"]:
            raise ValueError("different sparse payloads in fixed comparison")


if __name__ == "__main__":
    main()
