"""Fit a static 40-layer TP2 expert placement from paired TP1 route counts."""
import argparse
import json
from pathlib import Path


def parse(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("owner_layer="):
            continue
        layer, n, a, gap, m, b, other = map(int, line.partition("=")[2].split())
        if layer != len(rows) or n != m or n <= 0 or (rows and rows[0][0] != n):
            raise ValueError("incomplete or inconsistent layers")
        for remote, diff in ((a, gap), (b, other)):
            if not (0 <= remote <= 64*n and abs(64*n-2*remote) <= diff <= 64*n and diff%2 == 0):
                raise ValueError("inconsistent ownership counts")
        rows.append([n, a, gap, b, other])
    if len(rows) != 40:
        raise ValueError("expected a single 40-layer TP1 study")
    return rows


def summarize(rows, layout):
    if len(layout) != 40 or set(layout)-set("01"):
        raise ValueError("invalid expert layout")
    count = 64*sum(r[0] for r in rows)
    remote = sum(r[1+2*int(i)] for i, r in zip(layout, rows))
    diff = sum(r[2+2*int(i)] for i, r in zip(layout, rows))
    return dict(routes=count, remote=remote, absolute_gap=diff,
                remote_share=remote/count, normalized_gap=diff/count)


def compare(fit, evaluation):
    # Pick once on the fitting workload. Equal absolute gaps keep the current
    # contiguous layout. The evaluation distribution cannot change the map.
    layout = "".join("1" if b < a else "0" for _, _, a, _, b in fit)
    result = dict(layout=layout)
    for name, rows in (("fit", fit), ("evaluation", evaluation)):
        result[name] = dict(contiguous=summarize(rows, "0"*40), striped=summarize(rows, "1"*40),
                            selected=summarize(rows, layout), layers=rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(parse(args.fit), parse(args.evaluation)), indent=2))
