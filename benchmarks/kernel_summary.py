"""Summarize nine rotated, matched HIP event measurements for each shape."""
import json
import math
from pathlib import Path
import statistics as stats
import sys


def summary(path):
    rows = {}
    for line in path.read_text().splitlines():
        length, rnd, label, t = line.split()
        key = (int(length), int(rnd), label)
        if key in rows or not (math.isfinite(float(t)) and float(t)>0):
            raise ValueError(line)
        rows[key] = float(t)
    keys = {1, 4, 257, 2048}
    if set(rows) != {(n,r,l) for n in keys for r in range(9) for l in "ANS"}:
        raise ValueError("Expected 4 lengths x 9 rounds x 3 implementations")
    result = {}
    for n in sorted(keys):
        times = {l:[rows[n,r,l] for r in range(9)] for l in "ANS"}
        result[n] = {
            "median_us": {l: stats.median(v) for l,v in times.items()},
            "speedup_vs_A": {l: stats.median(a/b for a,b in zip(times["A"], times[l]))
                             for l in "NS"},
            "samples_us": times,
        }
    return result


if __name__ == "__main__":
    print(json.dumps(summary(Path(sys.argv[1])), indent=2, allow_nan=False))
