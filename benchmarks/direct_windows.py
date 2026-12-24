"""Compare fixed or adaptive Direct CLI runs against the same greedy workload."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def calls(row):
    """Count target calls including ordinary tail steps and a possible matched EOS."""
    proposed, accepted, rounds = (row[k] for k in ('proposed', 'accepted', 'rounds'))
    emitted = len(row['ids']) - 1
    if (row['stop'] not in ('length', 'eos') or not 0 <= accepted <= proposed
            or not 0 <= rounds <= proposed <= 7 * rounds or emitted < 0):
        raise ValueError('invalid speculative counters')
    normal = emitted - accepted - rounds
    choices = {normal}
    if row['stop'] == 'eos' and accepted:
        choices.add(normal + 1)
    if row['replays']:
        ordinary = row['replays'] - 2 * rounds
        if ordinary not in choices or ordinary < 0:
            raise ValueError('graph replays disagree with accepted prefix')
    else:
        if normal < 0 and 0 not in choices:
            raise ValueError('impossible emitted count')
        if len(choices) > 1 and normal >= 0:
            return None  # Unobservable without a graph or an explicit EOS flag.
        ordinary = max(0, normal)
    return rounds + ordinary


def metrics(rows):
    def total(key):
        return sum(r[key] for r in rows)

    tokens = sum(len(r['ids']) - 1 for r in rows)
    counts = [calls(r) for r in rows]
    steps = None if None in counts else sum(counts)
    us = total('decode_us')
    if not rows or us <= 0 or total('prefill_us') <= 0:
        raise ValueError('empty or untimed cohort')
    return dict(requests=len(rows), prefill=round(total('input_tokens') * 1e6 / total('prefill_us'), 2),
                decode=round(tokens * 1e6 / us, 2), decode_tokens=tokens, calls=steps,
                tokens_per_call=round(tokens / steps, 3) if steps else None,
                ms_per_call=round(us / 1000 / steps, 3) if steps else None,
                rounds=total('rounds'), proposed=total('proposed'), accepted=total('accepted'),
                capture_us=total('capture_us'), seconds=round((total('prefill_us') + us) / 1e6, 4))


def analyze(reference, path):
    rows = read_rows(path)
    if len(rows) != len(reference) or len(rows) < 2:
        raise ValueError('expected one warmup and corresponding measured requests')
    differences = []
    for i, (ref, row) in enumerate(zip(reference, rows)):
        calls(row)
        if row['input_tokens'] != ref['input_tokens']:
            raise ValueError('different input lengths')
        if (ref['ids'], ref['stop']) != (row['ids'], row['stop']):
            first = next((j for j, (a, b) in enumerate(zip(ref['ids'], row['ids'])) if a != b),
                         min(len(ref['ids']), len(row['ids'])))
            differences.append(dict(request=i+1, token=first+1))
    warm = rows[1:]
    result = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  emitted=sum(len(r['ids']) for r in rows), differences=differences,
                  warm=metrics(warm), by_length={str(n): metrics([r for r in warm if r['input_tokens'] == n])
                                                for n in sorted({r['input_tokens'] for r in warm})})
    log = path.with_suffix('.log')
    if log.exists():
        text = log.read_text()
        peer = re.findall(r'peer_projections=(\d+) peer_bytes=(\d+)', text)
        if len(peer) == 1:
            result['peer_including_warmup'] = dict(projections=int(peer[0][0]), bytes=int(peer[0][1]))
        trace = re.findall(r'verify_width=(\d+) calls=(\d+) tokens=(\d+) us=(\d+)', text)
        if trace:
            widths = defaultdict(lambda: dict(calls=0, tokens=0, us=0))
            for w, n, t, us in trace:
                for k, value in zip(('calls', 'tokens', 'us'), (n, t, us)):
                    widths[w][k] += int(value)
            n = sum(t['calls'] for t in widths.values())
            emitted = sum(t['tokens'] for t in widths.values())
            proposed = sum((int(w)-1) * t['calls'] for w, t in widths.items())
            if (emitted != result['emitted'] - len(rows)
                    or proposed != sum(r['proposed'] for r in rows)
                    or (all(r['replays'] for r in rows) and n != sum(calls(r) for r in rows))):
                raise ValueError('width trace disagrees with output or graph counters')
            result['widths_including_warmup'] = dict(widths)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('runs', type=Path, nargs='+')
    args = p.parse_args()
    if len({f.stem for f in args.runs}) != len(args.runs):
        p.error('run names must be unique')
    raw = read_rows(args.reference)
    results = {path.stem: analyze(raw, path) for path in args.runs}
    print(json.dumps(dict(reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                          runs=results), indent=2))
    if any(r['differences'] for r in results.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
