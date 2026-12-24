"""Audit counters and fixed-output rates from this benchmark, with no GPU."""
import json
from collections import Counter
from pathlib import Path
from statistics import median


def expert_bytes(m, owned, wide):
    def align(n):
        return ((n + 255) // 256) * 256

    routes = m * 8
    tiles = min(routes, (routes + 15 * 256) // 16)
    header = 2 * align(4 * routes)
    if owned:
        header += 1024 + align(64 * m)
        if m > 8:
            header += align((1 + tiles) * 8) + align(4 * routes)
        return header + m * 2048 + routes * 4096
    if m <= 4 or (m == 8 and wide):
        header += align(routes * 16)
        inputs = m
    else:
        header += 1024 + align((tiles + 1) * 8) + align(routes * 64)
        inputs = routes
    return 2 * header + inputs * 2048 + routes * (512 + 3072)


def account(record, inputs):
    flags = record['flags']
    owned, wide = 'TP_EXPERTS' in flags, 'WIDE_VERIFY' in flags

    def forward(m, verify, sample=True):
        size = 40 * expert_bytes(m, owned, wide and verify)
        calls = 40 if owned else 80
        if 'TP_HEADS' in flags:
            # GDN receives 2048 BF16 inputs and returns 2048 BF16 values.
            # QSA exchanges one 16-byte-aligned AttentionRow and a half output.
            size += 30 * m * 8192 + 10 * m * (16672 + 4096)
            calls += 30 + 10 * ((m + 127) // 128)
        if sample:
            drafts = m - 1 if verify and record['mode'] == 'mtp' and 'DRAFT_Q4' not in flags else 0
            size += ((m if verify else 1) + drafts) * 4104
            calls += 1 + int(m == 8 and verify and not wide) + drafts
        return size, calls

    chunks = [forward(min(512, n - start), False, start + 512 >= n)
              for n in inputs for start in range(0, n, 512)]
    widths = record['widths']
    steps = [forward(int(width), True) for width, count in widths.items() for _ in range(count)]
    for k, label in enumerate(('bytes', 'projections')):
        pp = sum(x[k] for x in chunks)
        dec = sum(x[k] for x in steps)
        if pp + dec != record['peer_including_warmup'][label]:
            raise ValueError(f'counter mismatch for {label}')
        if pp != record['accounting']['prefill_' + label] or dec != record['accounting']['decode_' + label]:
            raise ValueError(f'phase mismatch for {label}')


def audit(name, record, inputs):
    rows = record['rows']
    if len(rows) != len(inputs) or record['differences']:
        raise ValueError(f'{name} did not match all reference requests')
    # Columns are prefill_us, decode_us, proposed, accepted, rounds, replays.
    for pp, dec, proposed, accepted, rounds, replays in rows:
        if (min(pp, dec) <= 0 or not 0 <= accepted <= proposed or
                not 0 <= rounds <= proposed <= 7 * rounds or accepted + rounds > 95
                or replays != 95 - accepted + rounds):
            raise ValueError(f'{name} invalid row counters')
    widths = Counter({int(w): n for w, n in record['widths'].items()})
    if (sum(widths.values()) != sum(95 - r[3] for r in rows)
            or sum((w - 1) * n for w, n in widths.items()) != sum(r[2] for r in rows)
            or sum(n for w, n in widths.items() if w > 1) != sum(r[4] for r in rows)):
        raise ValueError(f'{name} dispatch trace disagrees with CLI')
    if record['emitted'] != 96 * len(inputs):
        raise ValueError(f'{name} output length disagrees with task count')
    if 'TRACE_WIDTHS' in record['flags']:
        trace = record['widths_including_warmup']
        if ({w: v['calls'] for w, v in trace.items()} != record['widths']
                or sum(v['tokens'] for v in trace.values()) != 95 * len(inputs)
                or any(v['us'] <= 0 or not v['calls'] <= v['tokens'] <= int(w) * v['calls']
                       for w, v in trace.items())):
            raise ValueError(f'{name} invalid per-width timing or output')
    if record['tp'] == 2:
        account(record, inputs)
    warm = rows[1:]
    pp, dec = sum(r[0] for r in warm), sum(r[1] for r in warm)
    tps = 95 * len(warm) * 1e6 / dec
    speed_8k = 95 * sum(n == 8192 for n in inputs[1:]) * 1e6 / sum(
        row[1] for n, row in zip(inputs[1:], warm) if n == 8192)
    return [round(sum(inputs[1:]) * 1e6 / pp, 2), round(tps, 2), round(speed_8k, 2),
            round((pp + dec) / 1e6, 4)]


def main():
    data = json.loads(Path(__file__).with_name('runs.json').read_text())
    runs = data['runs']
    print('name, prefill tok/s, decode tok/s, 8K decode tok/s, total s')
    for name, record in runs.items():
        print(name, *audit(name, record, data['input_tokens']), sep=', ')
    # Pool counts and times across the two fresh starts, without averaging rates.
    speeds = []
    for name in ('base-df', 'df-release'):
        first, second = runs[name], runs[name + '-repeat']
        if first['flags'] != second['flags'] or first['package'] != second['package']:
            raise ValueError('restarts differ in configuration')
        seen = [(length, row) for run in (first, second)
                for length, row in zip(data['input_tokens'][1:], run['rows'][1:])]
        total = sum(r[1] for _, r in seen)
        speed = 95 * len(seen) * 1e6 / total
        speeds.append(speed)
        at_8k = [r[1] for length, r in seen if length == 8192]
        pp = sum(r[0] for _, r in seen)
        print(f'{name} pooled prefill {sum(n for n, _ in seen) * 1e6 / pp:.2f}, '
              f'decode {speed:.2f}, 8K {95 * len(at_8k) * 1e6 / sum(at_8k):.2f}, '
              f'engine seconds per start {(pp + total) / 2e6:.2f}')
    print(f'Pooled Decode gain {100 * (speeds[1] / speeds[0] - 1):.2f}%')
    # Two pairs of starts, matched by request position. These include
    # repeated tasks. Do not interpret them as independent task samples.
    ratios = []
    for suffix in ('', '-repeat'):
        a, b = (runs[name + suffix]['rows'][1:] for name in ('base-df', 'df-owner'))
        for base, candidate in zip(a, b):
            if base[2:] != candidate[2:]:
                raise ValueError('different draft decisions in paired comparison')
            ratios.append(base[1] / candidate[1])
    print(f'Paired Decode median gain {100 * (median(ratios) - 1):.2f}%')
    print(f'Improved {sum(v > 1 for v in ratios)}/{len(ratios)} warm observations')


if __name__ == '__main__':
    main()
