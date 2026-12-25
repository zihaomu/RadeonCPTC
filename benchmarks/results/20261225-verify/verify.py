"""Recalculate Direct throughput, accepted prefixes and sampled wait intervals."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def fingerprint(rows):
    """Fingerprint only ordered generated IDs and stop reasons, excluding wall time."""
    items = [(row['ids'], row['stop']) for row in rows]
    return sha256(json.dumps(items, separators=(',', ':')).encode()).hexdigest()


def check(value, message):
    if not value:
        raise ValueError(message)


def validate(run, inputs):
    rows = run['rows']
    check(not run['differences'] and len(rows) == len(inputs), 'reference comparison failed')
    counters = run.get('draft', [])
    trace = run['widths']
    check(len(counters) in (0, len(rows)), 'incomplete prefix log')
    check(sum(r[0] for r in rows) == run['emitted'], 'inconsistent output size')
    steps = 0
    for i, (tokens, eos, pp, dec, accepted, proposed, rounds, replays, capture) in enumerate(rows):
        check(tokens > 0 and eos in (0, 1) and pp > 0 and dec >= 0 and capture >= 0, 'invalid time or output')
        check(0 <= accepted <= proposed and 0 <= rounds <= proposed <= 7 * rounds, 'invalid speculation')
        singles = replays - 2 * rounds
        excess = accepted + rounds + singles - (tokens - 1)
        check(singles >= 0 and (excess == 0 or (excess == 1 and eos and accepted)), 'invalid replay count')
        steps += rounds + singles
        if counters:
            head, shortened, counts, phases = counters[i]
            check(0 <= shortened <= rounds and head == proposed + 4 * shortened, 'invalid head workload')
            check(len(counts) == 8 and min(counts) >= 0 and sum(counts) == rounds + singles, 'invalid call histogram')
            check(sum(k * c for k, c in enumerate(counts, 1)) == tokens - 1, 'invalid emitted histogram')
            check(len(phases) in (0, 3) and all(t >= 0 for t in phases), 'invalid phase timings')
    check(sum(t['calls'] for t in trace.values()) == steps, 'incomplete width trace')
    check(sum(t['tokens'] for t in trace.values()) == run['emitted'] - len(rows), 'invalid width output')
    check(sum((int(w) - 1) * t['calls'] for w, t in trace.items()) == sum(r[5] for r in rows), 'wrong width')
    for width, t in trace.items():
        check(int(width) in (1, 2, 4, 8) and t['calls'] <= t['tokens'] <= int(width) * t['calls'], 'unsafe width')
    if 'PREFIX_WIDTH' in run['flags']:
        check(counters and 'DRAFT_Q4' in run['flags'], 'missing confidence diagnostics')
    if run['tp'] == 2:
        total = 40 * sum((n + 511) // 512 for n in inputs) + len(inputs) + steps * 41
        check(run['peer']['projections'] == total, 'unexpected TP2 exchange count')
    spans = run.get('joins', [])
    if 'TRACE_JOINS' in run['flags']:
        check(len(spans) == steps // 8, 'incomplete join sample')
    for i, (w, index, join, control) in enumerate(spans, 1):
        check(index == 8 * i and str(w) in trace, 'incorrect sampling period')
        check(len(join) == len(control) == 41 and min(join + control) >= 0, 'missing or negative HIP event')


def stats(runs, inputs):
    """Use the actual emitted length, including shorter EOS requests. First ID is prefill."""
    rows = [row for run in runs for row in run['rows'][1:]]
    def total(k):
        return sum(row[k] for row in rows)

    decoded = total(0) - len(rows)
    calls = total(7) - total(6)
    rounds = total(6)
    long_rows = [row for run in runs for n, row in zip(inputs[1:], run['rows'][1:]) if n == 8192]
    result = dict(prefill=sum(inputs[1:]) * len(runs) * 1e6 / total(2),
                  decode=decoded * 1e6 / total(3), ms=total(3) / calls / 1000,
                  tokens=decoded / calls, accepted=total(4) / rounds,
                  acceptance=total(4) / total(5), ordinary=calls - rounds,
                  rounds=rounds, output=decoded, calls=calls,
                  seconds=(total(2) + total(3)) / len(runs) / 1e6)
    result['capture_ms'] = total(8) / len(runs) / 1000
    wide = [r['widths'].get('8', {'calls': 0, 'us': 0}) for r in runs]
    if sum(t['calls'] for t in wide):
        result['wide_ms'] = sum(t['us'] for t in wide) / sum(t['calls'] for t in wide) / 1000
    if long_rows:
        result['eight'] = sum(r[0] - 1 for r in long_rows) * 1e6 / sum(r[3] for r in long_rows)
    if all('peer' in r for r in runs):
        result['projections'] = sum(r['peer']['projections'] for r in runs) / len(runs)
    if all('draft' in r for r in runs):
        draft = [x for run in runs for x in run['draft'][1:]]
        for tokens, counts in enumerate(zip(*(x[2] for x in draft)), 1):
            result[f'kept_{tokens}'] = sum(counts)
        result['shrink'] = sum(x[1] for x in draft)
        result['head_rows'] = sum(x[0] for x in draft)
        result['verified'] = total(5)
        if all(x[3] for x in draft):
            for j, label in enumerate(('draft_ms', 'verify_ms', 'commit_ms')):
                result[label] = sum(x[3][j] for x in draft) / rounds / 1000
    return result


def sampling(run):
    spans = [s for s in run['joins'] if s[0] == 8]
    return dict(samples=len(spans), join_ms=median(sum(s[2]) for s in spans) / 1000,
                layers_ms=median(sum(s[2][:-1]) for s in spans) / 1000,
                marker_ms=median(sum(s[3]) for s in spans) / 1000,
                first_us=median(s[2][0] for s in spans), layer38_us=median(s[2][38] for s in spans),
                head_us=median(s[2][40] for s in spans))


def validate_all(data):
    for k, run in data['runs'].items():
        validate(run, data['inputs'][run['fixture']])
        check(run['output'] == data['outputs'][run['fixture']], 'output digest mismatch: ' + k)
        check(run['binary'] in data['binaries'], 'unidentified binary')
        check(bool(run.get('joins')) == ('TRACE_JOINS' in run['flags']), 'unexpected join diagnostics')
        for entry in run.get('draft', []):
            check(bool(entry[3]) == ('TRACE_PHASES' in run['flags']), 'unexpected phase timings')
        if run['fixture'] == 'perf' and 'ADAPTIVE' not in run['flags'] and 'PREFIX_WIDTH' not in run['flags']:
            check(set(run['widths']) == {'1', '8'}, 'unexpected fixed width')
            if 'DRAFT_RERANK' not in run['flags']:
                check([r[4:8] for r in run['rows']] == [r[4:8] for r in data['runs']['f1']['rows']],
                      'fixed verification decisions changed: ' + k)
    for result in data['short'].values():
        check(result['output'] == data['outputs']['short'], 'short output digest mismatch')
        check(not result['differences'] and result['emitted'] == 238, 'short oracle mismatch')
    kernels = {'LATE_JOIN', 'VOCAB_STRIPE', 'SCREEN_WMMA', 'SCREEN_REDUCE'}
    prefix = {'PREFIX_WIDTH'}
    for left, right, changes in [('control', 'joint', kernels | prefix), ('control', 'single', prefix),
                                  ('locked', 'kernels', kernels), ('locked', 'control', {'ADAPTIVE'}),
                                  ('mix-base', 'mix-policy', prefix), ('mix-base', 'mix-joint', kernels | prefix),
                                  ('mix-base', 'mix-base-r', set())]:
        if left in data['runs'] and right in data['runs']:
            a, b = (data['runs'][k] for k in (left, right))
            check(a['binary'] == b['binary'] and a['fixture'] == b['fixture'], 'unmatched controls')
            check(set(a['flags']).isdisjoint(changes) and set(a['flags']) | changes == set(b['flags']),
                  'unexpected flags: ' + right)
    for names in data['groups'].values():
        check(len({(tuple(data['runs'][k]['flags']), data['runs'][k]['fixture'],
                    data['runs'][k]['tp'], data['runs'][k]['binary']) for k in names}) == 1, 'incompatible runs')


def main():
    data = json.loads(Path(__file__).with_name('runs.json').read_text())
    validate_all(data)
    for label, names in [*[(k, [k]) for k in data['runs']], *data['groups'].items()]:
        runs = [data['runs'][n] for n in names]
        values = stats(runs, data['inputs'][runs[0]['fixture']])
        if runs[0].get('joins'):
            values.update(sampling(runs[0]))
        print(label, {k: round(v, 4) for k, v in values.items()})


if __name__ == '__main__':
    main()
