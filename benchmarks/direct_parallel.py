"""Prepare fixed Direct workloads and compare TP and MTP against serial greedy IDs."""
import argparse
import hashlib
import json
from pathlib import Path

from direct import inputs, mismatch, rates, read
from native_quality import passed


def prompts(tokenizer):
    cases = inputs(tokenizer)
    s = cases['suite']
    return {'check': s[:3] + [s[9], s[8]] + s[4:8] + [s[4], s[0]],
            'scale': cases['eight'] + cases['long'][:1]}


def check_counters(row, depth, graph):
    rounds, proposed, accepted = (row[k] for k in ('rounds', 'proposed', 'accepted'))
    if not (0 <= accepted <= proposed == depth * rounds) or rounds < 0:
        raise ValueError('invalid MTP acceptance counters')
    if (not depth and rounds) or (depth and len(row['ids']) > depth + 1 and not rounds):
        raise ValueError('unexpected MTP mode')
    # A matched EOS ends the block before the correction/bonus row.
    normal = len(row['ids']) - 1 - rounds - accepted
    valid = {normal}
    if row['stop'] == 'eos' and accepted:
        valid.add(normal + 1)
    if not any(n >= 0 and row['replays'] == (2 * rounds + n if graph else 0) for n in valid):
        raise ValueError('inconsistent output length or replay count')


def compare(ref, rows, depth, graph):
    if not rows or len(rows) != len(ref):
        raise ValueError('missing results')
    for r in rows:
        check_counters(r, depth, graph)
    differences = [mismatch(x, y) for x, y in zip(ref, rows)]
    result = dict(first_mismatch_1_based=differences, same_ids_and_stop=not any(differences))
    if len(rows) == 11:
        warm = [rows[i] for i in (1, 2, 10)]
        result['warm_128'] = rates(warm)
        result['repeat_128'] = all(mismatch(rows[0], r) is None for r in warm)
    result['accepted'] = sum(r['accepted'] for r in rows)
    result['proposed'] = sum(r['proposed'] for r in rows)
    result['rounds'] = sum(r['rounds'] for r in rows)
    result['requests'] = [
        dict(**rates([r]), output=len(r['ids']), stop=r['stop'], input=r['input_tokens'],
             ids_sha256=hashlib.sha256(json.dumps(r['ids']).encode()).hexdigest(),
             **{k: r[k] for k in ('rounds', 'accepted', 'proposed', 'replays', 'capture_us',
                                  'prefill_us', 'decode_us')}) for r in rows]
    return result


def score(folder, cases, tok):
    def load(stem, case):
        return read(folder / (stem + '.jsonl'), cases[case])
    for name, rows in cases.items():
        saved = (folder / (name + '.txt')).read_text().splitlines()
        if [list(map(int, line.split())) for line in saved] != rows:
            raise ValueError('input mismatch: ' + name)
    baseline = load('zero', 'check')
    results = {}
    for name, depth, graph in [('zero', 0, True), ('m1', 1, True), ('m2', 2, True),
                               ('m3', 3, True), ('p0', 0, False), ('p1', 1, False),
                               ('p2', 2, False), ('p3', 3, False)]:
        rows = load(name, 'check')
        result = compare(baseline, rows, depth, graph)
        result['tasks'] = [tok.decode(rows[i]['ids'], skip_special_tokens=True).strip() == expected
                           for i, expected in ((4, 'MINT-4073'), (5, '5'), (6, '巴黎'))]
        results[name] = result
    windows = [('s0', 0, True), ('s1', 1, True), ('fscale', 0, False), ('mscale', 1, False)]
    if (folder / 't3scale.jsonl').exists():
        windows.append(('t3scale', 3, False))
    if any((folder / (name + '.jsonl')).exists() for name, _, _ in windows):
        # An optional earlier greedy control checks cross-revision parity.
        reference = load('oldscale' if (folder / 'oldscale.jsonl').exists() else 's0', 'scale')
        for name, depth, graph in windows:
            rows = load(name, 'scale')
            result = compare(reference, rows, depth, graph)
            result['repeat_8192'] = mismatch(rows[0], rows[2]) is None
            result['tasks'] = [passed('recall' if i == 1 else 'old',
                                      tok.decode(r['ids'], skip_special_tokens=True))
                               for i, r in enumerate(rows)]
            results[name] = result
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'score'))
    parser.add_argument('tokenizer')
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    cases = prompts(tok)
    if args.action == 'prepare':
        args.folder.mkdir(parents=True, exist_ok=True)
        for key, batch in cases.items():
            text = ''.join(' '.join(map(str, row)) + '\n' for row in batch)
            (args.folder / (key + '.txt')).write_text(text)
    else:
        summary = score(args.folder, cases, tok)
        print(json.dumps(summary, indent=2))
        ok = all(v['same_ids_and_stop'] and v.get('repeat_128', True)
                 and v.get('repeat_8192', True) and all(v['tasks']) for v in summary.values())
        raise SystemExit(0 if ok else 1)
