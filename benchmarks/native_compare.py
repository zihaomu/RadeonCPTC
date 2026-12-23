"""Fail closed on incomplete or divergent 8K/128K native parity runs."""
import argparse
import json
from pathlib import Path
import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value)


def check(runs, size):
    ref = runs['tp1']
    comparisons = {}
    for name, row in runs.items():
        tp = 2 if name in ('tp2', 'cpp2') else 1
        require(row['tp'] == tp and row['size'] == size, f'{name} has wrong TP or length')
        require(digest(row['input']) and row['input'] == ref['input'], f'{name} prompt mismatch')
        require(len(row['ids']) == len(row['logits']) == 32 and row['stop'] == 'length',
                f'{name} needs 32 greedy outputs')
        require(all(map(digest, row['logits'])), f'{name} incomplete logits')
        summary = dict(different_ids=sum(a != b for a, b in zip(row['ids'], ref['ids'], strict=True)),
                       different_logits=sum(a != b for a, b in zip(row['logits'], ref['logits'], strict=True)))
        if name.startswith('cpp'):
            require(row.get('match') is True, f'{name} needs a reference run')
            if tp == 1:
                require(row['graphs'] == 35 and row['replays'] > 0, 'missing TP1 graphs')
            else:
                require(all(row[k] > 0 for k in ('peer_gdn', 'peer_moe', 'peer_qsa_tiles')),
                        'missing TP2 work')
            summary.update(prefill_tps=size*1e6/row['prefill_us'], decode_tps=31e6/row['decode_us'],
                           ttft_s=row['prefill_us']/1e6, wall_s=row['wall_s'], peak_bytes=row['peak_bytes'])
        else:
            require(row['ordered_qsa'] is True and row['layout'] == ('input' if tp == 1 else 'output')
                    and row['transport'] == ('local' if tp == 1 else 'peer'), f'{name} wrong math path')
            blocks = row['blocks']
            require(len(blocks) == size//2048 and all(len(b) == 40 and all(map(digest, b)) for b in blocks),
                    f'{name} incomplete layer signatures')
            summary['different_summaries'] = sum(x != y for a, b in zip(blocks, ref['blocks'], strict=True)
                                                 for x, y in zip(a, b, strict=True))
        require(not any(v for k, v in summary.items() if k.startswith('different_')),
                f'{size} {name} diverged {summary}')
        comparisons[name] = summary
    return dict(input=ref['input'], layers=size//2048*40, ids=ref['ids'], logits=ref['logits'],
                stop=ref['stop'], comparisons=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tp1', 'repeat', 'tp2', 'cpp1', 'cpp2'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    sources = (a.tp1, a.repeat, a.tp2)
    require(len({f.resolve().with_suffix('.0.json') for f in sources}) == 3, 'supply three distinct runs')
    result = {}
    for label, size in [('prefix', 8192), ('0', 131072)]:
        runs = {name: json.loads(path.with_suffix(f'.{label}.json').read_text())
                for name, path in zip(('tp1', 'repeat', 'tp2'), sources, strict=True)}
        for name, path in [('cpp1', a.cpp1), ('cpp2', a.cpp2)]:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            windows = [r for r in rows if r['kind'] == 'window' and r['size'] == size]
            require(len(windows) == 1, f'{name} missing or duplicate {size} output')
            runs[name] = windows[0]
        result[str(size)] = check(runs, size)
    print(json.dumps(dict(equal=True, windows=result), indent=2))


if __name__ == '__main__':
    main()
