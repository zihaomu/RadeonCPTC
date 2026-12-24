"""Create fixed token-ID workloads and score the rcptc-direct JSONL replies."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from native_quality import RECEIPT, addition, fixture
from rcptc_native.chat import render


def inputs(tok):
    short = [render(tok, s) for s in (
        'What is 2 + 3? Reply with one digit.',
        '法国的首都是哪里？只输出城市名称。',
        'Write a Python function that adds two integers.',
        'Explain matrix multiplication in two short sentences.',
    )]
    code = fixture(tok, 'old', 128)
    return {
        'suite': [code] * 4 + short + [fixture(tok, 'recall', 2112),
                                      fixture(tok, 'old', 2112), code],
        'eight': [fixture(tok, case, 8192) for case in ('old', 'recall', 'old')],
        'long': [fixture(tok, case, 131072) for case in ('old', 'recall')],
    }


def read(path, prompts):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(prompts):
        raise ValueError(f'{path} returned {len(rows)} of {len(prompts)} requests')
    for row, prompt in zip(rows, prompts):
        ids = row['ids']
        if (row['input_tokens'] != len(prompt) or not ids or row['prefill_us'] <= 0
                or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < 248320 for i in ids)
                or (len(ids) > 1 and row['decode_us'] <= 0)
                or row['stop'] != ('eos' if ids[-1] in (248044, 248046) else 'length')):
            raise ValueError(f'invalid reply in {path}')
    return rows


def mismatch(a, b):
    x, y = a['ids'], b['ids']
    for i, (u, v) in enumerate(zip(x, y), 1):
        if u != v:
            return i
    if len(x) != len(y) or a['stop'] != b['stop']:
        return min(len(x), len(y)) + 1
    return None


def rates(rows):
    def speed(items):
        return round(median(items), 2)
    return dict(prefill_tps=speed(r['input_tokens'] * 1e6 / r['prefill_us'] for r in rows),
                decode_tps=speed((len(r['ids']) - 1) * 1e6 / r['decode_us'] for r in rows),
                ttft_ms=speed(r['prefill_us'] / 1000 for r in rows),
                end_ms=speed((r['prefill_us'] + r['decode_us']) / 1000 for r in rows))


def summary(tok, folder, cases):
    def load(name, case='suite'):
        expected = cases[case]
        lines = (folder / (case + '.txt')).read_text().splitlines()
        if [list(map(int, line.split())) for line in lines] != expected:
            raise ValueError(f'input differs for {case}')
        return read(folder / (name + '.jsonl'), expected)

    def answer(row):
        return tok.decode(row['ids'], skip_special_tokens=True).strip()

    graph = load('graph')
    report = {}
    checks = report['checks'] = {}
    speeds = report['warm_128'] = {}
    for name in ('graph', 'eager', 'slots', 'base'):
        if name == 'base' and not (folder / 'base.jsonl').exists():
            continue
        rows = load(name)
        errors = [mismatch(a, b) for a, b in zip(graph, rows)]
        if name == 'base':
            report['first_mismatch_vs_base_1_based'] = errors
        else:
            if name != 'graph':
                checks[name + '_same_ids_and_stop'] = not any(errors)
            slots = {r['slot'] for r in rows}
            captures = sum(r['capture_us'] > 0 for r in rows)
            checks[name + '_captures'] = captures == (0 if name == 'eager' else len(slots))
            checks[name + '_replays'] = all(
                r['replays'] == (0 if name == 'eager' else len(r['ids']) - 1) for r in rows)
        if name == 'slots':
            checks['used_both_slots'] = {r['slot'] for r in rows} == {0, 1}
        else:
            warm = [rows[i] for i in (1, 2, 3, 10)]
            if any(len(r['ids']) != 32 for r in warm):
                raise ValueError('unexpected output length for timing sample')
            speeds[name] = rates(warm)
        checks[name + '_repeat'] = all(mismatch(rows[0], rows[i]) is None for i in (1, 2, 3, 10))
    checks['arithmetic'] = answer(graph[4]) == '5'
    checks['city'] = answer(graph[5]) == '巴黎'
    checks['receipt_2112'] = answer(graph[8]) == RECEIPT
    report['capture_us'] = graph[0]['capture_us']
    for name in ('eight', 'long'):
        if not (folder / (name + '.jsonl')).exists():
            continue
        rows = load(name, name)
        if name == 'eight':
            checks['repeat_8192'] = mismatch(rows[0], rows[2]) is None
        report[name] = [
            dict(**rates([row]), output=len(row['ids']), stop=row['stop'],
                 task='receipt' if i == 1 else 'addition',
                 passed=answer(row) == RECEIPT if i == 1 else addition(answer(row)),
                 ids_sha256=hashlib.sha256(json.dumps(row['ids']).encode()).hexdigest())
            for i, row in enumerate(rows)]
    report['task_checks'] = {name: all(r['passed'] for r in report[name])
                             for name in ('eight', 'long') if name in report}
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'score'))
    p.add_argument('tokenizer')
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(args.tokenizer)
    data = inputs(tokenizer)
    if args.action == 'prepare':
        args.folder.mkdir(parents=True, exist_ok=True)
        for name, prompts in data.items():
            text = ''.join(' '.join(map(str, ids)) + '\n' for ids in prompts)
            (args.folder / (name + '.txt')).write_text(text)
    else:
        result = summary(tokenizer, args.folder, data)
        print(json.dumps(result, indent=2))
        passed = all(result['checks'].values()) and all(result['task_checks'].values())
        raise SystemExit(0 if passed else 1)
