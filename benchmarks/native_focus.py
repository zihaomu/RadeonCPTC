"""Paired native Decode controls. Never time the Python per-token loop."""
import argparse
import json
from pathlib import Path
import time

from tokenizers import Tokenizer
import torch

from native_triad import exact_state, trial
from native_session import prompt
from rcptc_native.executor import Executor
from rcptc_native.model import Qwen4
from rcptc_native.numerics import ordered_qsa, uniform, bf16_index

COUNTERS = ('qsa_copies', 'gdn_copies', 'moe_copies', 'peer_bytes', 'replays',
            'qsa_replays', 'gdn_replays', 'attention_capture_us')


def short_run(runner, tokens, n, trace):
    counters = runner.stats()
    if trace:
        row = trial(runner, tokens, n)
    else:
        begin = time.monotonic()
        ids, _ = runner.generate(tokens, n)
        runner.model.sync()
        row = dict(ids=ids, wall_s=time.monotonic()-begin, **runner.stats())
    row['delta'] = {k: row[k]-counters[k] for k in COUNTERS}
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('output', type=Path)
    p.add_argument('--tp', type=int, required=True, choices=(1, 2))
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--bf16-index', action='store_true')
    a = p.parse_args()
    if not 2 <= a.rounds <= 20 or not 5 <= a.steps <= 256:
        p.error('use 2 to 20 rounds and 5 to 256 steps')
    uniform.set(True)
    ordered_qsa.set(True)
    bf16_index.set(a.bf16_index)
    dual = a.tp == 2
    tok = Tokenizer.from_file(a.tokenizer)
    model = Qwen4(a.model, tp=a.tp, transport='peer' if dual else 'auto',
                  tp_layout='output' if dual else 'input')
    model.group.overlap = True
    modes = ['baseline', 'graphs']
    if dual:
        modes += ['packet', 'both']
    runners = {name: Executor(model, fused=True, graphs=not dual,
                              attention_graphs=name in ('graphs', 'both'),
                              coalesce=name in ('packet', 'both')) for name in modes}
    target = runners[modes[-1]]
    short = prompt(tok, 128, 'code')
    with a.output.open('x') as f:
        def save(**row):
            print(json.dumps(dict(tp=a.tp, bf16_index=a.bf16_index, **row)), file=f, flush=True)
            print(row['phase'], row.get('mode'), row.get('decode_us'), row.get('match'), flush=True)
            if not row.get('match'):
                raise RuntimeError('native control diverged')

        for name, runner in runners.items():
            r = short_run(runner, short, a.steps, True)
            if name == 'baseline':
                ref = r
            save(phase='trace', mode=name,
                 match=all(ref[k] == r[k] for k in ('ids', 'logits', 'stop')), **r)
            if name in ('graphs', 'both'):
                if r['qsa_graphs'] != 10 or r['gdn_graphs'] != 30:
                    raise RuntimeError('incomplete graph coverage')
        for i in range(a.rounds):
            for name in (modes if i%2 == 0 else reversed(modes)):
                r = short_run(runners[name], short, a.steps, False)
                save(phase='warm', mode=name, repeat=i, match=r['ids'] == ref['ids'], **r)
        if dual:
            # Same prompt with and without decode. Subtraction isolates
            # single-row copies while keeping the timed A/B loop hook-free.
            for name, runner in runners.items():
                prefill = short_run(runner, short, 1, False)
                sample = short_run(runner, short, 5, False)
                delta = {k:sample['delta'][k]-prefill['delta'][k] for k in COUNTERS}
                expected = (20, 60, 160) if name in ('packet', 'both') else (50, 150, 240)
                actual = tuple(delta[k] for k in COUNTERS[:3])
                save(phase='copies', mode=name, delta=delta, steps=4,
                     match=actual==tuple(4*x for x in expected) and sample['ids']==ref['ids'][:5])
        long = prompt(tok, 2112, 'code')
        # Branch from a sparse boundary and interleave unrelated positions.
        prefix = model.step({}, long[:2048])
        tiny = model.step({}, short[:97])
        work = [(prefix, long[2048:2049], True), (tiny, short[97:98], True)]
        old = target.batch(work)
        next_work = [(old[1], short[98:99], True), (old[0], long[2049:2050], True)]
        again = target.batch(next_work)
        for inputs, outputs in ((work, old), (next_work, again)):
            for (state, ids, _), item in zip(inputs, outputs, strict=True):
                exact_state(item, model.step(state, ids))
        save(phase='state', match=True, lengths=[s['length'] for s in old+again])
        del work, old, again, next_work, prefix, tiny, inputs, outputs, state, item
        # The mixed eager/graph oracle above holds two generations of
        # recurrent state. Reclaim cached blocks before untimed switches.
        model.sync()
        torch.cuda.empty_cache()
        for ids in (prompt(tok, 96, 'city'), long, short):
            r0 = short_run(runners['baseline'], ids, 8, True)
            for name in modes[1:]:
                r = short_run(runners[name], ids, 8, True)
                save(phase='switch', size=len(ids), mode=name,
                     match=all(r[k] == r0[k] for k in ('ids', 'logits', 'stop')), **r)


if __name__ == '__main__':
    main()
