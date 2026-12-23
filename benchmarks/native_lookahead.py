"""Sweep early index providers against identical resident QSA decode steps."""
import argparse
import json
from pathlib import Path
import torch
from native_paging import trial
from rcptc_native.lookahead import Lookahead
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Store, identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory', type=Path)
    p.add_argument('--distances', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--limit', type=int, default=8)
    p.add_argument('--uniform', action='store_true')
    args = p.parse_args()
    if args.limit<1 or not all(1<=d<=39 for d in args.distances):
        p.error('expected a positive output limit and distances from 1 through 39')
    uniform.set(args.uniform)
    store = Store(args.directory/'objects', identity(args.model, args.tokenizer))
    handle = (args.directory/'latest').read_text()
    model = Qwen4(args.model)
    trial(model, store, handle, None, 1)
    base, control = trial(model, store, handle, None, args.limit)
    if not control:
        raise RuntimeError('no continuation to compare')
    print(json.dumps(dict(mode='off', **base)), flush=True)
    # A recency-only baseline ignores the earlier hidden state.
    for predictor, distance in [('recent', 1)]+[('project', d) for d in args.distances]:
        model.lookahead = Lookahead(distance, predictor=predictor)
        result, output = trial(model, store, handle, None, args.limit)
        if (result['ids']!=base['ids'] or
                not all(torch.equal(x, y) for x, y in zip(control, output, strict=True))):
            raise RuntimeError('shadow changed the exact continuation')
        report = model.lookahead.summary()
        if not report['total'].get('queries'):
            raise RuntimeError('use a snapshot with more than 512 complete groups')
        print(json.dumps(dict(**result, **report, equal_logits=True)), flush=True)


if __name__=='__main__':
    main()
