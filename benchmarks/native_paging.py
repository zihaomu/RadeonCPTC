"""Compare resident and demand-paged i4r continuation from one local snapshot."""
import argparse
import json
from pathlib import Path
import time
import torch
from rcptc_native.numerics import uniform
from rcptc_native.model import Qwen4
from rcptc_native.paging import Pager
from rcptc_native.snapshot import Store, identity
from rcptc_native.tiers import physical


def trial(model, store, handle, pager, limit):
    start = time.monotonic()
    frame = store.restore(handle, 'experiment', pager=pager)
    model.sync()
    restored = time.monotonic()
    hot = physical([frame])
    ids = []
    outputs = []
    for _ in range(limit):
        if frame.stop:
            break
        frame = frame.next(model)
        ids.append(frame.pending)
        outputs.append(frame.state['logits'])
    model.sync()
    ended = time.monotonic()
    result = dict(ids=ids, restore_s=restored-start, continuation_s=ended-restored,
                  initial_retained_bytes=hot, rows=len(ids))
    if pager:
        result.update(cache_peak_bytes=pager.peak, hits=pager.hits, misses=pager.misses,
                      payload_read_bytes=pager.bytes_read)
    return result, [t.cpu() for t in outputs]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory', type=Path)
    p.add_argument('--limit', type=int, default=2)
    p.add_argument('--pool-mib', type=int, default=8)
    p.add_argument('--uniform', action='store_true', help='match stable QSA and router path')
    args = p.parse_args()
    uniform.set(args.uniform)
    if args.limit<1:
        p.error('expected a positive continuation limit')
    store = Store(args.directory/'objects', identity(args.model, args.tokenizer))
    handle = (args.directory/'latest').read_text()
    model = Qwen4(args.model)
    # Warm both the model and file cache. Measure application reads only.
    trial(model, store, handle, None, 1)
    base, control = trial(model, store, handle, None, args.limit)
    if not control:
        raise RuntimeError('empty continuation')
    print(json.dumps(dict(mode='resident', **base)), flush=True)
    for ahead in (False, True):
        pager = Pager(store, 'experiment', args.pool_mib<<20, ahead)
        try:
            result, output = trial(model, store, handle, pager, args.limit)
            if (result['ids']!=base['ids'] or pager.peak>pager.budget or
                    not all(torch.equal(x, y) for x, y in zip(control, output, strict=True))):
                raise RuntimeError('demand continuation or pool limit diverged')
            print(json.dumps(dict(mode='ahead' if ahead else 'demand',
                                  equal_logits=True, **result)), flush=True)
        finally:
            pager.close()


if __name__=='__main__':
    main()
