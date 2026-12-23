"""Replay three distinct allocations from one trusted checkpoint under pressure."""
import argparse
import json
from pathlib import Path
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Store, identity
from rcptc_native.tiers import Tiers, physical


def exercise(store, handle, scope):
    frame = store.restore(handle, scope)
    size = physical([frame])
    pool = Tiers(store, size, size)
    pool.park('first', frame)
    del frame
    for name in ('second', 'third'):
        pool.park(name, store.restore(handle, scope))
        if physical(pool.gpu.values())>size or physical(pool.ram.values())>size:
            raise RuntimeError('pool exceeded its retained budget')
    restored = pool.take(scope, 'first')
    path = [(a, b) for (_, name), a, b in pool.events if name=='first']
    if path != [('gpu', 'ram'), ('ram', 'nvme'), ('nvme', 'ram'), ('ram', 'gpu')]:
        raise RuntimeError('incomplete pressure trajectory')
    if store.save(restored)!=handle:
        raise RuntimeError('content changed across tiers')
    return dict(pool_bytes=size, events=pool.events)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory', type=Path)
    p.add_argument('--uniform', action='store_true', help='match stable QSA and router path')
    args = p.parse_args()
    uniform.set(args.uniform)
    store = Store(args.directory/'objects', identity(args.model, args.tokenizer))
    print(json.dumps(exercise(store, (args.directory/'latest').read_text(), 'experiment')))
