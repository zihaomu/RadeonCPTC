"""Park two branches, advance a third and resume after process exit."""
import argparse
import json
from pathlib import Path
import time
from tokenizers import Tokenizer
from native_agents import suffixes
from native_session import PROCESS
from rcptc_native.numerics import uniform
from rcptc_native.branches import Branches
from rcptc_native.model import Qwen4
from rcptc_native.snapshot import Frame, Store, atomic, identity
from rcptc_native.tiers import Tiers, physical


def prepare(model, store, directory, tasks):
    scope = 'experiment'
    parent = store.restore((directory/'latest').read_text(), scope)
    branches = Branches()
    root = branches.open(Frame(scope, parent.history, parent.state))
    point = branches.checkpoint(root)
    handles = [branches.fork(point, scope) for _ in tasks]
    branches.close(root)
    branches.release(point)
    del parent
    expected = {}
    times = {}
    for i, (handle, suffix) in enumerate(zip(handles, tasks)):
        ticket, start = branches.begin(handle)
        t = time.monotonic()
        frame = start.append(model, suffix).next(model)
        times[str(i)] = time.monotonic()-t
        if not branches.commit(ticket, frame) or frame.stop:
            raise RuntimeError('unexpected branch state')
        expected[str(i)] = [frame.pending]
    budget = (1<<20)+max(physical([branches.begin(h)[1]]) for h in handles)
    pool = Tiers(store, budget, budget)
    for i in range(2):
        pool.park(str(i), branches.begin(handles[i])[1])
        branches.close(handles[i])
    del start, frame
    # Move the second branch to RAM so the first one must spill to disk.
    pool.trim(0)
    if (scope, '0') not in pool.cold or (scope, '1') not in pool.ram:
        raise RuntimeError('expected one cold and one host-resident sibling')
    ticket, frame = branches.begin(handles[2])
    frame = frame.next(model)
    if not branches.commit(ticket, frame):
        raise RuntimeError('active branch failed')
    expected['2'].append(frame.pending)
    pool.park('2', frame)
    branches.close(handles[2])
    started = time.monotonic()
    group = pool.checkpoint(scope)
    return dict(process=PROCESS, handle=group, ids=expected, first_s=times, events=pool.events,
                checkpoint_s=time.monotonic()-started, budget=budget)


def resume(model, store, directory, record):
    if record['process']==PROCESS:
        raise RuntimeError('restart required')
    start = time.monotonic()
    frames = store.restore_group(record['handle'], 'experiment', record['ids'])
    model.sync()
    restore = time.monotonic()-start
    used = physical(frames.values())
    separate = sum(physical([f]) for f in frames.values())
    if used>=separate:
        raise RuntimeError('no physical sharing after restore')
    for name, frame in frames.items():
        ref = json.loads((directory/f'ref-{name}.json').read_text())
        ids = record['ids'][name]
        if frame.pending!=ids[-1] or frame.emitted!=len(ids) or store.key!=ref['key']:
            raise RuntimeError('wrong pending cursor or checkpoint')
        while len(ids)<8 and not frame.stop:
            frame = frame.next(model)
            ids.append(frame.pending)
        if ids!=ref['ids']:
            raise RuntimeError('resumed branch differs from independent baseline')
    return dict(process=PROCESS, restore_s=restore, unique_bytes=used,
                independent_bytes=separate, outputs=record['ids'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'resume'))
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory', type=Path)
    p.add_argument('--uniform', action='store_true', help='match stable QSA and router path')
    args = p.parse_args()
    uniform.set(args.uniform)
    store = Store(args.directory/'objects', identity(args.model, args.tokenizer))
    model = Qwen4(args.model)
    manifest = args.directory/'siblings.json'
    if args.action=='prepare':
        data = prepare(model, store, args.directory, suffixes(Tokenizer.from_file(args.tokenizer)))
        atomic(manifest, json.dumps(data).encode())
    else:
        data = resume(model, store, args.directory, json.loads(manifest.read_text()))
    print(json.dumps(data), flush=True)


if __name__=='__main__':
    main()
