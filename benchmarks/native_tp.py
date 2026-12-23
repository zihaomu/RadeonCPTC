"""Compare actual sharded expert projections, transports and failure atomicity."""
import argparse
import json
import tempfile
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.numerics import uniform
from rcptc_native.model import Qwen4
from rcptc_native.snapshot import Frame, Store
from rcptc_native.scheduler import Scheduler


def run(m, ids):
    s = Frame('tp-test', (), {})
    for i in range(0, len(ids), 2048):
        s = s.append(m, ids[i:i+2048], logits=i+2048>=len(ids))
    output = []
    for _ in range(8):
        s = s.next(m)
        if not output:
            first = s
        output.append(s.pending)
        if s.stop:
            break
    return first, output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('--layout',choices=('input','output'),default='input')
    p.add_argument('--size', type=int, default=96)
    p.add_argument('--uniform', action='store_true', help='match stable QSA and router path')
    p.add_argument('--overlap', action='store_true')
    args = p.parse_args()
    if args.overlap and args.layout!='output':
        p.error('--overlap requires output partition')
    uniform.set(args.uniform)
    ids = prompt(Tokenizer.from_file(args.tokenizer), args.size)
    m = Qwen4(args.model, tp=2, tp_layout=args.layout)
    m.group.overlap=args.overlap
    print('links', m.group.links, 'path', m.group.path, flush=True)
    frame, expected = run(m, ids)
    print('tp2', expected, 'commits', m.group.completed, flush=True)
    # A failure after rank 0 has executed must not advance the source cursor.
    saved = m.layers[1][1][1]
    class Failed:
        device = saved.device
        def __call__(self, *args):
            raise RuntimeError('injected rank 1 failure')
        gate_shard = __call__
    scheduler = Scheduler(m)
    if frame.stop:
        raise ValueError('test requires a live first token')
    # This private store never leaves the lifetime of this model instance.
    with tempfile.TemporaryDirectory() as tmp:
        key = dict(model='in-process-test', tp=m.tp, kv=m.kv)
        if args.layout=='output':
            key['tp_layout']='output'
        store = Store(tmp, key)
        name = store.save(frame)
        try:
            Store(tmp, dict(key, tp=1)).restore(name, frame.scope)
            raise RuntimeError('TP1 accepted TP2 snapshot')
        except ValueError:
            pass
        other = 'output' if args.layout=='input' else 'input'
        try:
            Store(tmp, dict(key, tp_layout=other)).restore(name, frame.scope)
            raise RuntimeError('wrong TP2 layout accepted snapshot')
        except ValueError:
            pass
        ref = scheduler.resume(frame.scope, store.restore(name, frame.scope), len(expected)-1)
    count = m.group.completed
    frame_state = scheduler.live[ref].state
    old = frame_state[0]['gdn'].clone()
    m.layers[1][1][1] = Failed()
    try:
        scheduler.tick()
    except RuntimeError as e:
        if str(e)!='injected rank 1 failure':
            raise
    else:
        raise RuntimeError('injection did not run')
    finally:
        m.layers[1][1][1] = saved
        m.sync()
    if count!=m.group.completed or not torch.equal(old, frame_state[0]['gdn']):
        raise RuntimeError('partial commit')
    if scheduler.drain(ref)[:2]!=([], ''):
        raise RuntimeError('failure published an output')
    resumed = [frame.pending]
    for _ in expected[1:]:
        scheduler.tick()
        extra, stop, _ = scheduler.drain(ref)
        resumed.extend(extra)
        if stop:
            break
    if resumed!=expected:
        raise RuntimeError('TP2 continuation changed after fault')
    m.group.path = 'host'
    _, alternate = run(m, ids)
    if alternate!=expected:
        raise RuntimeError('transport divergence')
    print(json.dumps(dict(size=args.size, layout=args.layout, overlap=args.overlap, tp2=expected, host=alternate, restored_after_fault=resumed,
                          links=m.group.links, injected='no commit',
                          allocated=[torch.cuda.max_memory_allocated(d) for d in m.devices])))


if __name__=='__main__':
    main()
