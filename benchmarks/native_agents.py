"""Compare three 128K independent prefills to forks of one restored history."""
import argparse
import json
import time
from pathlib import Path
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.numerics import uniform
from rcptc_native.model import Qwen4
from rcptc_native.branches import Branches
from rcptc_native.snapshot import Frame, Store, identity, atomic
from rcptc_native.tiers import physical


def generate(m, start, suffix):
    frame = start.append(m, suffix)
    ids = []
    for _ in range(8):
        frame = frame.next(m)
        ids.append(frame.pending)
        if frame.stop:
            break
    return frame, ids


def exercise(m, root, tasks):
    b = Branches()
    parent = b.open(root)
    point = b.checkpoint(parent)
    refs = [b.fork(point, root.scope) for _ in tasks]
    b.close(parent)
    times = []
    answers = []
    for ref, suffix in zip(refs, tasks):
        start = time.monotonic()
        ticket, before = b.begin(ref)
        after, ids = generate(m, before, suffix)
        if not b.commit(ticket, after):
            raise RuntimeError('commit rejected')
        answers.append(ids)
        times.append(time.monotonic()-start)
    current = [b.begin(ref)[1] for ref in refs]
    used = physical(current)
    independent = sum(physical([v]) for v in current)
    stale, old = b.begin(refs[0])
    b.rollback(refs[0], point)
    if b.commit(stale, old):
        raise RuntimeError('stale generation accepted')
    ticket, before = b.begin(refs[0])
    after, ids = generate(m, before, tasks[0])
    if not b.commit(ticket, after) or ids!=answers[0]:
        raise RuntimeError('rollback changed output')
    b.close(refs[1])
    if b.begin(refs[2])[1] is not current[2]:
        raise RuntimeError('sibling mutated')
    b.close(refs[0])
    b.close(refs[2])
    b.release(point)
    return dict(outputs=answers, branch_s=times, unique_bytes=used, independent_bytes=independent)


def suffixes(tok):
    return [tok.encode('Paris.<|im_end|>\n<|im_start|>user\n'+text+
                        '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                        add_special_tokens=False).ids for text in [
        'Write a Python addition function.', 'Review this code: return x/0.',
        'Write an assertion for add(1,2).']]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory', type=Path)
    p.add_argument('--size', type=int, default=131072)
    p.add_argument('--reference', type=int, choices=range(3))
    p.add_argument('--uniform', action='store_true', help='match stable QSA and router path')
    args = p.parse_args()
    uniform.set(args.uniform)
    tok = Tokenizer.from_file(args.tokenizer)
    prefix = prompt(tok, args.size)
    tasks = suffixes(tok)
    args.directory.mkdir(parents=True, exist_ok=True)
    key = identity(args.model, args.tokenizer)
    m = Qwen4(args.model)
    if args.reference is not None:
        root = Frame('experiment', (), {})
        for i in range(0, len(prefix), 2048):
            root = root.append(m, prefix[i:i+2048], logits=False)
            if i%16384==0:
                print('rows', len(root.history), flush=True)
        _, ids = generate(m, root, tasks[args.reference])
        result = dict(ids=ids, key=key, size=args.size)
        atomic(args.directory/f'ref-{args.reference}.json', json.dumps(result).encode())
        print(result)
    else:
        store = Store(args.directory/'objects', key)
        paused = store.restore((args.directory/'latest').read_text(), 'experiment')
        if paused.history!=tuple(prefix) or paused.emitted!=1 or paused.pending is None:
            raise ValueError('unexpected branch point')
        # Deliberately fork the pre-sampling prompt, leaving the original
        # session and its already-published pending token untouched.
        root = Frame(paused.scope, paused.history, paused.state)
        result = exercise(m, root, tasks)
        print(result, flush=True)
        atomic(args.directory/'fork.json', json.dumps(result).encode())
        for i, ids in enumerate(result['outputs']):
            expected = json.loads((args.directory/f'ref-{i}.json').read_bytes())
            if expected!=dict(ids=ids, key=key, size=args.size):
                raise ValueError(f'agent {i} differs from independent execution')


if __name__=='__main__':
    main()
