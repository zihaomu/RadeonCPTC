"""Interrupt a private writer before publication of the next 128K generation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from rcptc_native.numerics import uniform
from rcptc_native.model import Qwen4
from rcptc_native.snapshot import Store, atomic, identity


def objects(store):
    return {p.name: p.stat().st_size for p in store.root.iterdir()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('tokenizer')
    parser.add_argument('directory', type=Path)
    parser.add_argument('--uniform', action='store_true')
    args = parser.parse_args()
    uniform.set(args.uniform)
    key = identity(args.model, args.tokenizer)
    source = Store(args.directory/'objects', key)
    initial = source.restore((args.directory/'latest').read_text(), 'experiment')
    model = Qwen4(args.model)
    advanced = initial.next(model)
    with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
        store = Store(Path(tmp)/'objects', key)
        pointer = Path(tmp)/'latest'
        first = store.save(initial)
        atomic(pointer, first.encode())
        old = objects(store)
        second = store.save(advanced)
        current = objects(store)
        new = current.keys()-old.keys()
        if not new or not set(old)<=set(current):
            raise RuntimeError('invalid incremental commit')
        # Only the child running this file on the temporary pointer is interrupted.
        result = subprocess.run([sys.executable, __file__, '--private-writer', tmp, second])
        if result.returncode!=73 or pointer.read_text()!=first:
            raise RuntimeError('previous pointer lost')
        before = store.restore(pointer.read_text(), initial.scope)
        if store.save(before.next(model))!=second:
            raise RuntimeError('continuation changed after writer exit')
        atomic(pointer, second.encode())
        after = store.restore(pointer.read_text(), initial.scope)
        if after.emitted!=before.emitted+1 or after.pending!=advanced.pending:
            raise RuntimeError('failed to publish next generation')
        print(json.dumps(dict(rows=len(initial.history), first_bytes=sum(old.values()),
                              additional_bytes=sum(current[n] for n in new),
                              additional_objects=len(new), child_exit=result.returncode,
                              previous_replayed=True, committed=after.emitted)))


if __name__=='__main__':
    if sys.argv[1:2]==['--private-writer']:
        def interrupt(source, target):
            os._exit(73)
        os.replace = interrupt
        atomic(Path(sys.argv[2])/'latest', sys.argv[3].encode())
    else:
        main()
