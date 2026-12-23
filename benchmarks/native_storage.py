"""Read a trusted local 128K snapshot on CPU and verify an asynchronous copy."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from rcptc_native.storage import SnapshotQueue
from rcptc_native.snapshot import Store
from rcptc_native.tiers import physical


def wait(queue,ticket):
    while True:
        value=queue.poll(ticket)
        if value is not None:
            return value
        time.sleep(.001)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--budget-mib',type=int,default=1024)
    args=p.parse_args()
    key=json.loads((args.directory/'base.json').read_text())['key']
    store=Store(args.directory/'objects',key)
    handle=(args.directory/'latest').read_text()
    budget=args.budget_mib<<20
    t=time.monotonic()
    frame=store.restore(handle,'experiment',device='cpu',payload_budget=budget)
    baseline=time.monotonic()-t
    with TemporaryDirectory(dir=args.directory.parent) as tmp:
        dst=Store(tmp,key)
        queue=SnapshotQueue(dst,read_bytes=budget,write_bytes=budget)
        try:
            t=time.monotonic()
            ticket=queue.save('session',frame)
            enqueue=time.monotonic()-t
            copy=wait(queue,ticket)
            saved=time.monotonic()-t
            if copy!=handle:
                raise RuntimeError('copied state changed')
            t=time.monotonic()
            ticket=queue.restore('session',copy,'experiment',budget)
            dispatch=time.monotonic()-t
            loaded=wait(queue,ticket)
            restored=time.monotonic()-t
            if dst.save(loaded)!=handle:
                raise RuntimeError('restored state changed')
            print(json.dumps(dict(rows=len(loaded.history),state_bytes=physical([loaded]),equal=True,
                                  synchronous_s=baseline,write_submit_s=enqueue,write_s=saved,
                                  read_submit_s=dispatch,read_s=restored,stats=dict(queue.stats))))
        finally:
            queue.close()


if __name__=='__main__':
    main()
