"""Admit a 128K snapshot through the bounded read queue while another request runs."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.executor import Executor
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.scheduler import Scheduler
from rcptc_native.snapshot import Store, identity
from rcptc_native.storage import SnapshotQueue


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory',type=Path)
    a=p.parse_args()
    uniform.set(True)
    store=Store(a.directory/'objects',identity(a.model,a.tokenizer))
    handle=(a.directory/'latest').read_text()
    engine=Executor(Qwen4(a.model))
    frame=store.restore(handle,'experiment')
    if len(frame.history)!=131072 or frame.pending is None or frame.stop:
        raise ValueError('expected live 128K cursor')
    baseline=[]
    for _ in range(8):
        frame=frame.next(engine)
        baseline.append(frame.pending)
        if frame.stop:
            break
    del frame
    scheduler=Scheduler(engine,capacity=1,prefixes=0)
    other=scheduler.submit('other',prompt(Tokenizer.from_file(a.tokenizer),128,'code'),6)
    queue=SnapshotQueue(store,read_bytes=1<<30,write_bytes=1<<30)
    try:
        start=monotonic()
        ticket=queue.restore('cursor',handle,'experiment',1<<30)
        busy=0
        while True:
            scheduler.tick()
            ids,reason,_=scheduler.drain(other)
            busy+=len(ids)
            if reason:
                break
        done=monotonic()
        while True:
            ref=queue.admit(ticket,scheduler,8)
            if ref is not None:
                break
            if monotonic()-start>120:
                raise TimeoutError('restore deadline')
            sleep(.001)
        admitted=monotonic()
        out=[]
        while True:
            scheduler.tick()
            ids,reason,reused=scheduler.drain(ref)
            out.extend(ids)
            if reason:
                break
        result=dict(other_tokens=busy,other_s=done-start,wait_and_transfer_s=admitted-done,
                    continuation_s=monotonic()-admitted,reused=reused,steps=len(out),
                    equal=out==baseline,remaining=len(scheduler.live),charged_bytes=queue.stats['read_bytes'])
        print(json.dumps(result),flush=True)
        if out!=baseline or scheduler.live or queue.stats['read_bytes'] or reused!=131072:
            raise RuntimeError('asynchronous handoff failed')
    finally:
        queue.close()


if __name__=='__main__':
    main()
