"""Use one committed i4r snapshot for paired decode across likely engine changes."""
import argparse
import json
from pathlib import Path
from time import monotonic
import torch
from rcptc_native.accelerate import MoEGraphs, fused
from rcptc_native.executor import Executor
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Store, identity


def trial(m,frame,steps):
    ids,values=[],[]
    start=monotonic()
    for _ in range(steps):
        if frame.stop:
            break
        frame=frame.next(m)
        ids.append(frame.pending)
        values.append(frame.state['logits'])
    elapsed=monotonic()-start
    frame.validate('i4r')
    return ids,torch.stack(values),elapsed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory',type=Path)
    p.add_argument('--steps',type=int,default=8)
    a=p.parse_args()
    uniform.set(True)
    m=Qwen4(a.model)
    native=Executor(m)
    store=Store(a.directory/'objects',identity(a.model,a.tokenizer))
    frame=store.restore((a.directory/'latest').read_text(),'experiment')
    if frame.pending is None or frame.stop or a.steps<3:
        raise ValueError('expected a pending token and at least three test steps')
    graphs=MoEGraphs(m)
    trial(m,frame,1)
    trial(native,frame,1)
    expected,ref,_=trial(m,frame,a.steps)
    failures=[]
    for key in ('eager','cpp','fused','capture','graph','eager'):
        m.graphs=graphs if key in ('graph','capture') else None
        token=fused.set(key=='fused')
        try:
            out,values,s=trial(native if key=='cpp' else m,frame,a.steps)
        finally:
            fused.reset(token)
            m.graphs=None
        ok=torch.equal(ref,values)
        print(json.dumps(dict(mode=key,context=len(frame.history),steps=len(out),equal=out==expected,
                              logits_equal=ok,seconds=s,captured=graphs.captured,
                              replays=graphs.replayed)),flush=True)
        if not ok or out!=expected:
            failures.append(key)
    if failures:
        raise RuntimeError(f'continuation diverged in {failures}')


if __name__=='__main__':
    main()
