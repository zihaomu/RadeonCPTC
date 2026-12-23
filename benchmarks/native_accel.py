"""Paired eager, HIP fusion and MoE graph trials. Keep each candidate independent."""
import argparse
import json
from time import perf_counter
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.accelerate import fused, MoEGraphs
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame


def measure(model, ids, steps):
    model.sync()
    start=perf_counter()
    frame=Frame('paired',(),{}).append(model,ids).next(model)
    first=perf_counter()
    outputs=[frame.pending]
    logits=[frame.state['logits']]
    while not frame.stop and len(outputs)<steps:
        frame=frame.next(model)
        outputs.append(frame.pending)
        logits.append(frame.state['logits'])
    model.sync()
    return dict(prefill_s=first-start,decode_s=perf_counter()-first,rows=len(outputs)),outputs,torch.stack(logits)


def suite(model, ids, steps):
    measure(model,ids,2)
    _,expected,ref=measure(model,ids,steps)
    graphs=MoEGraphs(model)
    failures=[]
    for name in ('eager','fused','fused','eager','capture','graph','graph','eager'):
        mode=fused.set(name=='fused')
        model.graphs=graphs if name in ('graph','capture') else None
        try:
            result,tokens,values=measure(model,ids,steps)
        finally:
            model.graphs=None
            fused.reset(mode)
        exact=torch.equal(ref,values)
        diff=(values-ref).abs().max().item() if values.shape==ref.shape else None
        print(json.dumps(dict(mode=name,**result,ids_equal=expected==tokens,
                              equal_logits=exact,max_logits=diff,captured=graphs.captured,
                              replays=graphs.replayed)),flush=True)
        if tokens!=expected or not exact:
            failures.append(name)
    if failures or not graphs.replayed:
        raise RuntimeError(f'check modes {failures}, replays={graphs.replayed}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('--size',type=int,default=128)
    p.add_argument('--limit',type=int,default=8)
    a=p.parse_args()
    uniform.set(True)
    suite(Qwen4(a.model),prompt(Tokenizer.from_file(a.tokenizer),a.size,'code'),a.limit)
