"""Smoke the C++ batch boundary with two positions and a reusable prefix."""
import os
import torch
from rcptc_native.model import Qwen4
from rcptc_native.executor import Executor
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame


def check(m):
    runner=Executor(m)
    prefix=[248045,846,198,3710,369,279,6511,314,9338,30,21134,440,799,3299]
    frame=Frame('test',(),{}).append(runner,prefix)
    frame.validate('i4r')
    work=[(frame.state,[13],True), (frame.state,[198,727,884,2784,25],True)]
    results=runner.batch(work)
    refs=[m.step(prev,ids) for prev,ids,_ in work]
    for a,b in zip(results,refs,strict=True):
        error=(a['logits']-b['logits']).abs().max().item()
        print('batch',a['length'],'max_logits',error)
        assert error==0
    frame.validate('i4r')
    assert torch.equal(frame.next(runner).next(runner).state['logits'],
                       runner.step(frame.state,[frame.next(runner).pending])['logits'])


if __name__=='__main__':
    uniform.set(True)
    check(Qwen4(os.environ['MODEL']))
