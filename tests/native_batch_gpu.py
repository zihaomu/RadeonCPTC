"""Smoke the C++ batch boundary with two positions and a reusable prefix."""
import argparse
import os
import tempfile
import torch
from rcptc_native.model import Qwen4
from rcptc_native.executor import Executor
from rcptc_native.numerics import uniform, ordered_qsa, bf16_index
from rcptc_native.snapshot import Frame, Store


def check(m):
    runner=Executor(m,fused=ordered_qsa.get(),graphs=m.tp==1 and ordered_qsa.get())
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
    if ordered_qsa.get():
        # The malformed final KV forces an exception after 39 layers of work.
        # Discard this entire candidate and retry the same prefix.
        bad=frame.state.copy()
        bad[39]=dict(bad[39],kv=(bad[39]['kv'][0][:-1],))
        before=runner.stats()
        try:
            runner.step(bad,[13])
            raise AssertionError('incomplete KV page accepted')
        except RuntimeError:
            pass
        after=runner.stats()
        assert sum(after[k]-before[k] for k in ('replays','direct_moe'))==39
        if m.tp==2:
            assert after['peer_moe']-before['peer_moe']==39
        for state in [dict(frame.state,ordered_qsa=False),
                      dict(frame.state,bf16_index=not bf16_index.get()),
                      dict(frame.state,tp_layout='input' if m.tp==2 else 'output')]:
            try:
                runner.step(state,[13])
                raise AssertionError('incompatible math path accepted')
            except ValueError:
                pass
        assert torch.equal(runner.step(frame.state,[13])['logits'],refs[0]['logits'])
        key=dict(model='in-process',kv='i4r',tp=m.tp,path='test-qsa-fma1')
        if bf16_index.get():
            key['bf16_index']=True
        if m.tp==2:
            key['tp_layout']='output'
        with tempfile.TemporaryDirectory() as root:
            store=Store(root,key)
            name=store.save(frame)
            try:
                Store(root,dict(key,bf16_index=not bf16_index.get())).save(frame)
                raise AssertionError('wrong index precision accepted')
            except ValueError:
                pass
            restored=store.restore(name,frame.scope)
            assert torch.equal(runner.step(restored.state,[13])['logits'],refs[0]['logits'])
            try:
                Store(root,dict(key,path='test')).save(frame)
                raise AssertionError('incompatible snapshot accepted')
            except ValueError:
                pass
        print('late KV rejection, retry and ordered snapshot passed',m.tp,flush=True)
    assert torch.equal(frame.next(runner).next(runner).state['logits'],
                       runner.step(frame.state,[frame.next(runner).pending])['logits'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tp',type=int,choices=(1,2),default=1)
    p.add_argument('--ordered-qsa',action='store_true')
    p.add_argument('--bf16-index',action='store_true')
    a=p.parse_args()
    bf16_index.set(a.bf16_index)
    uniform.set(True)
    ordered_qsa.set(a.ordered_qsa or a.tp==2 or a.bf16_index)
    check(Qwen4(os.environ['MODEL'],tp=a.tp,tp_layout='output' if a.tp==2 else 'input'))
