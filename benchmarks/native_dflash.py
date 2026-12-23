"""Matched greedy, DFlash2 chain, sibling tree and MTP3 trials on one resident trunk."""
import argparse
import json
from time import perf_counter
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.dflash import DFlash2, verify_paths
from rcptc_native.model import Qwen4
from rcptc_native.mtp import Draft, verify
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame


class TimedTarget:
    """Track target verification and replay separately on the synchronous eager path."""
    def __init__(self, model):
        self.model = model
        self.verify_s = self.replay_s = 0.
        self.calls = self.replays = self.rows = 0

    def batch(self, work):
        start = perf_counter()
        results = self.model.batch(work)
        self.verify_s += perf_counter()-start
        self.calls += 1
        self.rows += sum(len(tokens) for _, tokens, _ in work)
        return results

    def step(self, state, tokens, *, logits=True):
        if logits=='all':
            return self.batch([(state, tokens, logits)])[0]
        start = perf_counter()
        trial = self.model.step(state, tokens)
        self.replay_s += perf_counter()-start
        self.replays += 1
        return trial


def trial(model, ids, mode, limit):
    if limit<1 or len(ids)+limit>1048576:
        raise ValueError('invalid generation length')
    model.sync()
    target = TimedTarget(model)
    draft_s = 0.
    by_round = []
    start=perf_counter()
    frame=Frame('paired',(),{})
    for i in range(0,len(ids),2048):
        frame=frame.append(model,ids[i:i+2048],logits=i+2048>=len(ids))
    frame=frame.next(model)
    ready=perf_counter()
    output=[frame.pending]
    accepted=proposed=rounds=alternate=0
    while len(output)<limit and not frame.stop:
        before = accepted
        depth=min(limit-len(output)-1,7)
        if mode=='off' or not depth:
            frame=frame.next(model)
            out=[frame.pending]
        elif mode=='mtp3':
            tic = perf_counter()
            proposals = model.draft.propose(frame,min(3,depth))
            draft_s += perf_counter()-tic
            frame,out,a=verify(target,frame,proposals)
            proposed+=len(proposals)
            accepted+=a
        else:
            tic = perf_counter()
            paths=model.dflash.propose(frame,depth,tree=mode=='tree')
            draft_s += perf_counter()-tic
            frame,out,a,winner=verify_paths(target,frame,paths)
            alternate+=winner
            proposed+=sum(map(len,paths))
            accepted+=a
        by_round.append(accepted-before)
        output.extend(out)
        rounds+=1
    model.sync()
    return output,dict(size=len(ids),mode=mode,prefill_s=ready-start,decode_s=perf_counter()-ready,rows=len(output),
                       draft_s=draft_s,verify_s=target.verify_s,replay_s=target.replay_s,
                       verify_calls=target.calls,verified_rows=target.rows,replays=target.replays,
                       accepted_by_round=by_round,rounds=rounds,accepted=accepted,proposed=proposed,alternate=alternate,stop=frame.stop or 'limit')


def suite(model,ids,draft,limit):
    base,report=trial(model,ids,'off',limit)
    print(json.dumps(report),flush=True)
    baseline_stop=report['stop']
    failures=[]
    try:
        model.dflash=DFlash2(model,draft)
        for mode in ('chain','tree','mtp3'):
            if mode=='mtp3':
                model.dflash=None
                model.draft=Draft(model)
            output,report=trial(model,ids,mode,limit)
            equal=output==base and report['stop']==baseline_stop
            first=next((i for i,(x,y) in enumerate(zip(output,base)) if x!=y),None)
            if first is None and len(output)!=len(base):
                first=min(len(output),len(base))
            print(json.dumps(dict(**report,equal=equal,first_difference=first)),flush=True)
            if not equal:
                failures.append(mode)
    finally:
        model.dflash=None
        model.draft=None
    if failures:
        raise RuntimeError(f'greedy divergence in {failures}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('draft')
    p.add_argument('--size',type=int,default=128)
    p.add_argument('--limit',type=int,default=16)
    a=p.parse_args()
    uniform.set(True)
    suite(Qwen4(a.model),prompt(Tokenizer.from_file(a.tokenizer),a.size,'code'),a.draft,a.limit)
