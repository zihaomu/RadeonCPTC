"""Paired standalone C++ and eager controls for QSA, fusion, graph replay and TP2."""
import argparse
from pathlib import Path
import json
import time
import torch
from tokenizers import Tokenizer
from native_parity import fingerprint, prompt
from rcptc_native.model import Qwen4, EOS
from rcptc_native.executor import Executor
from rcptc_native.numerics import ordered_qsa, uniform
from rcptc_native.snapshot import Frame


def exact_state(a,b):
    if a['length']!=b['length'] or not torch.equal(a['logits'],b['logits']):
        raise RuntimeError('cursor or logits mismatch')
    for i in range(40):
        if a[i].keys()!=b[i].keys():
            raise RuntimeError(f'mismatched keys in layer {i}')
        for k,x in a[i].items():
            y=b[i][k]
            if k in ('keys','kv'):
                x,y=torch.cat(x),torch.cat(y)
            if not (x==y if k=='tokens' else torch.equal(x,y)):
                raise RuntimeError(f'state mismatch in {i}.{k}')


def eager(model,ids,limit):
    frame=Frame('control',(),{})
    for start in range(0,len(ids),2048):
        frame=frame.append(model,ids[start:start+2048],logits=start+2048>=len(ids))
    out,logits=[],[]
    for _ in range(limit):
        frame=frame.next(model)
        out.append(frame.pending)
        logits.append(fingerprint(frame.state['logits']))
        if frame.stop:
            break
    return out,logits


def trial(runner,ids,limit):
    start=time.monotonic()
    pred,values=runner.generate(ids,limit,trace=True)
    runner.model.sync()
    elapsed=time.monotonic()-start
    return dict(ids=pred,logits=[fingerprint(v) for v in values],wall_s=elapsed,
                stop='eos' if pred[-1] in EOS else 'length',**runner.stats())


def suite(model,tok,emit):
    plain=Executor(model)
    variants={'plain':plain,'fused':Executor(model,fused=True)}
    if model.tp==1:
        variants.update(graph=Executor(model,graphs=True),combined=Executor(model,graphs=True,fused=True))
    tested=variants['combined' if model.tp==1 else 'fused']
    ids=prompt(tok,2112,'code')
    prev=model.step({},ids[:2048])
    work=[(prev,ids[2048:],True),(prev,ids[2048:2049],True)]
    actual=tested.batch(work)
    for item,ref in zip(actual,model.batch(work),strict=True):
        exact_state(item,ref)
    for item,(before,tokens,_) in zip(actual,work,strict=True):
        exact_state(item,model.step(before,tokens))
    emit(dict(kind='state',lengths=[s['length'] for s in actual],match=True))
    del actual,prev,work,ref,item,before
    short=prompt(tok,128,'code')
    reference=eager(model,short,12)
    # Separate first use from steady state. Run the same four paths in reverse
    # order on the second pass, recording the entire vocabulary each step.
    for phase in ('cold','forward','reverse'):
        for name in (reversed(variants) if phase=='reverse' else variants):
            before=variants[name].stats()
            trial_result=trial(variants[name],short,12)
            calls=sum(trial_result[k]-before[k] for k in ('replays','direct_moe'))
            if calls!=40*len(trial_result['ids']):
                raise RuntimeError('unexpected number of MoE dispatches')
            ok=reference==(trial_result['ids'],trial_result['logits'])
            emit(dict(kind='timing',mode=name,phase=phase,match=ok,**trial_result))
            if not ok:
                raise RuntimeError(f'logit mismatch in {name}')
    for query in (prompt(tok,96,'city'),ids,short):
        ref=eager(model,query,8)
        result=trial(tested,query,8)
        ok=ref==(result['ids'],result['logits'])
        emit(dict(kind='routing',size=len(query),match=ok,**result))
        if not ok:
            raise RuntimeError('changed request diverged')
    stats=tested.stats()
    if model.tp==1:
        if stats['graphs']!=35 or not stats['replays']:
            raise RuntimeError('expected 35 captured MoE layers')
    elif not all(stats[k] for k in ('peer_moe','peer_gdn','peer_qsa_tiles')):
        raise RuntimeError('incomplete TP2 path')
    return tested


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('output',type=Path)
    p.add_argument('--tp',type=int,choices=(1,2),default=1)
    p.add_argument('--window',action='store_true',help='also time 8K and 128K from scratch')
    p.add_argument('--reference',type=Path,help='compare 128K and prefix with native_parity outputs')
    p.add_argument('--only-window',action='store_true')
    a=p.parse_args()
    if a.reference and not (a.window or a.only_window):
        p.error('reference requires window trials')
    uniform.set(True)
    ordered_qsa.set(True)
    tok=Tokenizer.from_file(a.tokenizer)
    model=Qwen4(a.model,tp=a.tp,transport='peer' if a.tp==2 else 'auto',
                tp_layout='output' if a.tp==2 else 'input')
    model.group.overlap=True
    with a.output.open('x') as f:
        def emit(row):
            row.update(tp=a.tp)
            print(json.dumps(row),file=f,flush=True)
            print(json.dumps({k:v for k,v in row.items() if k not in ('logits','ids')}),flush=True)
        if a.only_window:
            runner=Executor(model,fused=True,graphs=a.tp==1)
            trial(runner,prompt(tok,128,'code'),6)
        else:
            runner=suite(model,tok,emit)
        if not (a.window or a.only_window):
            return
        ids=prompt(tok,131072,'code')
        for n,label in [(8192,'prefix'),(131072,'0')]:
            query=ids[:n]
            for d in model.devices:
                torch.cuda.reset_peak_memory_stats(d)
            result=trial(runner,query,32)
            result.update(kind='window',size=n,input=fingerprint(torch.tensor(query)),
                          peak_bytes=[torch.cuda.max_memory_allocated(d) for d in model.devices])
            if a.reference:
                ref=json.loads(a.reference.with_suffix(f'.{label}.json').read_text())
                if (not ref.get('ordered_qsa') or ref['input']!=result['input'] or
                        ref['size']!=n or ref['tp']!=a.tp or
                        (a.tp==2 and (ref['layout']!='output' or ref['transport']!='peer'))):
                    raise RuntimeError('wrong math path or input')
                result['match']=all(ref[k]==result[k] for k in ('logits','ids','stop'))
            emit(result)
            if not result.get('match',True):
                raise RuntimeError('window mismatch')


if __name__=='__main__':
    main()
