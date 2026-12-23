"""Compare TP2 output rows to TP1, both partials and the protected expert variants."""
import argparse
import json
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.weights import Experts


def metric(ref,alt):
    where=torch.nonzero(ref!=alt)
    return dict(count=len(where),maximum=(ref-alt).abs().max().item(),
                first=where[0].tolist() if len(where) else None)


def check(m,ids):
    original=m.group.reduce
    records=[]
    count=0
    def observe(x,ids,order,ends,shards):
        nonlocal count
        i=count
        count+=1
        candidate=original(x,ids,order,ends,shards)
        if i not in (0,11,36):
            return candidate
        full=Experts(m.source,i,m.devices[0],0,1)
        ref=full(x,ids,order,ends).float()
        halves=[Experts(m.source,i,m.devices[0],r,2) for r in (0,1)]
        split=sum(part(x,ids,order,ends).float() for part in halves)
        expected=metric(ref,candidate)
        legacy=metric(ref,split)
        if legacy['count']:
            legacy['token_offset']=int(order[legacy['first'][0]])//8
        old=candidate.clone()
        for e,(gu,down) in full.protected.items():
            mask=ids.flatten()[order]==e
            z=x[order[mask]//8]
            if not len(z):
                continue
            from rcptc_native.numerics import linear
            gate_up=torch.cat([linear(z,gu.view(2,512,-1)[:,j:j+256].reshape(512,-1).contiguous())
                               .view(-1,2,256) for j in (0,256)],2)
            g,u=gate_up.unbind(1)
            v=torch.nn.functional.silu(g)*u
            old[mask]=torch.cat([linear(v,w) for w in down.chunk(2)],1).float()
        records.append(dict(layer=i,output=expected,input=legacy,protected_sliced=metric(ref,old)))
        return candidate
    try:
        m.group.reduce=observe
        result=m.step({},ids)
    finally:
        m.group.reduce=original
    print(json.dumps(dict(shards=records,first_token=int(result['logits'].argmax()))),flush=True)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    args=p.parse_args()
    uniform.set(True)
    m=Qwen4(args.model,tp=2,tp_layout='output')
    records=check(m,prompt(Tokenizer.from_file(args.tokenizer),131072,'code')[:2048])
    if any(r['output']['count'] for r in records):
        raise RuntimeError('output split failed the sampled Down projection check')
