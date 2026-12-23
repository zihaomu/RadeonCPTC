"""Inspect one real QSA layer at the first sparse boundary under layout changes."""
import argparse
import json
import torch
from tokenizers import Tokenizer
from native_parity import fingerprint, prompt
from rcptc_native import attention as attn
from rcptc_native import model
from rcptc_native.numerics import uniform


def capture(m,ids):
    # Stop before the first sparse QSA. The layer input and the prior keys
    # are sufficient to reproduce the selection without the rest of the trunk.
    first=m.step({},ids[:2048])
    found=[]
    class Captured(Exception):
        pass
    original=model.attention
    def take(x,w,state,*args):
        found.append((x,w,state))
        raise Captured()
    try:
        model.attention=take
        m.step(first,ids[2048:4096])
    except Captured:
        return found[0]
    finally:
        model.attention=original
    raise RuntimeError('missing QSA')


@torch.inference_mode()
def probe(x,w,state):
    if x.shape!=(2048,2048) or len(state['tail']):
        raise ValueError('expected second complete 2K block')
    pos=torch.arange(2048,4096,device=x.device)
    qk=attn.linear(x,w['qsa_qk']).view(2048,5,128)
    q=attn.rope(attn.norm(qk[:,:4],w['qsa_q_norm']),pos)
    pooled=qk[:,4].reshape(-1,4,128).float().mean(1).bfloat16()
    k=attn.rope(attn.norm(pooled[:,None],w['qsa_k_norm']),pos[::4]).squeeze(1)
    keys=torch.cat((*state['keys'],k.bfloat16()))
    print(json.dumps(dict(input=fingerprint(x),query=fingerprint(q),keys=fingerprint(keys))),flush=True)
    def offset(t,shift):
        buf=t.new_empty(t.numel()+shift)[shift:].view_as(t)
        buf.copy_(t)
        return buf
    for path in ('matmul','ordered'):
        baseline=None
        for shift in (0,1,2,3,4,8,16,32,64,0):
            query,bank=offset(q,shift),offset(keys,shift)
            scores=[]
            for start in range(0,2048,64):
                start_pos=2048+start
                part=query[start:start+64]
                groups=(start_pos+64)//4
                if path=='ordered':
                    s=attn.index_scores(part,bank[:groups],start_pos)
                else:
                    right=offset(bank[:groups].float(),shift)
                    s=(part@right.T).relu().sum(1)
                    limit=(pos[start:start+64,None]+1)//4
                    s.masked_fill_(torch.arange(groups,device=x.device)[None,:]>=limit,-torch.inf)
                scores.append(torch.nn.functional.pad(s,(0,1024-groups),value=-torch.inf))
            scores=torch.cat(scores)
            top=scores.argsort(dim=1,descending=True,stable=True)[:,:512]
            if baseline is None:
                baseline=scores,top
            nscore=int((baseline[0]!=scores).sum())
            nrank=int((baseline[1]!=top).sum())
            changed_sets=int((baseline[1].sort(1).values!=top.sort(1).values).any(1).sum())
            print(json.dumps(dict(path=path,offset=shift,different_scores=nscore,
                             changed_ranks=nrank,changed_sets=changed_sets,
                             score=fingerprint(scores),selected=fingerprint(top))),flush=True)
            if path=='ordered' and (nscore or nrank):
                raise RuntimeError('layout changed ordered QSA selection')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    args=p.parse_args()
    uniform.set(True)
    m=model.Qwen4(args.model)
    probe(*capture(m,prompt(Tokenizer.from_file(args.tokenizer),131072,'code')))
