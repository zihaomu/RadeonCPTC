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


class AttentionProducts(torch.overrides.TorchFunctionMode):
    """Collect operands before either product can affect the next one."""
    def __init__(self):
        super().__init__()
        self.values = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if (func.__name__ in ('matmul', '__matmul__') and len(args)==2 and
                args[0].ndim==4 and args[0].shape[:3]==(64, 2, 8)):
            self.values.append((*args, result))
        return result


@torch.inference_mode()
def head_probe(x, w, state):
    # Freeze each matmul's input, including the pre-softmax mask's effect on
    # probabilities. Exercise the last-tile and paired-tile C++ layouts.
    with AttentionProducts() as products:
        attn.attention(x[:128], w, dict(state), 2048, attn.signs(x.device), 'i4r')
    if len(products.values)!=4:
        raise RuntimeError('expected QK and PV for two adjacent sparse tiles')
    for i, label in enumerate(('qk', 'pv')):
        first, second = products.values[i::2]
        if first[0].shape[-1]!=(2051 if i else 256):
            raise RuntimeError('unexpected attention width')
        ref = torch.cat([first[2], second[2]])
        shards = {k: [] for k in ('split', 'tail', 'paired')}
        for h in (0, 1):
            left = torch.cat([t[0][:,h:h+1] for t in (first, second)])
            right = torch.cat([t[1][:,h:h+1] for t in (first, second)])
            # Recreate a one-head gather with interleaved K and V planes.
            buffer = right.new_empty((128, 1, 2051, 2, 256))
            plane = buffer[:,:,:,i,:]
            rhs = plane if i else plane.transpose(-1,-2)
            rhs.copy_(right)
            a, b = left[:64], rhs[:64]
            shards['split'].append(a @ b)
            qa = a.expand(-1,2,-1,-1).contiguous()
            kb = b.expand(-1,2,-1,-1).contiguous()
            shards['tail'].append((qa @ kb)[:,:1])
            qa = left.view(64,2,*left.shape[-2:])
            kb = rhs.contiguous().view(64,2,*rhs.shape[-2:])
            shards['paired'].append((qa @ kb).reshape(128,1,8,-1))
        differences = {k: int((torch.cat(v,1)!=ref[:len(v[0])]).sum()) for k,v in shards.items()}
        print(json.dumps(dict(product=label, different_bf16=differences)), flush=True)
        if differences['tail'] or differences['paired']:
            raise RuntimeError('per-rank GEMM layout changed the product')


@torch.inference_mode()
def probe(x,w,state):
    if x.shape!=(2048,2048) or len(state['tail']):
        raise ValueError('expected second complete 2K block')
    head_probe(x,w,state)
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
