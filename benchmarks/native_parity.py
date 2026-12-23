"""Trace full-length code prompt per layer with compact signatures and greedy IDs."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4, EOS
from rcptc_native.numerics import uniform


def fingerprint(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def run(m, tokens, limit):
    state, blocks = {}, []
    tic = time.monotonic()
    for start in range(0, len(tokens), 2048):
        records = []
        def trace(layer, hidden, y):
            # Record all rows, transferring compact signatures at the end of each chunk.
            fields = []
            for t in (hidden, y):
                v = t.reshape(len(t), -1).float()
                fields.extend((v.sum(1), v.square().sum(1)))
            records.append(torch.stack(fields))
        state = m.step(state, tokens[start:start+2048], trace=trace)
        summary = torch.stack(records).cpu()
        blocks.append([fingerprint(s) for s in summary])
        if len(blocks)%8==0:
            print('blocks',len(blocks),round(time.monotonic()-tic,2),flush=True)
    ids, logits = [], []
    for i in range(limit):
        if i:
            state=m.step(state,[ids[-1]])
        ids.append(int(state['logits'].argmax()))
        logits.append(fingerprint(state['logits']))
        if ids[-1] in EOS:
            break
    return dict(blocks=blocks, ids=ids, logits=logits, stop='eos' if ids[-1] in EOS else 'length',
                instrumented_s=time.monotonic()-tic)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('output',type=Path)
    p.add_argument('--size',type=int,default=131072)
    p.add_argument('--tp',type=int,choices=(1,2),default=1)
    p.add_argument('--layout',choices=('input','output'),default='input')
    p.add_argument('--transport',choices=('peer','host','auto'),default='auto')
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--limit',type=int,default=32)
    args=p.parse_args()
    if min(args.size,args.limit,args.repeat)<1 or args.size+args.limit>1048576:
        p.error('invalid length or repeat count')
    uniform.set(True)
    ids=prompt(Tokenizer.from_file(args.tokenizer),args.size,'code')
    m=Qwen4(args.model,tp=args.tp,transport=args.transport,tp_layout=args.layout)
    for i in range(args.repeat):
        r=run(m,ids,args.limit)
        r.update(tp=args.tp,layout=args.layout,transport=m.group.path,size=len(ids),input=fingerprint(torch.tensor(ids)))
        print(json.dumps({k:v for k,v in r.items() if k not in ('blocks','logits')}),flush=True)
        with args.output.with_suffix(f'.{i}.json').open('x') as f:
            json.dump(r,f)


if __name__=='__main__':
    main()
