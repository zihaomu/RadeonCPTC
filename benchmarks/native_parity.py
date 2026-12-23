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
from rcptc_native.numerics import uniform, ordered_qsa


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
    p.add_argument('--ordered-qsa',action='store_true')
    p.add_argument('--overlap',action='store_true')
    p.add_argument('--deterministic',action='store_true',help='request deterministic PyTorch operators')
    p.add_argument('--warm-prefix',type=int,default=0,help='measure this prefix before the full prompt')
    args=p.parse_args()
    if args.overlap and args.layout!='output':
        p.error('--overlap requires --tp 2 --layout output')
    if not 0<=args.warm_prefix<args.size:
        p.error('warm prefix must be shorter than the full prompt')
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    if min(args.size,args.limit,args.repeat)<1 or args.size+args.limit>1048576:
        p.error('invalid length or repeat count')
    uniform.set(True)
    ordered_qsa.set(args.ordered_qsa)
    ids=prompt(Tokenizer.from_file(args.tokenizer),args.size,'code')
    m=Qwen4(args.model,tp=args.tp,transport=args.transport,tp_layout=args.layout)
    m.group.overlap=args.overlap
    def save(tokens,label):
        r=run(m,tokens,args.limit)
        r.update(tp=args.tp,layout=args.layout,transport=m.group.path,size=len(tokens),
                 input=fingerprint(torch.tensor(tokens)),overlap=args.overlap,
                 deterministic=args.deterministic,ordered_qsa=args.ordered_qsa)
        print(json.dumps({k:v for k,v in r.items() if k not in ('blocks','logits')}),flush=True)
        with args.output.with_suffix(f'.{label}.json').open('x') as f:
            json.dump(r,f)
    if args.warm_prefix:
        save(ids[:args.warm_prefix],'prefix')
    for i in range(args.repeat):
        save(ids,i)


if __name__=='__main__':
    main()
