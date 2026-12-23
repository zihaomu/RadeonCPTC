"""Two fresh prefills on one model. Capture layer digests per 2K input chunk."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import atomic


def digest(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def replay(model, ids):
    state = {}
    chunks = []
    for start in range(0, len(ids), 2048):
        layers = []
        def trace(layer, hidden, moe):
            layers.append([digest(hidden), digest(moe)])
        state = model.step(state, ids[start:start+2048], trace=trace)
        chunks.append(dict(start=start, layers=layers, logits=digest(state['logits'])))
    return chunks


def difference(left, right):
    mismatches = []
    for a, b in zip(left, right, strict=True):
        if a['start']!=b['start']:
            raise ValueError('different chunk boundaries')
        first = next((i for i,(x,y) in enumerate(zip(a['layers'], b['layers'], strict=True))
                      if x!=y), None)
        if first is not None or a['logits']!=b['logits']:
            mismatches.append(dict(start=a['start'], first_layer=first,
                                   logits_equal=a['logits']==b['logits']))
    return mismatches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('output', type=Path)
    p.add_argument('--uniform', action='store_true')
    p.add_argument('--blocks', type=int, default=5)
    args = p.parse_args()
    if not 0<args.blocks<=64:
        p.error('choose 1 to 64 chunks')
    uniform.set(args.uniform)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    ids = prompt(tokenizer, 131072, 'code')[:args.blocks*2048]
    model = Qwen4(args.model)
    runs = [replay(model, ids) for _ in range(2)]
    data = dict(uniform=args.uniform, input=hashlib.sha256(str(ids).encode()).hexdigest(),
                runs=runs, differences=difference(*runs))
    atomic(args.output, json.dumps(data).encode())
    print(json.dumps(data['differences']))


if __name__=='__main__':
    main()
