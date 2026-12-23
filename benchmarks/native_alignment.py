"""Compare short MTP verifier blocks with canonical one-token steps, layer by layer."""
import argparse
import json
import torch
from tokenizers import Tokenizer
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame


def trace(log):
    def collect(i, h, y):
        log.append((h.clone(), y.clone()))
    return collect


def first_difference(single, pair, position):
    for layer, ((h, y), (k, z)) in enumerate(zip(single, pair, strict=True)):
        if not torch.equal(h[0], k[position]) or not torch.equal(y[0], z[position]):
            return dict(layer=layer, hidden=(h[0]!=k[position]).sum().item(),
                        moe=(y[0]!=z[position]).sum().item())
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    args = p.parse_args()
    uniform.set(True)
    model = Qwen4(args.model)
    tok = Tokenizer.from_file(args.tokenizer)
    prompt = '<|im_start|>user\nList four prime numbers.<|im_end|>\n<|im_start|>assistant\n'
    ids = tok.encode(prompt, add_special_tokens=False).ids
    frame = Frame('trace', (), {}).append(model, ids).next(model)
    for pos in range(11):
        if pos in (3, 4, 7, 8, 9, 10):
            a, b, c = [], [], []
            first = model.step(frame.state, [frame.pending], trace=trace(a))
            token = first['logits'].argmax().item()
            second = model.step(first, [token], trace=trace(b))
            pair = model.step(frame.state, [frame.pending, token], logits='all', trace=trace(c))
            err = (second['logits']-pair['logits']).abs().max().item()
            mismatch = [first_difference(a, c, 0), first_difference(b, c, 1)]
            print(json.dumps(dict(pos=pos, mismatch=mismatch, max_logit_delta=err)), flush=True)
            if any(mismatch) or err or pair['verify']!=[token, second['logits'].argmax().item()]:
                raise RuntimeError('short verifier changed the trunk')
        frame = frame.next(model)


if __name__=='__main__':
    main()
