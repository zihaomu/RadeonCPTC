"""Teacher-forced single-card KV comparison. The weight recipe stays fixed."""
import argparse
import json
import time
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4, EOS
from rcptc_native.tiers import physical
from rcptc_native.snapshot import Frame


def trial(m, ids, codec, limit, forced=None):
    m.kv = codec
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    frame = Frame('kv', (), {})
    for pos in range(0, len(ids), 2048):
        frame = frame.append(m, ids[pos:pos+2048], logits=pos+2048>=len(ids))
    prefill = time.monotonic()-start
    retained = physical([frame])
    logits, choices = [], []
    for i in range(limit):
        y = frame.state['logits']
        logits.append(y)
        choices.append(y.argmax().item())
        token = forced[i] if forced is not None else choices[-1]
        if token in EOS or i+1==limit:
            break
        frame = frame.append(m, [token])
    return (dict(codec=codec, top1=choices, retained_bytes=retained, prefill_s=prefill,
                 peak_bytes=torch.cuda.max_memory_allocated()), torch.stack(logits).log_softmax(1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('--size', type=int, default=8192)
    args = p.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    m = Qwen4(args.model)
    for task in ('city', 'code'):
        seq = prompt(tok, args.size, task)
        ref, a = trial(m, seq, 'bf16', 16)
        quant, b = trial(m, seq, 'i4r', len(a), ref['top1'])
        agree = [x==y for x, y in zip(ref['top1'], quant['top1'], strict=True)]
        print(json.dumps(dict(task=task, size=len(seq), positions=len(agree), matches=sum(agree),
                              mean_kl=(a.exp()*(a-b)).sum(1).mean().item(),
                              reference=ref, forced=quant)), flush=True)


if __name__=='__main__':
    main()
