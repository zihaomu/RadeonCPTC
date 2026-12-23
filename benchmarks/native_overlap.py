"""TP2 order-only experiment. No per-operator events on the timed path."""
import argparse
import json
import torch
from tokenizers import Tokenizer
from native_session import prompt
from native_accel import measure
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('tokenizer')
    parser.add_argument('--sizes',nargs='+',type=int,default=[512,2048])
    parser.add_argument('--steps',type=int,default=8)
    a=parser.parse_args()
    uniform.set(True)
    m=Qwen4(a.model,tp=2,transport='peer',tp_layout='output')
    tok=Tokenizer.from_file(a.tokenizer)
    for size in a.sizes:
        ids=prompt(tok,size,'code')
        m.group.overlap=False
        _,tokens,control=measure(m,ids,a.steps)
        for flag in (False,False,True,True,False):
            m.group.overlap=flag
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.reset_peak_memory_stats(1)
            result,output,values=measure(m,ids,a.steps)
            equal=output==tokens and torch.equal(values,control)
            print(json.dumps(dict(size=size,overlap=flag,**result,equal=equal,
                        peak_bytes=[torch.cuda.max_memory_allocated(i) for i in range(2)])),flush=True)
            if not equal:
                raise RuntimeError('order change altered target logits')


if __name__=='__main__':
    main()
