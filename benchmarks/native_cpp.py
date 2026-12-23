"""Compare the direct C++ loop to the same resident Qwen4 eager weights."""
import argparse
import json
import time
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4
from rcptc_native.executor import Executor
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('--sizes',type=int,nargs='+',default=[128, 2112])
    p.add_argument('--limit',type=int,default=8)
    p.add_argument('--chunk',type=int,default=2048)
    a=p.parse_args()
    uniform.set(True)
    tok=Tokenizer.from_file(a.tokenizer)
    model=Qwen4(a.model)
    runner=Executor(model)
    for size in a.sizes:
        ids=prompt(tok,size,'code')
        start=time.monotonic()
        frame=Frame('cpp',(),{})
        for i in range(0,len(ids),a.chunk):
            frame=frame.append(model,ids[i:i+a.chunk],logits=i+a.chunk>=len(ids))
        expected=[]
        for _ in range(a.limit):
            frame=frame.next(model)
            expected.append(frame.pending)
            if frame.stop:
                break
        mid=time.monotonic()
        output, logits=runner.generate(ids,a.limit,a.chunk)
        model.sync()
        end=time.monotonic()
        diff=(frame.state['logits']-logits).abs().max().item()
        print(json.dumps(dict(size=size,rows=len(output),equal=expected==output,max_logits=diff,
                              reference_s=mid-start,cpp_s=end-mid)),flush=True)
        if expected!=output or diff:
            raise RuntimeError('native generation mismatch')


if __name__=='__main__':
    main()
