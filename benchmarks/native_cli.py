"""Validate a separate C++ RAD loader and generator against the TP1 eager oracle."""
import argparse
import json
import subprocess
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('model')
    parser.add_argument('tokenizer')
    args=parser.parse_args()
    uniform.set(True)
    tok=Tokenizer.from_file(args.tokenizer)
    cases=[('code',128),('city',96),('code',2112),('code',128)]
    inputs=[prompt(tok,n,task) for task,n in cases]
    requests=''.join(' '.join(map(str,ids))+'\n' for ids in inputs)
    # The binary runs first and exits to release its own model and device context.
    proc=subprocess.run([args.binary,args.model,'8','2048'],input=requests,
                        text=True,stdout=subprocess.PIPE,check=True)
    rows=[json.loads(line) for line in proc.stdout.splitlines()]
    if len(rows)!=len(cases):
        raise RuntimeError('unexpected response count')
    print(json.dumps({'cli':rows}),flush=True)
    model=Qwen4(args.model)
    failures=[]
    for i,(ids,row) in enumerate(zip(inputs,rows,strict=True)):
        frame=Frame('test',(),{})
        for start in range(0,len(ids),2048):
            frame=frame.append(model,ids[start:start+2048],logits=start+2048>=len(ids))
        expected=[]
        for _ in range(8):
            frame=frame.next(model)
            expected.append(frame.pending)
            if frame.stop:
                break
        stop=frame.stop or 'length'
        equal=row==dict(input_tokens=len(ids),ids=expected,stop=stop)
        print(json.dumps(dict(case=cases[i],expected=expected,stop=stop,equal=equal)),flush=True)
        if not equal:
            failures.append(i)
    if failures or rows[0]!=rows[-1]:
        raise RuntimeError(f'standalone CLI mismatch at {failures}')


if __name__=='__main__':
    main()
