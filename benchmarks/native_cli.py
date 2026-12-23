"""Validate a separate C++ RAD loader and generator against the TP1 eager oracle."""
import argparse
import json
from pathlib import Path
import subprocess
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform, ordered_qsa, bf16_index
from rcptc_native.snapshot import Frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('model')
    parser.add_argument('tokenizer')
    parser.add_argument('--mode',choices=('legacy','combined','tp2','fused'),default='legacy')
    parser.add_argument('--prefix',type=Path,help='repeat the 8K prefix with 32 outputs against native_parity')
    parser.add_argument('--attention-graphs',action='store_true')
    parser.add_argument('--bf16-index',action='store_true')
    parser.add_argument('--coalesce',action='store_true')
    args=parser.parse_args()
    if args.coalesce and args.mode!='tp2':
        parser.error('coalescing requires TP2')
    if args.attention_graphs and args.mode=='legacy':
        parser.error('graph validation needs stats')
    if args.bf16_index and (args.mode=='legacy' or args.prefix):
        parser.error('BF16 index needs a matching ordered reference')
    bf16_index.set(args.bf16_index)
    ordered_qsa.set(args.mode!='legacy')
    flags=[] if args.mode=='legacy' else ['--ordered-qsa','--fused','--stats']
    if args.mode in ('combined','tp2'):
        flags.append('--tp2' if args.mode=='tp2' else '--moe-graphs')
    if args.bf16_index:
        flags.append('--bf16-index')
    if args.attention_graphs:
        flags.append('--attention-graphs')
    if args.coalesce:
        flags.append('--coalesce')
    uniform.set(True)
    tok=Tokenizer.from_file(args.tokenizer)
    cases=[('code',128),('city',96),('code',2112),('code',128)]
    if args.prefix:
        import torch
        from native_parity import fingerprint
        ref=json.loads(args.prefix.read_text())
        query=prompt(tok,131072,'code')[:8192]
        if (not flags or not ref.get('ordered_qsa') or ref['input']!=fingerprint(torch.tensor(query))
                or len(ref['ids'])!=32):
            parser.error('expected ordered 8K prefix and 32 outputs')
        cases=[('prefix',8192)]*3
        inputs=[query]*len(cases)
    else:
        inputs=[prompt(tok,n,task) for task,n in cases]
    requests=''.join(' '.join(map(str,ids))+'\n' for ids in inputs)
    # The binary runs first and exits to release its own model and device context.
    proc=subprocess.run([args.binary,args.model,'32' if args.prefix else '8','2048',*flags],input=requests,
                        text=True,stdout=subprocess.PIPE,check=True)
    rows=[json.loads(line) for line in proc.stdout.splitlines()]
    if len(rows)!=len(cases):
        raise RuntimeError('unexpected response count')
    print(json.dumps({'cli':rows}),flush=True)
    if args.mode=='combined' and (rows[-1]['graphs']!=35 or rows[-1]['replays']<=rows[0]['replays']):
        raise RuntimeError('no graph reuse')
    if args.attention_graphs:
        for kind,count in [('qsa',10),('gdn',30)]:
            if rows[-1][kind+'_graphs']!=count or (count and
                    rows[-1][kind+'_replays']<=rows[0][kind+'_replays']):
                raise RuntimeError(f'incomplete {kind} replay')
    if args.mode=='tp2' and not all(rows[-1][k]>rows[0][k] for k in (
            'peer_qsa_tiles','peer_gdn','peer_moe')):
        raise RuntimeError('incomplete TP2 execution')
    if args.prefix:
        for row in rows:
            if row['input_tokens']!=8192 or any(row[k]!=ref[k] for k in ('ids','stop')):
                raise RuntimeError('prefix mismatch with eager')
            if args.mode=='tp2' and not row['paired_qsa_tiles']:
                raise RuntimeError('did not exercise paired sparse tiles')
        print(json.dumps(dict(equal=True,requests=len(rows),mode=args.mode)),flush=True)
        return
    if flags:
        rows=[{k:r[k] for k in ('input_tokens','ids','stop')} for r in rows]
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
