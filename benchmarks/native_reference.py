"""Run an independent, local TP2 reference on the exact native quality fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from tokenizers import Tokenizer
from native_quality import CASES, CODE_CASES, passed, fixture
from run_mtp import request
from serve import server


def generate(url, tokens, limit):
    body = dict(prompt=tokens, model='qwen4', max_tokens=limit, return_token_ids=True,
                temperature=0, seed=0, stream=True, stream_options={'include_usage': True})
    ids, usage, stop, done = [], None, None, False
    with request(url, '/v1/completions', body) as stream:
        for line in stream:
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip()==b'[DONE]':
                done = True
                break
            event = json.loads(line[5:])
            for choice in event['choices']:
                ids += choice.get('token_ids', [])
                stop = choice.get('finish_reason') or stop
            usage = event.get('usage') or usage
    if (not done or not ids or not usage or stop not in ('length', 'stop') or
            usage['completion_tokens']!=len(ids) or usage['prompt_tokens']!=len(tokens)):
        raise RuntimeError('incomplete reference answer or changed token count')
    return ids, stop


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix', type=Path, help='reference build with bin/radiance or bin/rc-engine')
    p.add_argument('model', type=Path)
    p.add_argument('tokenizer')
    p.add_argument('folder', type=Path)
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CODE_CASES))
    p.add_argument('--sizes', nargs='+', type=int, default=[128,8192,131072])
    p.add_argument('--max-new', type=int, default=192)
    args = p.parse_args()
    if args.max_new < 1:
        p.error('max-new must be positive')
    tok = Tokenizer.from_file(args.tokenizer)
    args.folder.mkdir(parents=True)
    with server(args.folder, args.prefix.resolve(), args.model.resolve(), depth=0,
                context=max(8192,max(args.sizes)+max(2048,args.max_new)), wire='exact') as url:
        for n in args.sizes:
            for case in args.cases:
                x = fixture(tok, case, n)
                ids, stop = generate(url, x, args.max_new)
                text = tok.decode(ids)
                row = dict(input=hashlib.sha256(struct.pack(f'<{len(x)}q',*x)).hexdigest(),
                           n=len(x),case=case,ids=ids,stop=stop,text=text,
                           limit=args.max_new,task_pass=passed(case, text))
                with (args.folder/f'{case}-{n}.json').open('x') as f:
                    json.dump(row, f, ensure_ascii=False)
                print(case, len(x), stop, row['task_pass'], flush=True)


if __name__=='__main__':
    main()
