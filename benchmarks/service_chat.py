"""Check visible SSE text against the installed Direct CLI for exact-length Qwen4 chats."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep
from urllib.request import Request, urlopen

from native_quality import fixture, passed
from rcptc_native.chat import render
from tokenizers import Tokenizer


def prompt(tok, length):
    # Convert a token fixture into canonical text, then re-encode it as an HTTP client would.
    raw = fixture(tok, 'equal', length)
    prefix = tok.encode('<|im_start|>user\n', add_special_tokens=False).ids
    assert raw[:len(prefix)] == prefix
    content = tok.decode(raw[len(prefix):raw.index(248046)], skip_special_tokens=False)
    for _ in range(4):
        ids = render(tok, content)
        missing = length - len(ids)
        if not missing:
            return content, ids
        if missing < 0:
            raise ValueError('canonical prompt longer than requested')
        start, last = content.rsplit('\n',1)
        content = start + ' foo'*missing + '\n' + last
    raise ValueError('could not create an exact-length chat')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('prefix',type=Path,help='relocatable installation directory')
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('--port',type=int,default=8140)
    p.add_argument('--tp', type=int, choices=(1, 2), default=1)
    p.add_argument('--mtp', type=int, choices=range(4), default=0,
                   help='server draft depth, compared with the same TP CLI running greedy')
    args = p.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    prompts = [prompt(tok,n) for n in (128,8192,131072)]
    flags = ['--tp', str(args.tp), '--bf16-index', '--context', '133120',
             '--chunk', '512', '--max-new', '192']
    if args.tp == 1:
        flags.append('--graph')
    data = ''.join(' '.join(map(str,ids))+'\n' for _,ids in prompts)
    binary = args.prefix/'bin'
    baseline = subprocess.run([binary/'rcptc-direct',args.model,*flags],input=data,text=True,
                              stdout=subprocess.PIPE,check=True)
    cases = [json.loads(r) for r in baseline.stdout.splitlines()]
    assert len(cases)==len(prompts)
    addr = f'127.0.0.1:{args.port}'
    server = subprocess.Popen([binary/'rcptc-service','--model',args.model,'--tokenizer',
                               args.tokenizer,'--listen',addr,'--mtp',str(args.mtp),*flags])
    url = 'http://'+addr+'/v1'
    results = []
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError('server failed to start')
            try:
                with urlopen(url+'/models',timeout=2) as reply:
                    model = json.load(reply)['data'][0]['id']
                break
            except OSError:
                sleep(1)
        else:
            raise TimeoutError('server not ready')

        for (text,ids),row in zip(prompts,cases):
            oracle = tok.decode(row['ids'],skip_special_tokens=True)
            assert row['input_tokens']==len(ids)
            body = dict(model=model,stream=True,temperature=0,max_tokens=192,
                        messages=[dict(role='user',content=text)])
            req = Request(url+'/chat/completions',data=json.dumps(body).encode(),
                          headers={'Content-Type':'application/json'})
            start = monotonic()
            chunks = []
            first = stop = done = None
            with urlopen(req,timeout=360) as reply:
                for line in reply:
                    if not line.startswith(b'data: '):
                        continue
                    if line.strip()==b'data: [DONE]':
                        done = monotonic()
                        break
                    choice = json.loads(line[6:])['choices'][0]
                    if choice['delta'].get('content'):
                        if first is None:
                            first = monotonic()
                        chunks.append(choice['delta']['content'])
                    if choice['finish_reason']:
                        stop = choice['finish_reason']
            assert first and done and ''.join(chunks)==oracle
            assert stop==('stop' if row['stop']=='eos' else 'length')
            results.append(dict(tp=args.tp, server_mtp=args.mtp, cli_mtp=0,
                text_sha256=hashlib.sha256(oracle.encode()).hexdigest(),
                input_tokens=len(ids),input_sha256=hashlib.sha256(
                json.dumps(ids).encode()).hexdigest(),cli_output_tokens=len(row['ids']),
                cli_prefill_us=row['prefill_us'],cli_decode_us=row['decode_us'],
                first_content_s=first-start,done_s=done-start,content_events=len(chunks),
                text_and_stop_match=True,finish_reason=stop,addition_ast=passed('equal',oracle)))
    finally:
        server.terminate()
        server.wait(timeout=180)
    assert server.returncode==0
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
