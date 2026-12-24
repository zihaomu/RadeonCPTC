"""Closed-loop SSE load and parity probes. Intervals measure messages, not model steps."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import time
import urllib.request


def measure(base, prompt):
    body = dict(model="Qwen4-35B-A3B",stream=True,temperature=0,max_tokens=24,
                messages=[dict(role="user",content=prompt)])
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type":"application/json"})
    start = time.monotonic()
    stamps = []
    text = ""
    stop = None
    complete = False
    with urllib.request.urlopen(request,timeout=180) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            if line.strip() == b'data: [DONE]':
                complete = True
                break
            item = json.loads(line[6:])['choices'][0]
            content = item['delta'].get('content')
            if content:
                stamps.append(time.monotonic())
                text += content
            if item['finish_reason']:
                stop = item['finish_reason']
    assert stamps and complete and stop in ('stop','length')
    return dict(output=sha256(text.encode()).hexdigest(),stop=stop,
                first_ms=1000*(stamps[0]-start),total_ms=1000*(time.monotonic()-start),
                gaps_ms=[1000*(b-a) for a,b in zip(stamps,stamps[1:])])


def stats(values):
    v = sorted(values)
    return dict(n=len(v),**{f'p{p}':v[math.ceil(p*len(v)/100)-1] if v else None for p in (50,95,99)})


def main():
    ap=ArgumentParser()
    ap.add_argument('--url',default='http://127.0.0.1:8140')
    ap.add_argument('--repeat',type=int,default=4)
    args=ap.parse_args()
    assert args.repeat>0
    prompts=[' foo'*n+'\nWrite a short Python function to add two numbers.' for n in (0,128,512,2048)]
    one=lambda prompt:measure(args.url,prompt)
    oracle=list(map(one,prompts))
    for concurrency in [1,2,4]:
        start=time.monotonic()
        with ThreadPoolExecutor(concurrency) as pool:
            rows=list(pool.map(one,prompts*args.repeat))
        seconds=time.monotonic()-start
        for actual,expected in zip(rows,oracle*args.repeat):
            assert (actual['output'],actual['stop'])==(expected['output'],expected['stop'])
        print(json.dumps(dict(concurrency=concurrency,requests=len(rows),
            requests_per_s=len(rows)/seconds,first_ms=stats(r['first_ms'] for r in rows),
            gap_ms=stats(g for r in rows for g in r['gaps_ms']),
            total_ms=stats(r['total_ms'] for r in rows),rows=rows)),flush=True)


if __name__=='__main__':
    main()
