"""Two-slot SSE qualification, including cancellation after the short first token."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep, time_ns
from urllib.request import Request, urlopen
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rcptc_native.chat import render
from tokenizers import Tokenizer


def main():
    p=ArgumentParser()
    p.add_argument('tokenizer')
    p.add_argument('--url',default='http://127.0.0.1:8140/v1')
    p.add_argument('--trace',type=Path,help='server stderr with RCPTC_TRACE_SCHEDULER=1')
    a=p.parse_args()

    def records():
        for line in a.trace.read_text().splitlines():
            if line.startswith('scheduler '):
                yield json.loads(line[10:])

    def after_first_block():
        if not a.trace:
            sleep(.45)
            return None
        deadline=monotonic()+30
        while monotonic()<deadline:
            events=list(records())
            handles=[e['handle'] for e in events if e['event']=='admit' and e['input']==8192]
            if handles:
                handle=handles[-1]
                steps=[item for e in events if e['event']=='step' for item in e['items']
                       if item['handle']==handle]
                if steps and not any(e['event'] in ('cancel','finish') and e['handle']==handle
                                     for e in events):
                    assert len(steps)==1 and steps[0]['position']==512
                    return handle
            sleep(.005)
        raise AssertionError('first prefill event missing')
    tokenizer=Tokenizer.from_file(a.tokenizer)
    suffix='\nWrite a Python function adding two numbers.'
    overhead=len(render(tokenizer,' foo'+suffix))-1

    def open_stream(length):
        content=' foo'*(length-overhead)+suffix
        assert len(render(tokenizer,content))==length
        msg=dict(model='Qwen4-35B-A3B',temperature=0,stream=True,max_tokens=32,
                 messages=[dict(role='user',content=content)])
        req=Request(a.url+'/chat/completions',data=json.dumps(msg).encode(),
                    headers={'Content-Type':'application/json'})
        response=urlopen(req,timeout=120)
        assert b'assistant' in response.readline()
        return response

    def finish(response, on_first=None):
        with response:
            chunks=[]
            stop=None
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                if line.strip()==b'data: [DONE]':
                    assert stop and chunks
                    return ''.join(chunks),stop
                item=json.loads(line[6:])['choices'][0]
                content=item['delta'].get('content')
                if content:
                    if not chunks and on_first:
                        on_first()
                    chunks.append(content)
                if item['finish_reason']:
                    stop=item['finish_reason']
        raise AssertionError('missing terminal chunk')

    oracle={length:finish(open_stream(length)) for length in (128,2048,8192)}
    with ThreadPoolExecutor(2) as pool:
        with open_stream(8192) as long:
            handle=after_first_block()
            t=monotonic()
            timing={}
            def cancel():
                timing['first_short_s']=monotonic()-t
                timing['cancel_wall_us']=time_ns()//1000
                long.close()
                timing['start']=monotonic()
                timing['next']=pool.submit(lambda:finish(open_stream(2048)))
            assert finish(open_stream(128),cancel)==oracle[128]
            assert timing.pop('next').result()==oracle[2048]
            timing['cancel_to_next_completion_s']=monotonic()-timing.pop('start')
            wall_us=timing.pop('cancel_wall_us')
            if a.trace:
                cancelled=[e for e in records() if e['event']=='cancel' and e['handle']==handle]
                assert len(cancelled)==1
                timing['cancel_to_retire_ms']=(cancelled[0]['wall_us']-wall_us)/1000
        stream=open_stream(8192)
        arrival=[]
        active=pool.submit(finish,stream,lambda:arrival.append(monotonic()))
        after_first_block()
        shorts=[]
        for _ in range(3):
            assert finish(open_stream(128),lambda:shorts.append(monotonic()))==oracle[128]
        assert active.result()==oracle[8192]
        assert shorts[0]<arrival[0], 'short request did not receive priority over long prefill'
        print(json.dumps(dict(timing,shorts_before_long=sum(t<arrival[0] for t in shorts),
                              all_match=True)))


if __name__=='__main__':
    main()
