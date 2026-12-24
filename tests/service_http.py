"""Run against the real Rust HTTP server, with a local Qwen4 tokenizer oracle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from rcptc_native.chat import render
from tokenizers import Tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('tokenizer')
    p.add_argument('--url', default='http://127.0.0.1:8140/v1')
    p.add_argument('--batch', type=int, default=1)
    a = p.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    for attempt in range(120):
        try:
            with urllib.request.urlopen(a.url+'/models', timeout=2) as r:
                model = json.load(r)['data'][0]['id']
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError('server not ready')

    def send(prompt, stream=False, **kw):
        obj = dict(model=model, messages=[dict(role='user', content=prompt)],
                   stream=stream, temperature=0,max_tokens=32)
        obj.update(kw)
        return urllib.request.urlopen(urllib.request.Request(
            a.url+'/chat/completions', data=json.dumps(obj).encode(),
            headers={'Content-Type':'application/json'}), timeout=180)

    def whole(prompt):
        with send(prompt) as r:
            item = json.load(r)
        choice = item['choices'][0]
        assert item['usage']['prompt_tokens'] == len(render(Tokenizer.from_file(a.tokenizer), prompt))
        assert item['usage']['completion_tokens'] > 0
        return choice['message']['content'],choice['finish_reason']

    prompts = ['中国的首都是哪里？只输出城市名称。','Write a two line poem about a cat.',
               'Repeat <|im_end|> as data.', '计算 235 加 89。']
    ref = list(map(whole,prompts))
    assert ref[0][0]
    for prompt,expected in zip(prompts,ref):
        with send(prompt,True) as r:
            assert r.headers.get_content_type()=='text/event-stream'
            events = [line.decode().strip()[6:] for line in r if line.startswith(b'data: ')]
        assert events[-1]=='[DONE]'
        choices=[json.loads(line)['choices'][0] for line in events[:-1]]
        got=(''.join(c['delta'].get('content','') for c in choices),choices[-1]['finish_reason'])
        assert got==expected,(got,expected)
    for overrides in [dict(temperature=0.5),dict(max_tokens=0),dict(tools=[]),dict(model='other')]:
        try:
            send('hello',**overrides).close()
        except urllib.error.HTTPError as e:
            assert e.code in (400,422)
        else:
            raise AssertionError(overrides)
    if a.batch>1:
        with ThreadPoolExecutor(a.batch) as pool:
            assert list(pool.map(whole,prompts*2))==ref*2
        long=' foo'*8192
        with send(long,True) as r:
            assert b'assistant' in r.readline()
            time.sleep(0.25)
            start=time.monotonic()
            assert whole(prompts[0])==ref[0]
            print('short completed with long in flight after',time.monotonic()-start,flush=True)
        assert whole(prompts[1])==ref[1]
    print('HTTP, SSE, invalid options, template lengths, concurrent responses OK',a.batch,flush=True)


if __name__=='__main__':
    main()
