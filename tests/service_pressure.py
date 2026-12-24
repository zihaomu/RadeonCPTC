"""Exercise live backpressure on an isolated --queue 1 --slots 1 HTTP instance."""
from argparse import ArgumentParser
import json
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def main():
    p=ArgumentParser()
    p.add_argument('--url',default='http://127.0.0.1:8140/v1')
    args=p.parse_args()
    for _ in range(120):
        try:
            with urlopen(args.url+'/models',timeout=1) as r:
                model=json.load(r)['data'][0]['id']
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError('server not ready')

    def post(prompt,stream=True):
        msg={'model':model,'messages':[{'role':'user','content':prompt}],
             'temperature':0,'max_tokens':32,'stream':stream}
        return urlopen(Request(args.url+'/chat/completions',data=json.dumps(msg).encode(),
                               headers={'Content-Type':'application/json'}),timeout=30)

    with post(' foo'*8192) as first:
        assert b'assistant' in first.readline()
        time.sleep(.3)
        with post(' bar'*4096) as second:
            assert b'assistant' in second.readline()
            try:
                post('overflow').close()
            except HTTPError as exc:
                assert exc.code==429,exc.code
            else:
                raise AssertionError('queue overflow accepted')
    start=time.monotonic()
    for _ in range(50):
        try:
            with post('Reply with one word.',False) as r:
                assert json.load(r)['choices'][0]['finish_reason'] in ('length','stop')
            print('queue full 429, two disconnects, subsequent completion seconds',
                  time.monotonic()-start)
            return
        except HTTPError as exc:
            if exc.code not in (429,503):
                raise
            time.sleep(.1)
    raise RuntimeError('capacity not recovered')


if __name__=='__main__':
    main()
