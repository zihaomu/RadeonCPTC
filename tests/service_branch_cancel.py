"""Cancel one of two HTTP forks after both borrowed the same device pages."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
from time import monotonic, sleep


def main():
    p=ArgumentParser()
    p.add_argument('ids',type=Path,help='a prompt aligned to --chunk, at least 512 IDs')
    p.add_argument('trace',type=Path,help='fresh server stderr with RCPTC_TRACE_SCHEDULER=1')
    p.add_argument('--host',default='127.0.0.1:8140')
    args=p.parse_args()
    ids=list(map(int,args.ids.read_text().split()))
    assert len(ids)>=512 and len(ids)%512==0

    def send(item):
        conn=HTTPConnection(args.host,timeout=120)
        conn.request('POST','/rcptc/session',body=json.dumps(item),
                     headers={'Content-Type':'application/json'})
        return conn

    def fetch(item):
        conn=send(item)
        try:
            response=conn.getresponse()
            body=json.load(response)
            assert response.status==200, body
            return body
        finally:
            conn.close()

    def wait(predicate):
        deadline=monotonic()+60
        with args.trace.open() as log:
            while monotonic()<deadline:
                pos=log.tell()
                line=log.readline()
                if not line.endswith('\n'):
                    log.seek(pos)
                    sleep(.005)
                    continue
                if line.startswith('scheduler '):
                    event=json.loads(line[10:])
                    if predicate(event):
                        return event
        raise AssertionError('missing scheduler event')

    wait_ready=monotonic()+120
    while True:
        conn=HTTPConnection(args.host,timeout=2)
        try:
            conn.request('GET','/v1/models')
            assert conn.getresponse().status==200
            break
        except OSError:
            if monotonic()>wait_ready:
                raise
            sleep(.5)
        finally:
            conn.close()

    assert fetch(dict(ids=ids,max_new=1,save='parent'))['written_bytes']
    first=send({'from':'parent','fork':[100],'max_new':128,'save':'cancelled'})
    try:
        active=wait(lambda e:e['event']=='admit' and e['restored']==len(ids))
        other={'from':'parent','fork':[200],'max_new':8}
        with ThreadPoolExecutor(1) as pool:
            answer=pool.submit(fetch,other)
            sibling=wait(lambda e:e['event']=='admit' and e['shared_pages']==len(ids)//256)
            first.close()
            cancel=wait(lambda e:e['event']=='cancel' and e['handle']==active['handle'])
            assert cancel['position']<len(ids)+128
            kept=answer.result()
    finally:
        first.close()
    assert kept['outputs']==fetch(dict(ids=ids+[200],max_new=8))['outputs']
    assert kept['outputs']==fetch(other)['outputs']
    # The abandoned child never published under this name. It can be used again.
    retry=fetch(dict(other,save='cancelled'))
    assert retry['written_bytes'] and retry['outputs']==kept['outputs']
    print(json.dumps(dict(shared_pages=sibling['shared_pages'],cancelled_at=cancel['position'],
                          sibling_matches=True,rollback=True,reused_name=True)))


if __name__=='__main__':
    main()
