"""Run two local streaming requests concurrently against the native TP1 executor."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from threading import Thread
import argparse
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.serve import Driver, Scheduler, server
from rcptc_native.executor import Executor
from rcptc_native.model import Qwen4


def check(model,tok):
    runner=Executor(model)
    prompts=[prompt(tok,128,'code'),prompt(tok,96,'city')]
    refs=[runner.generate(p,6,64)[0] for p in prompts]
    sched=Scheduler(runner,rows=128,chunk=64,prefixes=8)
    driver=Driver(sched)
    http=server(driver,0)
    worker=Thread(target=http.serve_forever,daemon=True)
    worker.start()
    def call(i):
        conn=HTTPConnection('127.0.0.1',http.server_port,timeout=120)
        try:
            conn.request('POST','/generate',json.dumps(dict(input_ids=prompts[i],max_new_tokens=6)))
            r=conn.getresponse()
            if r.status!=200:
                raise RuntimeError(r.status)
            rows=[json.loads(line) for line in r.read().splitlines()]
            ids=[v for row in rows for v in row['ids']]
            return dict(equal=ids==refs[i],steps=len(ids),stop=rows[-1]['stop'],reused=rows[0]['reused'])
        finally:
            conn.close()
    try:
        with ThreadPoolExecutor(2) as pool:
            results=list(pool.map(call,[0,1]))
        results.append(call(0))
        print(json.dumps(dict(http=results,live=len(sched.live))),flush=True)
        if not all(r['equal'] for r in results) or results[-1]['reused']!=128 or sched.live:
            raise RuntimeError('native HTTP mismatch')
    finally:
        http.shutdown()
        worker.join()
        http.server_close()
        driver.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    args=p.parse_args()
    check(Qwen4(args.model),Tokenizer.from_file(args.tokenizer))
