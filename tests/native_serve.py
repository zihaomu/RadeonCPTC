"""Test real loopback request framing and cancellation with a deterministic stub."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from threading import Thread
import time
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from rcptc_native.serve import Driver, Scheduler, server


class Scores:
    def argmax(self):
        return self
    def item(self):
        return 77


class Stub:
    def batch(self,work):
        time.sleep(.002)
        return [dict(length=old.get('length',0)+len(t),logits=Scores()) for old,t,_ in work]


class Service(unittest.TestCase):
    def test_http(self):
        sched=Scheduler(Stub(),chunk=4,rows=8,queue=1,capacity=4)
        driver=Driver(sched)
        self.addCleanup(driver.close)
        http=server(driver,0)
        self.addCleanup(http.server_close)
        th=Thread(target=http.serve_forever,daemon=True)
        th.start()
        self.addCleanup(http.shutdown)
        def request(ids):
            c=HTTPConnection('127.0.0.1',http.server_port,timeout=5)
            try:
                c.request('POST','/generate',json.dumps(dict(input_ids=ids,max_new_tokens=5)))
                r=c.getresponse()
                if r.status!=200:
                    return r.status
                rows=[json.loads(line) for line in r.read().splitlines()]
                self.assertEqual(rows[-1]['stop'],'length')
                self.assertEqual([t for row in rows for t in row['ids']],[77]*5)
                return rows[0]['reused']
            finally:
                c.close()
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(request,([1]*8,[2]*6))),[0,0])
        self.assertEqual(request([1]*8),8)
        self.assertEqual(request([-1]),400)
        self.assertEqual(request([True]),400)
        stream=driver.stream('other',[1]*8,99)
        self.assertEqual(next(stream)['reused'],0)
        stream.close()
        self.assertFalse(sched.live)


if __name__=='__main__':
    unittest.main()
