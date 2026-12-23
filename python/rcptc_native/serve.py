"""Local single-user streaming service for the independent TP1 C++ executor."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Thread
from time import sleep
from .scheduler import Scheduler


class Driver:
    def __init__(self,scheduler):
        self.scheduler=scheduler
        self.stop=Event()
        self.ready=Event()
        self.failure=None
        self.worker=Thread(target=self._drive,name='rcptc-driver',daemon=True)
        self.worker.start()

    def _drive(self):
        try:
            while not self.stop.is_set():
                if not self.scheduler.tick():
                    self.ready.wait(.02)
                    self.ready.clear()
        except Exception as error:
            self.failure=error
            self.stop.set()

    def stream(self,scope,tokens,limit):
        if self.stop.is_set():
            raise RuntimeError('driver stopped') from self.failure
        ref=self.scheduler.submit(scope,tokens,limit)
        self.ready.set()
        terminal=False
        try:
            while not self.stop.is_set():
                ids,reason,reused=self.scheduler.drain(ref)
                if ids or reason:
                    terminal=bool(reason)
                    self.ready.set()
                    yield dict(ids=ids,stop=reason,reused=reused)
                    if terminal:
                        return
                else:
                    sleep(.002)
            raise RuntimeError('driver stopped') from self.failure
        finally:
            if not terminal:
                self.scheduler.cancel(ref)
                self.scheduler.drain(ref)
                self.ready.set()

    def close(self):
        self.stop.set()
        self.ready.set()
        self.worker.join()


def server(driver,port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path!='/generate':
                return self.send_error(404)
            self.connection.settimeout(30)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8<<20 or self.headers.get('Transfer-Encoding'):
                    return self.send_error(413)
                obj=json.loads(self.rfile.read(size))
                tokens=obj['input_ids']
                limit=obj.get('max_new_tokens',32)
                if (type(limit)!=int or not isinstance(tokens,list) or not tokens or
                        any(type(t)!=int or not 0<=t<248320 for t in tokens)):
                    raise ValueError('bad token request')
                stream=driver.stream('local',tokens,limit)
                first=next(stream)
            except (TypeError,KeyError,ValueError,RecursionError):
                return self.send_error(400)
            except BufferError:
                return self.send_error(429)
            except RuntimeError:
                return self.send_error(503)
            try:
                self.send_response(200)
                self.send_header('Content-Type','application/x-ndjson')
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                def write(row):
                    self.wfile.write((json.dumps(row)+'\n').encode())
                    self.wfile.flush()
                write(first)
                for row in stream:
                    write(row)
            except (ConnectionError,TimeoutError):
                pass
            finally:
                stream.close()
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def main():
    from .executor import Executor
    from .model import Qwen4
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('--port',type=int,default=8081)
    p.add_argument('--capacity',type=int,default=4)
    p.add_argument('--prefixes',type=int,default=2)
    a=p.parse_args()
    driver=Driver(Scheduler(Executor(Qwen4(a.model)),capacity=a.capacity,prefixes=a.prefixes))
    try:
        with server(driver,a.port) as http:
            http.serve_forever()
    finally:
        driver.close()


if __name__=='__main__':
    main()
