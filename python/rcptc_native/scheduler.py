"""Bounded continuous batching. One driver thread, concurrent submit/cancel/drain."""
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class Request:
    ref: int
    scope: str
    prompt: tuple
    limit: int
    state: dict = field(default_factory=dict)
    emitted: int = 0
    pending: int | None = None
    stop: str = ''
    queue: deque = field(default_factory=deque)
    reused: int = 0
    consumed_output: list = field(default_factory=list)


class Scheduler:
    def __init__(self, executor, *, rows=2048, chunk=512, capacity=16, queue=16,
                 prefixes=4, window=1048576, eos=(248044, 248046)):
        if not (1<=chunk<=rows<=32768 and capacity>0 and queue>0 and prefixes>=0):
            raise ValueError('invalid scheduler budget')
        self.model, self.eos = executor, eos
        self.rows, self.chunk, self.capacity, self.queue = rows, chunk, capacity, queue
        self.prefixes, self.window = prefixes, window
        self.lock, self.driver = Lock(), Lock()
        self.next_id = 0
        self.cache, self.live = OrderedDict(), OrderedDict()

    def submit(self, scope, prompt, limit):
        tokens = tuple(prompt)
        if not scope or not tokens or limit<1 or len(tokens)+limit>self.window:
            raise ValueError('access scope, prompt or generation length')
        with self.lock:
            if len(self.live)>=self.capacity:
                raise BufferError('request queue full')
            self.next_id += 1
            r = Request(self.next_id, scope, tokens, limit)
            # The cache is per executor. Only complete hybrid states enter it.
            key = max((k for k in self.cache if k[0]==scope and
                       len(k[1])<=len(tokens) and k[1]==tokens[:len(k[1])] and
                       (len(k[1])<len(tokens) or 'logits' in self.cache[k])),
                      key=lambda k:len(k[1]), default=None)
            if key:
                r.state = self.cache[key]
                self.cache.move_to_end(key)
                r.reused = len(key[1])
            self.live[r.ref] = r
            return r.ref

    def pause(self, ref):
        """Detach a committed cursor after its output has been drained."""
        from .snapshot import Frame
        with self.driver, self.lock:
            r = self.live[ref]
            if r.stop or r.queue or r.pending is None:
                raise ValueError('drain the live request after a generation step')
            cursor = Frame(r.scope, r.prompt+tuple(r.consumed_output), r.state, r.pending, r.emitted)
            cursor.validate(self.model.kv)
            del self.live[ref]
            return cursor

    def resume(self, scope, frame, additional):
        """Admit a cursor from this executor or its identity-checked Store."""
        if frame.scope!=scope:
            raise PermissionError('different access scope')
        if frame.pending is None or frame.stop or additional<1 or len(frame.history)+1+additional>self.window:
            raise ValueError('invalid continuation')
        frame.validate(self.model.kv)
        with self.lock:
            if len(self.live)>=self.capacity:
                raise BufferError('request queue full')
            self.next_id += 1
            r = Request(self.next_id, scope, frame.history, frame.emitted+additional,
                        state=frame.state, emitted=frame.emitted, pending=frame.pending,
                        reused=len(frame.history))
            self.live[r.ref] = r
            return r.ref

    def cancel(self, ref):
        with self.lock:
            r = self.live.get(ref)
            if not r or r.stop:
                return False
            r.stop, r.state = 'cancel', {}
            return True

    def drain(self, ref):
        with self.lock:
            r = self.live[ref]
            out = list(r.queue)
            r.queue.clear()
            if r.stop:
                del self.live[ref]
            return out, r.stop, r.reused

    def _plan(self):
        plan, left = [], self.rows
        for ref, r in list(self.live.items()):
            if r.stop or len(r.queue)>=self.queue:
                continue
            pos = r.state.get('length', 0)
            if r.pending is not None:
                tokens, ready = [r.pending], True
            else:
                tokens = r.prompt[pos:pos+min(left, self.chunk)]
                ready = pos+len(tokens)==len(r.prompt)
            plan.append((r, (r.state, tokens, ready)))
            self.live.move_to_end(ref)
            left -= len(tokens)
            if not left:
                break
        return plan

    def tick(self):
        with self.driver:
            with self.lock:
                plan = self._plan()
            actual = [item for _, item in plan if item[1]]
            result = self.model.batch(actual) if actual else []
            if len(result)!=len(actual):
                raise RuntimeError('executor result count mismatch')
            it = iter(result)
            staged = []
            for r, (old, tokens, ready) in plan:
                state = next(it) if tokens else old
                if state.get('length')!=old.get('length', 0)+len(tokens):
                    raise RuntimeError('cursor mismatch')
                token = state['logits'].argmax().item() if ready else None
                staged.append((r, state, token))
            with self.lock:
                for r, state, token in staged:
                    if self.live.get(r.ref) is not r or r.stop:
                        continue
                    if self.prefixes and r.pending is None:
                        key = (r.scope, r.prompt[:state['length']])
                        self.cache[key] = state
                        self.cache.move_to_end(key)
                        while len(self.cache)>self.prefixes:
                            self.cache.popitem(last=False)
                    r.state = state
                    if token is not None:
                        if r.pending is not None:
                            r.consumed_output.append(r.pending)
                        r.queue.append(token)
                        r.pending = token
                        r.emitted += 1
                        if token in self.eos or r.emitted>=r.limit:
                            r.stop = 'eos' if token in self.eos else 'length'
                            r.state = {}
            return len(plan)
