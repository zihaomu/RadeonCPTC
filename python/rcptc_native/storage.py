"""Bounded asynchronous I/O for immutable, CPU-resident session snapshots.

The owner alone commits handles. Cancelled work keeps its reservations until
the worker finishes. Read and write lanes have independent quotas.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from .tiers import map_state, move, physical


class SnapshotQueue:
    def __init__(self, store, *, read_bytes, write_bytes, depth=2):
        if min(read_bytes,write_bytes,depth)<1:
            raise ValueError('invalid I/O limits')
        self.store=store
        self.limit={'read':read_bytes,'write':write_bytes}
        self.depth=depth
        self.workers={k:ThreadPoolExecutor(1,thread_name_prefix='snapshot-'+k) for k in self.limit}
        self.stats=Counter()
        self.lock=RLock()
        self.closed=False
        self.pending={}
        self.active={}
        self.sequence=0

    def _release(self,ticket):
        name,lane,n,_=self.pending.pop(ticket)
        if self.active.get(name)==ticket:
            del self.active[name]
        self.stats[lane+'_bytes']-=n
        self.stats[lane+'_count']-=1

    def _done(self,ticket):
        with self.lock:
            if (ticket in self.pending and self.pending[ticket][3].done()
                    and self.active.get(self.pending[ticket][0])!=ticket):
                self._release(ticket)

    def _submit(self,key,lane,n,fn,*args,**kwargs):
        with self.lock:
            if self.closed:
                raise RuntimeError('closed queue')
            if key in self.active:
                raise ValueError('session already in flight')
            used=self.stats[lane+'_bytes']+n
            if n<=0 or used>self.limit[lane] or self.stats[lane+'_count']>=self.depth:
                raise BufferError('I/O queue full')
            self.sequence+=1
            ticket=self.sequence
            future=self.workers[lane].submit(fn,*args,**kwargs)
            self.pending[ticket]=(key,lane,n,future)
            self.active[key]=ticket
            self.stats[lane+'_bytes']=used
            self.stats[lane+'_count']+=1
            self.stats[lane+'_peak']=max(used,self.stats[lane+'_peak'])
            future.add_done_callback(lambda _: self._done(ticket))
            return ticket

    def save(self,name,frame):
        def cpu(t):
            if t.device.type!='cpu':
                raise ValueError('copy to RAM before scheduling storage')
        map_state(frame.state,cpu)
        return self._submit((frame.scope,name),'write',physical([frame]),self.store.save,frame)

    def restore(self,name,handle,scope,budget):
        return self._submit((scope,name),'read',budget,self.store.restore,handle,scope,
                            device='cpu',payload_budget=budget)

    def cancel(self,ticket):
        with self.lock:
            record=self.pending.get(ticket)
            if not record or self.active.get(record[0])!=ticket:
                return False
            del self.active[record[0]]
            self.stats['cancelled']+=1
            record[3].cancel()
            self._done(ticket)
            return True

    def poll(self,ticket):
        """Return None while pending. Consuming a terminal result releases the slot."""
        with self.lock:
            key,_,_,future=self.pending[ticket]
            if self.active.get(key)!=ticket:
                raise KeyError('stale ticket')
            if not future.done():
                return None
            try:
                return future.result()
            finally:
                self._release(ticket)

    def admit(self,ticket,scheduler,additional,*,device='cuda:0'):
        """Owner-thread handoff. Keep a ready read charged while admission is full.

        Call with the scheduler corresponding to the Store's model identity.
        File I/O stays on a worker. Device transfer is synchronous on admission.
        """
        with self.lock:
            key,lane,_,future=self.pending[ticket]
            if lane!='read' or self.active.get(key)!=ticket:
                raise KeyError('expected active restore ticket')
            if not future.done():
                return None
            retry=False
            try:
                frame=future.result()
                if frame.scope!=key[0]:
                    raise PermissionError('different access scope')
                candidate=move(frame,device)
                try:
                    return scheduler.resume(key[0],candidate,additional)
                except BufferError:
                    retry=True
                    return None
            finally:
                if not retry:
                    self._release(ticket)

    def close(self):
        with self.lock:
            self.closed=True
            for t in list(self.active.values()):
                self.cancel(t)
        for worker in self.workers.values():
            worker.shutdown(wait=True,cancel_futures=True)
