"""Exercise stale completion, read priority, faults and queue accounting on CPU."""
from threading import Event
import time
import unittest
import torch
from rcptc_native.snapshot import Frame
from rcptc_native.storage import SnapshotQueue


class Fake:
    def __init__(self):
        self.started=Event()
        self.release=Event()

    def save(self,frame):
        self.started.set()
        self.release.wait(3)
        if frame.pending:
            raise OSError('disk full')
        return 'saved'

    def restore(self,handle,scope,**kwargs):
        if handle=='bad':
            raise ValueError('damaged')
        return handle


class Storage(unittest.TestCase):
    def setUp(self):
        self.store=Fake()
        self.q=SnapshotQueue(self.store,read_bytes=8,write_bytes=8,depth=1)
        self.addCleanup(self.q.close)
        self.addCleanup(self.store.release.set)
        self.frame=Frame('private',(),dict(t=torch.ones(2)))

    def finish(self,ticket):
        for _ in range(1000):
            result=self.q.poll(ticket)
            if result is not None:
                return result
            time.sleep(.001)
        self.fail('worker timeout')

    def test_cancel_and_reuse(self):
        a=self.q.save('session',self.frame)
        self.assertTrue(self.store.started.wait(2))
        self.assertIsNone(self.q.poll(a))
        self.assertTrue(self.q.cancel(a))
        self.assertFalse(self.q.cancel(a))
        with self.assertRaises(BufferError):
            self.q.save('other',self.frame)
        b=self.q.restore('session','new','private',8)
        self.assertEqual(self.finish(b),'new')
        self.store.release.set()
        self.q.close()
        self.assertFalse(self.q.pending)
        self.assertEqual(self.q.stats['write_bytes'],0)
        with self.assertRaises(KeyError):
            self.q.poll(a)

    def test_owner_admits_once(self):
        class Scheduler:
            full=True
            commits=[]
            def resume(self,scope,frame,additional):
                if self.full:
                    raise BufferError('capacity')
                self.commits.append((scope,frame.scope,additional))
                return 11
        owner=Scheduler()
        ticket=self.q.restore('s',self.frame,'private',8)
        self.q.pending[ticket][3].result(timeout=2)
        self.assertIsNone(self.q.admit(ticket,owner,3,device='cpu'))
        self.assertEqual(self.q.stats['read_bytes'],8)
        owner.full=False
        self.assertEqual(self.q.admit(ticket,owner,3,device='cpu'),11)
        with self.assertRaises(KeyError):
            self.q.admit(ticket,owner,3,device='cpu')
        ticket=self.q.restore('s',self.frame,'other',8)
        self.q.pending[ticket][3].result(timeout=2)
        with self.assertRaises(PermissionError):
            self.q.admit(ticket,owner,3,device='cpu')
        ticket=self.q.restore('s',self.frame,'private',8)
        self.q.pending[ticket][3].result(timeout=2)
        self.assertTrue(self.q.cancel(ticket))
        with self.assertRaises(KeyError):
            self.q.admit(ticket,owner,3,device='cpu')
        self.assertEqual(owner.commits,[('private','private',3)])
        self.assertEqual(self.q.stats['read_bytes'],0)

    def test_failures_release(self):
        self.store.release.set()
        with self.assertRaises(BufferError):
            self.q.restore('x','x','private',9)
        with self.assertRaises(ValueError):
            self.finish(self.q.restore('x','bad','private',8))
        with self.assertRaises(OSError):
            self.finish(self.q.save('x',Frame('private',(),self.frame.state,pending=1)))
        self.assertEqual(self.finish(self.q.save('x',self.frame)),'saved')
        self.assertEqual(self.q.stats['write_peak'],8)


if __name__=='__main__':
    unittest.main()
