"""Optional ROCm fault tests with one real checkpoint and a private temporary directory."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
from rcptc_native.model import Qwen4
from rcptc_native.snapshot import Frame, Store, atomic
from rcptc_native.paging import Pager
from rcptc_native.tiers import Tiers, physical
from rcptc_native.scheduler import Scheduler


def check():
    model = Qwen4(os.environ['MODEL'])
    prompt = [248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 440, 799, 3299, 13,
              248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
    scheduler = Scheduler(model, rows=32, chunk=16, queue=1)
    a = scheduler.submit('a', prompt, 2)
    b = scheduler.submit('b', prompt, 2)
    assert scheduler.tick()==2
    assert scheduler.cancel(b)
    assert scheduler.drain(b)==([], 'cancel', 0)
    assert scheduler.tick()==1
    assert scheduler.tick()==0
    assert scheduler.drain(a)[0]==[57590]
    c = scheduler.submit('a', prompt, 2)
    assert scheduler.tick()==2
    assert scheduler.drain(a)[:2]==([248046], 'eos')
    assert scheduler.drain(c)==([57590], '', len(prompt))
    pending = scheduler.pause(c)
    assert pending.pending==57590 and pending.history==tuple(prompt)
    assert not scheduler.cancel(c)
    try:
        scheduler.resume('b', pending, 1)
        raise AssertionError('cross-scope resume accepted')
    except PermissionError:
        pass
    scheduler.cache.clear()
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(tmp, dict(model='ephemeral', kv='i4r', tp=1))
        saved = store.save(pending)
        pointer = Path(tmp)/'latest'
        atomic(pointer, saved.encode())
        with patch('os.replace', side_effect=OSError('injected lost write')):
            try:
                atomic(pointer, b'incomplete')
                raise AssertionError('should fail before publication')
            except OSError:
                assert pointer.read_text()==saved
        pager = Pager(store, 'a', 1<<20, lookahead=True)
        try:
            cold = store.restore(saved, 'a', pager=pager)
            assert torch.equal(cold.next(model).state['logits'], pending.next(model).state['logits'])
            assert pager.misses>0
        finally:
            pager.close()
        resumed = scheduler.resume('a', store.restore(saved, 'a'), 1)
        assert scheduler.tick()==1
        assert scheduler.drain(resumed)==([248046], 'eos', len(prompt))
        for i in range(4):
            frame = Frame('t', (), {}).append(model, prompt+[198]*i).next(model)
            id1 = store.save(frame)
            recovered = store.restore(id1, 't')
            if not frame.stop:
                assert recovered.next(model).pending==frame.next(model).pending
            try:
                store.restore(id1, 'x')
                raise AssertionError('cross-scope hit')
            except ValueError:
                pass
        size = physical([frame])
        pool = Tiers(store, size, size)
        for name in ('a', 'b', 'c'):
            pool.park(name, store.restore(id1, 't'))
        group = pool.checkpoint('t')
        siblings = store.restore_group(group, 't', ['a', 'c'])
        assert physical(siblings.values())==physical([siblings['a']])
        try:
            store.restore_group(group, 'wrong', ['a'])
            raise AssertionError('cross-scope group accepted')
        except ValueError:
            pass
        blob = Path(tmp)/json.loads((Path(tmp)/id1).read_text())['state']['0']['gdn']
        blob.write_bytes(blob.read_bytes()[:32])
        try:
            pool.take('t', 'a')
            raise AssertionError('damaged block accepted')
        except ValueError:
            assert ('t', 'a') in pool.cold
        assert store.save(frame)==id1
        assert store.save(pool.take('t', 'a'))==id1
    print('GPU continuous batch, cancellation, KV tails, storage faults and restore passed')


if __name__=='__main__':
    check()
