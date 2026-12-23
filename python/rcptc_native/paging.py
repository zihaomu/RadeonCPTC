"""Demand-load immutable i4r blocks after QSA has selected the exact token rows."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate
import torch
from safetensors.torch import load


@dataclass(frozen=True)
class Page:
    pager: object
    name: str
    rows: int
    dtype = torch.uint8

    def __len__(self):
        return self.rows

    @property
    def shape(self):
        return (self.rows, 2, 260)


class Pager:
    """One store, one trusted scope, one device. At most one queued demand read."""
    def __init__(self, store, scope, budget, lookahead=False, device='cuda:0'):
        if store.key['kv']!='i4r' or budget<=0 or not scope:
            raise ValueError('invalid demand pool')
        self.store, self.scope, self.device = store, scope, torch.device(device)
        self.budget = budget
        self.retained = OrderedDict()
        self.used = self.peak = self.hits = self.misses = self.bytes_read = 0
        self.worker = ThreadPoolExecutor(max_workers=1) if lookahead else None

    def close(self):
        if self.worker:
            self.worker.shutdown(wait=True, cancel_futures=True)
        self.retained.clear()
        self.used = 0

    def read(self, page):
        data = self.store._get(page.name, 128<<20)
        value = load(data)['x']
        if value.dtype!=page.dtype or tuple(value.shape)!=page.shape:
            raise ValueError('wrong i4r page layout')
        self.bytes_read += len(data)
        return value

    def resolve(self, page, future):
        if page.pager is not self:
            raise ValueError('mixed access scopes')
        if page.name in self.retained:
            self.hits += 1
            self.retained.move_to_end(page.name)
            value = self.retained[page.name]
            if tuple(value.shape)!=page.shape:
                raise ValueError('inconsistent page length')
            return value
        self.misses += 1
        host = future.result() if future else self.read(page)
        size = host.numel()
        if size>self.budget:
            raise BufferError('i4r page exceeds device budget')
        while self.used+size>self.budget:
            _, old = self.retained.popitem(last=False)
            self.used -= old.numel()
            del old
        value = host.to(self.device)
        self.retained[page.name] = value
        self.used += size
        self.peak = max(self.peak, self.used)
        return value

    def collect(self, pages, indices):
        # A single D2H boundary for the selection. Bucket duplicate requests
        # by logical page and restore original order before attention.
        if indices.device!=self.device:
            raise ValueError('wrong page device')
        ends = list(accumulate(map(len, pages)))
        flat = indices.contiguous().view(-1)
        owners = torch.bucketize(flat.cpu(), torch.tensor(ends), right=True)
        order = owners.argsort()
        ids, counts = torch.unique_consecutive(owners[order], return_counts=True)
        slots = ids.tolist()
        permutation = order.to(self.device)
        packed = torch.empty((len(flat), 2, 260), device=self.device, dtype=torch.uint8)
        start, future = 0, None
        for j, (slot, count) in enumerate(zip(slots, counts.tolist())):
            page = pages[slot]
            value = self.resolve(page, future) if isinstance(page, Page) else page
            future = None
            if self.worker and j+1<len(slots):
                ahead = pages[slots[j+1]]
                if isinstance(ahead, Page) and ahead.pager is self and ahead.name not in self.retained:
                    future = self.worker.submit(self.read, ahead)
            dest = permutation[start:start+count]
            local = flat[dest]-(ends[slot-1] if slot else 0)
            packed.index_copy_(0, dest, value.index_select(0, local))
            start += count
            del value
        return packed
