"""Demand-load immutable i4r blocks after QSA has selected the exact token rows."""
from bisect import bisect_right
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate
import torch
from safetensors import SafetensorError
from safetensors.torch import load

READ_ERRORS = (OSError, ValueError, RuntimeError, SafetensorError)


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


def candidate_pages(pages, groups):
    """Map ranked four-row groups to complete pages, including split groups."""
    ends = list(accumulate(map(len, pages)))
    seen = set()
    for group in groups:
        first = 4*group
        if first<0 or first+4>ends[-1]:
            raise ValueError('unavailable group')
        for i in range(bisect_right(ends, first), bisect_right(ends, first+3)+1):
            page = pages[i]
            if isinstance(page, Page) and page.name not in seen:
                seen.add(page.name)
                yield page


class StagedPages:
    """Uncommitted host reads. No LRU mutation until the actual selector asks."""
    def __init__(self, pager):
        self.pager = pager
        self.reads = {}
        self.ready = set()

    def arrive(self):
        self.ready = {name for name, (_, f) in self.reads.items() if f.done()}

    def take(self, page):
        item = self.reads.pop(page.name, None)
        if item is None:
            return None
        expected, future = item
        self.pager.staged -= expected.rows*520
        try:
            host = future.result()
        except READ_ERRORS:
            # Demand retries through the normal integrity-checked reader.
            self.pager.prefetch['failed'] += 1
            return None
        if page!=expected:
            raise ValueError('inconsistent staged page')
        self.pager.prefetch.update(used=1, ready=int(page.name in self.ready))
        return host

    def close(self):
        stats = self.pager.prefetch
        # Cancel the queue before waiting on any in-flight unused read.
        for _, future in self.reads.values():
            future.cancel()
        for page, future in self.reads.values():
            self.pager.staged -= page.rows*520
            if future.cancelled():
                stats['cancelled'] += 1
            else:
                try:
                    stats['unused_bytes'] += future.result().numel()
                    stats['unused'] += 1
                except READ_ERRORS:
                    stats['failed'] += 1
        self.reads.clear()


class Pager:
    """One store, one trusted scope, one device. At most one queued demand read."""
    def __init__(self, store, scope, budget, lookahead=False, device='cuda:0'):
        if store.key['kv']!='i4r' or budget<=0 or not scope:
            raise ValueError('invalid demand pool')
        self.store, self.scope, self.device = store, scope, torch.device(device)
        self.budget = budget
        self.retained = OrderedDict()
        self.used = self.peak = self.hits = self.misses = self.bytes_read = 0
        self.staged = self.staged_peak = 0
        self.prefetch = Counter()
        self.early_worker = None
        self.worker = ThreadPoolExecutor(max_workers=1) if lookahead else None

    def stage(self, pages, groups, limit):
        if self.early_worker is None:
            self.early_worker = ThreadPoolExecutor(max_workers=1)
        pending = StagedPages(self)
        try:
            for page in candidate_pages(pages, groups):
                if page.pager is not self:
                    raise ValueError('mixed access scopes')
                if page.name in self.retained:
                    continue
                size = page.rows*520
                # Cap all simultaneous host payloads on this pager, even across layers.
                if self.staged+size>self.budget:
                    continue
                future = self.early_worker.submit(self.read, page)
                pending.reads[page.name] = (page, future)
                self.staged += size
                self.staged_peak = max(self.staged_peak, self.staged)
                self.prefetch['submitted'] += 1
                if len(pending.reads)>=limit:
                    break
            return pending
        except BaseException:
            pending.close()
            raise

    def close(self):
        if self.early_worker:
            self.early_worker.shutdown(wait=True, cancel_futures=True)
        if self.worker:
            self.worker.shutdown(wait=True, cancel_futures=True)
        self.retained.clear()
        self.used = 0

    def read(self, page):
        data = self.store._get(page.name, 128<<20)
        value = load(data).get('x')
        if value is None or value.dtype!=page.dtype or tuple(value.shape)!=page.shape:
            raise ValueError('wrong i4r page layout')
        self.bytes_read += len(data)
        return value

    def resolve(self, page, future, staging=None):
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
        host = staging.take(page) if staging else None
        if host is None:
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

    def collect(self, pages, indices, staging=None):
        # A single D2H boundary for the selection. Bucket duplicate requests
        # by logical page and restore original order before attention.
        if indices.device!=self.device:
            raise ValueError('wrong page device')
        if staging:
            if staging.pager is not self:
                raise ValueError('wrong staging owner')
            staging.arrive()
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
            value = self.resolve(page, future, staging) if isinstance(page, Page) else page
            future = None
            if self.worker and staging is None and j+1<len(slots):
                ahead = pages[slots[j+1]]
                if isinstance(ahead, Page) and ahead.pager is self and ahead.name not in self.retained:
                    future = self.worker.submit(self.read, ahead)
            dest = permutation[start:start+count]
            local = flat[dest]-(ends[slot-1] if slot else 0)
            packed.index_copy_(0, dest, value.index_select(0, local))
            start += count
            del value
        return packed
