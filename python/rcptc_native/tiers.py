"""LRU placement of paused, immutable session frames. Calls are serialized."""
from collections import OrderedDict
from dataclasses import replace
import torch


def map_state(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {k: map_state(v, fn) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(map_state(v, fn) for v in value)
    return value


def physical(frames):
    """Unique storage bytes, including allocations behind views."""
    seen = {}
    def visit(t):
        storage = t.untyped_storage()
        seen[t.device, storage.data_ptr()] = storage.nbytes()
    for frame in frames:
        map_state(frame.state, visit)
    return sum(seen.values())


def move(frame, device):
    return replace(frame, state=map_state(frame.state, lambda t: t.to(device)))


class Tiers:
    """Paused pool. Take transfers ownership to the separately budgeted active slot."""
    def __init__(self, store, gpu_bytes, ram_bytes, device='cuda:0'):
        if min(gpu_bytes, ram_bytes)<=0:
            raise ValueError('invalid pool budget')
        self.store, self.device = store, torch.device(device)
        self.gpu, self.ram = OrderedDict(), OrderedDict()
        self.cold = {}
        self.budget = (gpu_bytes, ram_bytes)
        self.events = []

    def _spill(self):
        key = next(iter(self.ram))
        snapshot = self.store.save(self.ram[key])
        self.cold[key] = snapshot
        del self.ram[key]
        self.events.append((key, 'ram', 'nvme'))

    def _reserve_ram(self, size):
        if size>self.budget[1]:
            raise BufferError('frame exceeds RAM pool')
        while physical(self.ram.values())+size>self.budget[1]:
            self._spill()

    def _demote(self):
        key = next(iter(self.gpu))
        frame = self.gpu[key]
        self._reserve_ram(physical([frame]))
        self.ram[key] = move(frame, 'cpu')
        del self.gpu[key]
        self.events.append((key, 'gpu', 'ram'))

    def park(self, name, frame):
        key = (frame.scope, name)
        if any(key in bank for bank in (self.gpu, self.ram, self.cold)):
            raise KeyError('already parked')
        frame.validate(self.store.key['kv'])
        size = physical([frame])
        if size>min(self.budget):
            raise BufferError('frame too large for paused pool')
        while physical([*self.gpu.values(), frame])>self.budget[0]:
            self._demote()
        self.gpu[key] = frame

    def take(self, scope, name):
        key = (scope, name)
        if key in self.gpu:
            return self.gpu.pop(key)
        if key in self.cold:
            # A failed read never drops the last committed object.
            value = self.store.restore(self.cold[key], scope, device='cpu')
            self._reserve_ram(physical([value]))
            self.ram[key] = value
            del self.cold[key]
            self.events.append((key, 'nvme', 'ram'))
        value = move(self.ram[key], self.device)
        del self.ram[key]
        self.events.append((key, 'ram', 'gpu'))
        return value

    def trim(self, gpu_bytes):
        if not 0<=gpu_bytes<=self.budget[0]:
            raise ValueError('invalid GPU retention target')
        while physical(self.gpu.values())>gpu_bytes:
            self._demote()

    def checkpoint(self, scope):
        """Return a content ID only after every parked frame is durable."""
        entries = {name: handle for (owner, name), handle in self.cold.items() if scope==owner}
        for bank in (self.gpu, self.ram):
            for (owner, name), frame in bank.items():
                if owner==scope:
                    entries[name] = self.store.save(frame)
        if not entries or not all(type(name) is str and name for name in entries):
            raise ValueError('expected named sessions in one scope')
        return self.store.save_group(scope, entries)
