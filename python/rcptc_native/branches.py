"""Branch handles for immutable committed states. One coordinator owns the handles."""
from itertools import count


class Branches:
    def __init__(self):
        self.serial = count(1)
        self.current, self.saved = {}, {}

    def checkpoint(self, ref):
        generation, frame, ancestors = self.current[ref]
        point = next(self.serial)
        self.saved[point] = frame
        self.current[ref] = (generation, frame, ancestors | {point})
        return point

    def open(self, frame):
        ref = next(self.serial)
        self.current[ref] = (0, frame, frozenset())
        return ref

    def fork(self, point, scope):
        frame = self.saved[point]
        if frame.scope!=scope:
            raise PermissionError('different access scope')
        ref = next(self.serial)
        self.current[ref] = (0, frame, frozenset({point}))
        return ref

    def begin(self, ref):
        epoch, frame, _ = self.current[ref]
        return (ref, epoch), frame

    def commit(self, ticket, new):
        ref, epoch = ticket
        if ref not in self.current or self.current[ref][0]!=epoch:
            return False
        _, old, ancestors = self.current[ref]
        if old.scope!=new.scope or new.history[:len(old.history)]!=old.history:
            raise ValueError('invalid branch transition')
        self.current[ref] = epoch+1, new, ancestors
        return True

    def rollback(self, ref, point):
        epoch, _, allowed = self.current[ref]
        if point not in allowed:
            raise PermissionError('unrelated snapshot')
        self.current[ref] = epoch+1, self.saved[point], allowed

    def close(self, ref):
        del self.current[ref]

    def release(self, point):
        del self.saved[point]
