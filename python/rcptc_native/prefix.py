"""Scoped radix index. Only complete hybrid checkpoints can be returned."""
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass(eq=False)
class _Edge:
    tokens: tuple
    children: dict = field(default_factory=dict)
    state: dict | None = None


class PrefixCache:
    """Compact edges store the token deltas between shared branch points."""
    def __init__(self, capacity):
        if capacity<0:
            raise ValueError('negative prefix capacity')
        self.capacity = capacity
        self.roots = {}
        self.lru = OrderedDict()

    def __len__(self):
        return len(self.lru)

    def clear(self):
        self.roots.clear()
        self.lru.clear()

    def match(self, scope, tokens):
        node = self.roots.get(scope)
        pos, best = 0, None
        while node is not None and pos<len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                break
            end = pos+len(child.tokens)
            if end>len(tokens) or child.tokens!=tokens[pos:end]:
                break
            node, pos = child, end
            if node.state is not None and (pos<len(tokens) or 'logits' in node.state):
                best = node
        if best is not None:
            self.lru.move_to_end(best)
            return best.state
        return None

    def insert(self, scope, tokens, state):
        if not self.capacity:
            return
        if not scope or not tokens or len(tokens)!=state.get('length'):
            raise ValueError('incomplete prefix cursor')
        node = self.roots.setdefault(scope, _Edge(()))
        pos = 0
        while pos<len(tokens):
            key = tokens[pos]
            child = node.children.get(key)
            if child is None:
                node.children[key] = child = _Edge(tokens[pos:])
            end = min(len(child.tokens), len(tokens)-pos)
            if child.tokens!=tokens[pos:pos+end]:
                # At least the first token matched. Split only once.
                common = 1
                while common<end and child.tokens[common]==tokens[pos+common]:
                    common += 1
                mid = _Edge(child.tokens[:common])
                child.tokens = child.tokens[common:]
                mid.children[child.tokens[0]] = child
                node.children[key] = child = mid
            pos += len(child.tokens)
            node = child
        node.state = state
        self.lru[node] = scope
        self.lru.move_to_end(node)
        if len(self.lru)>self.capacity:
            victim, owner = self.lru.popitem(last=False)
            victim.state = None
            self._prune(owner)

    def _prune(self, scope):
        # Iterative postorder handles deeply nested chunk boundaries without
        # retaining parent links or reference cycles to GPU tensors.
        root = self.roots[scope]
        order = [root]
        for node in order:
            order.extend(node.children.values())
        for parent in reversed(order):
            for key, node in list(parent.children.items()):
                if node.state is not None:
                    continue
                if not node.children:
                    del parent.children[key]
                elif len(node.children)==1:
                    child = next(iter(node.children.values()))
                    child.tokens = node.tokens+child.tokens
                    parent.children[key] = child
        if not root.children:
            del self.roots[scope]
