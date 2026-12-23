"""Compare committed snapshot object IDs without reloading weights or tensor payloads."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def load(directory):
    handle = (directory/'latest').read_text()
    if not re.fullmatch('[a-f0-9]{64}', handle):
        raise ValueError('invalid content ID')
    raw = (directory/'objects'/handle).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=handle:
        raise ValueError('damaged manifest')
    manifest = json.loads(raw)
    if manifest.get('schema')!=1:
        raise ValueError('unexpected manifest version')
    return manifest


def compare(left, right):
    for field in ('key', 'history', 'scope'):
        if left[field]!=right[field]:
            raise ValueError('different '+field)
    first_page = {}
    differences = []
    for layer in range(40):
        a, b = (f['state'][str(layer)] for f in (left, right))
        changed = sorted(name for name in a.keys() | b.keys() if a.get(name)!=b.get(name))
        if changed:
            differences.append(dict(layer=layer, fields=changed))
        for name in ('kv', 'keys'):
            if name in changed:
                x, y = a.get(name, []), b.get(name, [])
                idx = next((i for i, (u, v) in enumerate(zip(x, y)) if u!=v), min(len(x), len(y)))
                first_page[f'{layer}.{name}'] = idx
    same_cursor = all(left[k]==right[k] for k in ('pending', 'emitted', 'stop'))
    return dict(cursor_equal=same_cursor, logits_equal=left['state'].get('logits')==
                right['state'].get('logits'), changed_layers=differences, first_page=first_page)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(load(args.left), load(args.right)), indent=2))
