"""Trusted local NVMe store. No pickles, pointers or process-local GPU handles."""
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import os
import re
import tempfile
import torch
from safetensors.torch import load, save
from .model import EOS
from .numerics import uniform, ordered_qsa, bf16_index
from .paging import Page


def identity(model, tokenizer, tp=1, kv='i4r', *, tp_layout='input'):
    if tp_layout not in ('input','output') or (tp_layout=='output' and tp!=2):
        raise ValueError('incompatible TP layout')
    def digest(path):
        with open(path, 'rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()
    key = dict(model=digest(model), tokenizer=digest(tokenizer), tp=tp, kv=kv,
                path='qwen4-hc-bf16-a8-v1'+('-uniform-v2' if uniform.get() else '')+
                     ('-qsa-fma1' if ordered_qsa.get() else ''), template='qwen4-no-think-v1',
                torch=torch.__version__, hip=torch.version.hip)
    if bf16_index.get():
        if not ordered_qsa.get():
            raise ValueError('BF16 index requires ordered QSA')
        key['bf16_index']=True
    if tp_layout=='output':
        key['tp_layout']=tp_layout
    return key


@dataclass(frozen=True)
class Frame:
    scope: str
    history: tuple
    state: dict
    pending: int | None = None
    emitted: int = 0
    stop: str = ''

    def append(self, model, tokens, *, logits=True):
        if self.stop or self.pending is not None:
            raise ValueError('not at input boundary')
        return replace(self, history=self.history+tuple(tokens),
                       state=model.step(self.state, tokens, logits=logits))

    def next(self, model):
        if self.stop:
            raise ValueError('already stopped')
        history, state = self.history, self.state
        if self.pending is not None:
            state = model.step(state, [self.pending])
            history += (self.pending,)
        token = state['logits'].argmax().item()
        return replace(self, history=history, state=state, pending=token, emitted=self.emitted+1,
                       stop='eos' if token in EOS else '')

    def validate(self, kv):
        if any(k in self.state for k in ('draft', 'carry', 'verify', 'dflash')):
            raise ValueError('Speculative snapshots require a draft-aware schema')
        if kv not in ('i4r', 'bf16'):
            raise ValueError('unknown KV encoding')
        if type(self.emitted) is not int or self.emitted<0 or (self.pending is None)!=(self.emitted==0):
            raise ValueError('invalid output sequence')
        n = len(self.history)
        if not self.scope or n!=self.state['length'] or not 0<n<=1048576:
            raise ValueError('incompatible cursor')
        if not all(type(x) is int and 0<=x<248320 for x in self.history):
            raise ValueError('bad history')
        if self.pending is not None and (type(self.pending) is not int or not 0<=self.pending<248320
                                          or self.emitted<1):
            raise ValueError('bad pending token')
        if self.stop not in ('', 'eos', 'length') or (self.stop=='eos')!=(self.pending in EOS):
            raise ValueError('bad stop')
        def check(t, dims, dtype):
            if tuple(t.shape)!=dims or t.dtype!=dtype:
                raise ValueError(f'invalid snapshot tensor, expected {dims} {dtype}')
        if 'logits' in self.state:
            check(self.state['logits'], (248320,), torch.float32)
        for i in range(40):
            layer = self.state[i]
            if i%4==3:
                check(layer['tail'], (n%4, 128), torch.bfloat16)
                pages, keys = layer['kv'], layer.get('keys', ())
                if sum(map(len, pages))!=n or sum(map(len, keys))!=n//4:
                    raise ValueError('incomplete attention coverage')
                for page in pages:
                    if kv=='i4r':
                        check(page, (len(page), 2, 260), torch.uint8)
                    else:
                        check(page, (len(page), 2, 2, 256), torch.bfloat16)
                for key in keys:
                    check(key, (len(key), 128), torch.bfloat16)
            else:
                check(layer['conv'], (3, 8192), torch.bfloat16)
                check(layer['gdn'], (32, 128, 128), torch.float32)
            if i==1:
                check(layer['ple'], (9, 8192), torch.float32)
                if tuple(layer['tokens'])!=((EOS[0], EOS[0])+self.history)[-2:]:
                    raise ValueError('invalid PLE history')


def atomic(path, data):
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        parent = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        Path(temp).unlink(missing_ok=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Store:
    """Immutable snapshots by content ID. The caller retains prior successful IDs."""
    def __init__(self, root, key):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.key = key

    def _put(self, data):
        name = sha(data)
        path = self.root/name
        if not path.exists() or sha(path.read_bytes())!=name:
            atomic(path, data)
        return name

    def _get(self, name, limit):
        if not re.fullmatch('[0-9a-f]{64}', name) or (self.root/name).stat().st_size>limit:
            raise ValueError('invalid snapshot object')
        data = (self.root/name).read_bytes()
        if sha(data)!=name:
            raise ValueError('snapshot checksum failed')
        return data

    def save(self, frame):
        frame.validate(self.key['kv'])
        if frame.state.get('ordered_qsa',False)!=self.key.get('path','').endswith('-qsa-fma1'):
            raise ValueError('incompatible QSA reduction')
        if frame.state.get('bf16_index',False)!=self.key.get('bf16_index',False):
            raise ValueError('incompatible QSA index precision')
        if frame.state.get('tp_layout','input')!=self.key.get('tp_layout','input'):
            raise ValueError('incompatible snapshot layout')
        def encode(t):
            if isinstance(t, tuple):
                return [encode(v) for v in t]
            if isinstance(t, Page):
                if t.pager.store is not self or t.pager.scope!=frame.scope:
                    raise ValueError('wrong page store')
                self._get(t.name, 128<<20)
                return t.name
            if isinstance(t, torch.Tensor):
                return self._put(save({'x': t.detach().cpu().contiguous()}))
            if isinstance(t, int):
                return t
            raise ValueError('unexpected state value')
        state = {i: {k: encode(v) for k, v in frame.state[i].items()} for i in range(40)}
        if 'logits' in frame.state:
            state['logits'] = encode(frame.state['logits'])
        data = dict(schema=1, key=self.key, scope=frame.scope, history=frame.history,
                    pending=frame.pending, emitted=frame.emitted, stop=frame.stop, state=state)
        return self._put(json.dumps(data, separators=(',', ':')).encode())

    def restore(self, name, scope, device='cuda:0', pool=None, pager=None, *, payload_budget=None):
        data = json.loads(self._get(name, 32<<20))
        if data['schema']!=1 or data['key']!=self.key or data['scope']!=scope:
            raise ValueError('incompatible snapshot identity')
        def decode(t):
            nonlocal payload_budget
            if type(t) is int:
                return t
            if isinstance(t, list):
                return tuple(decode(x) for x in t)
            key = (scope, str(device), t)
            if pool is not None and key in pool:
                return pool[key]
            limit=128<<20
            if payload_budget is not None:
                # Allow only a small header beyond the remaining tensor allowance.
                limit=min(limit,payload_budget+(64<<10))
            value=load(self._get(t,limit))['x']
            if payload_budget is not None:
                payload_budget-=value.numel()*value.element_size()
                if payload_budget<0:
                    raise BufferError('snapshot exceeds reservation')
            value=value.to(device)
            if pool is not None:
                pool[key] = value
            return value
        source = data['state']
        if pager and (pager.store is not self or pager.scope!=scope or
                      pager.device!=torch.device(device) or pool is not None):
            raise ValueError('incompatible demand pool')
        def field(name, value):
            if not pager or name!='kv':
                return decode(value)
            # Existing snapshot manifests keep dimensions in the safetensors
            # headers. Only touch the header until the page is actually needed.
            from safetensors import safe_open
            blocks = []
            for handle in value:
                if not re.fullmatch('[0-9a-f]{64}', handle):
                    raise ValueError('invalid page ID')
                with safe_open(self.root/handle, framework='pt', device='cpu') as f:
                    shape = f.get_slice('x').get_shape()
                if len(shape)!=3 or shape[1:]!=[2, 260] or not 1<=shape[0]<=32768:
                    raise ValueError('invalid page shape')
                blocks.append(Page(pager, handle, shape[0]))
            return tuple(blocks)
        state = {i: {k: field(k, v) for k, v in source[str(i)].items()} for i in range(40)}
        state['length'] = len(data['history'])
        if self.key.get('path','').endswith('-qsa-fma1'):
            state['ordered_qsa']=True
        if self.key.get('bf16_index'):
            state['bf16_index']=True
        if 'tp_layout' in self.key:
            state['tp_layout']=self.key['tp_layout']
        if 'logits' in source:
            state['logits'] = decode(source['logits'])
        frame = Frame(scope, tuple(data['history']), state, data['pending'], data['emitted'], data['stop'])
        frame.validate(self.key['kv'])
        return frame

    def save_group(self, scope, entries):
        """The returned ID can be published atomically after a successful write."""
        if not scope or not entries or any(not isinstance(name, str) or not name
                                           for name in entries):
            raise ValueError('missing group name or scope')
        for handle in entries.values():
            record = json.loads(self._get(handle, 32<<20))
            if record['schema']!=1 or record['key']!=self.key or record['scope']!=scope:
                raise ValueError('incompatible session in group')
        data = json.dumps(dict(schema=1, key=self.key, scope=scope, entries=entries),
                          sort_keys=True).encode()
        if len(data)>1<<20:
            raise ValueError('group index exceeds 1 MiB')
        return self._put(data)

    def restore_group(self, handle, scope, names, device='cuda:0'):
        """Restore selected active siblings, sharing immutable objects in this call."""
        record = json.loads(self._get(handle, 1<<20))
        if record['schema']!=1 or record['scope']!=scope or record['key']!=self.key:
            raise ValueError('incompatible session group')
        pool = {}
        return {name: self.restore(record['entries'][name], scope, device, pool)
                for name in names}
