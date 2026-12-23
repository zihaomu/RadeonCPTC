"""Bounded RAD v2 views and gfx1201 weight dispatch for Qwen4-35B-A3B."""
import ctypes as ct
import os
from functools import lru_cache
import torch
from .numerics import linear
import torch.nn.functional as F


class Plane(ct.Structure):
    _fields_ = [('address', ct.c_void_p), ('size', ct.c_size_t), ('kind', ct.c_uint32)]

    def tensor(self):
        # Borrow read-only storage. These views must never be written to.
        dtype = {1: torch.float, 2: torch.half, 3: torch.bfloat16, 4: torch.float8_e4m3fn,
                 8: torch.int8, 12: torch.int64, 13: torch.uint32, 19: torch.uint8,
                 24: torch.uint8, 26: torch.uint8}[self.kind]
        return torch.frombuffer((ct.c_ubyte * self.size).from_address(self.address), dtype=dtype)


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(os.getenv('RCPTC_HIP_LIB', 'librcptc_hip.so'))
    p, i = ct.c_void_p, ct.c_int
    for name, result, args in [
        ('rad_open', p, [ct.c_char_p]), ('rad_close', None, [p]),
        ('rad_view', i, [p, ct.c_char_p]+[p]*4), ('book', i, [p]),
        ('selected_kv', i, [p]*3+[i, i, p]),
        ('gdn', i, [p]*6+[i, p]), ('transform', i, [p]*3+[i]*3+[p]),
        ('expert4', i, [p]*7+[i]*3+[p])]:
        f = getattr(lib, 'rcptc_'+name)
        f.restype, f.argtypes = result, args
    if hasattr(lib,'rcptc_qsa_scores'):
        lib.rcptc_qsa_scores.restype=i
        lib.rcptc_qsa_scores.argtypes=[p,p,p,i,i,i,p]
    for name in ('rcptc_causal4','rcptc_rotate256'):
        if hasattr(lib,name):
            f = getattr(lib,name)
            f.restype, f.argtypes = i, [p]*3+[i,i,p]
    return lib


def invoke(fn, buffers, *sizes):
    device = buffers[0].device
    if not all(t.is_contiguous() and t.device == device and t.is_cuda for t in buffers):
        raise ValueError("kernel requires contiguous same-device tensors")
    with torch.cuda.device(device):
        code = fn(*(t.data_ptr() for t in buffers), *sizes, torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f'{fn.__name__} failed with HIP status {code}')


def hadamard(x, width):
    z = x.float()
    for i in range(width.bit_length()-1):
        a, b = z.reshape(-1, 2, 1 << i).unbind(1)
        z = torch.stack((a+b, a-b), 1)
    return z.reshape(x.shape)


class Weights:
    def __init__(self, path):
        self.lib = library()
        self.handle = self.lib.rcptc_rad_open(os.fsencode(path))
        if not self.handle:
            raise ValueError("invalid or incomplete RAD v2 checkpoint")
        self.cptc = torch.empty(65536, dtype=torch.int8)
        self.lib.rcptc_book(self.cptc.data_ptr())
        self.levels = self.cptc.unique(sorted=True)

    def __del__(self):
        if getattr(self, 'handle', None):
            self.lib.rcptc_rad_close(self.handle)

    def read(self, name):
        shape, planes = (ct.c_uint64*6)(), (Plane*8)()
        scheme, basis = ct.create_string_buffer(24), ct.create_string_buffer(24)
        n = self.lib.rcptc_rad_view(self.handle, name.encode(), shape, planes, scheme, basis)
        if n < 1:
            raise ValueError(f'missing tensor {name}')
        return (tuple(x for x in shape if x), scheme.value, basis.value,
                [p.tensor() for p in planes[:n]])

    def dense(self, name, device):
        shape, codec, basis, parts = self.read(name)
        if codec == b'plain':
            return parts[0].reshape(shape).to(device)
        n, k = shape
        if codec == b'affine' and len(parts)==2:
            x, s = parts
            scales = s.to(device).float().reshape(n, -1, 1)
            w = x.to(device).float().view(n, scales.shape[1], -1)
            w = (w*scales).view(n, k)
        elif codec==b'affine' and len(parts)==4 and parts[0].numel()*2==n*k:
            codes, gain, outer, book = (part.to(device) for part in parts)
            q = torch.stack((codes & 15, codes >> 4), -1)
            scale = (gain.float()*outer).bfloat16().float().reshape(-1, 1)
            w = (book[q.long()].reshape(-1, 64)*scale).reshape(n, k)
        elif codec==b'trellis' and len(parts) in (4, 5):
            codes, gain, table, *_ = (x.to(device) for x in parts)
            bits = codes.numel()*8//(n*k)
            if bits not in (3, 4, 5) or codes.numel()*8!=n*k*bits or table.numel()!=65536:
                raise ValueError(f'unsupported trellis {name}')
            span = 128 if name=='blk.40.ffn_gate_up_shexp.weight' else 256
            data = F.pad(codes.view(n, -1).int(), (0, 1))
            bit = torch.arange(k, device=device)*bits
            q = ((data[:, bit//8] | data[:, bit//8+1] << 8) >> (bit%8)) & ((1<<bits)-1)
            q = q.view(-1, span, k)
            state = sum(q.roll(j, 1) << (bits*j) for j in range((15+bits)//bits)) & 65535
            w = table[state.long()].float().reshape(n, k)
            if len(parts)==5:
                w = w*gain[:, None]
                w = (w.view(n, -1, 128)*parts[4].to(device)[:, None]).view(n, k)
            else:
                w = (w.view(-1, 128)*gain.float()[:, None]).view(n, k)
        else:
            raise ValueError(f'unsupported {name} shape={shape} codec={codec}')
        if basis == b'fwht128':
            w = hadamard(w, 128)
        elif basis:
            raise ValueError(f'{name} uses unknown basis {basis}')
        return w.bfloat16()


class Experts:
    """One TP shard of all experts, plus a BF16 path for protected experts."""
    def __init__(self, model, layer, device, rank, tp, output_split=False):
        self.device, self.lib = device, model.lib
        self.protected = {}
        self.banks = []
        start, end = rank*512//tp, (rank+1)*512//tp
        for down in (False, True):
            proj = 'down' if down else 'gate_up'
            shape = (2048, 512) if down else (1024, 2048)
            n, k = (2048, end-start) if down else (2*(end-start), 2048)
            if down and output_split:
                n, k = 2048//tp, 512
                rows = slice(rank*n, (rank+1)*n)
            codes = torch.zeros((256, n, k//2), dtype=torch.uint8)
            scales = torch.zeros((256, n+k//128))
            lookup = None
            for e in range(256):
                name = f'blk.{layer}.ffn_{proj}_exps.{e}.weight'
                dims, scheme, basis, p = model.read(name)
                if dims != shape:
                    raise ValueError(name)
                if scheme == b'plain' and p[0].dtype == torch.bfloat16:
                    w = p[0].reshape(shape)
                    part = w[:, start:end] if down else w.view(2, 512, -1)[:, start:end].reshape(n, k)
                    if output_split:
                        # Keep both GEMM shapes identical to the TP1 protected path.
                        if rank:
                            continue
                        part = w
                    self.protected.setdefault(e, []).append(part.contiguous().to(device))
                    continue
                if basis != b'fwht128' or scheme != (b'cptc16q5' if down else b'trellis'):
                    raise ValueError(f'unsupported {name}')
                bits, row, table, tag, col = p
                if (bits.dtype!=torch.uint8 or row.dtype!=torch.float32 or
                        col.dtype!=torch.float32 or table.dtype!=torch.int8 or
                        len(row)!=shape[0] or len(col)!=shape[1]//128 or
                        len(bits)*2!=shape[0]*shape[1]):
                    raise ValueError(f'bad expert planes {name}')
                if down:
                    if (tag.tolist() != [0x43505443, 0x9282a981] or
                            not torch.equal(table, model.levels)):
                        raise ValueError(f'unknown CPTC book {name}')
                    matrix = bits.view(2048, 256)
                    if output_split:
                        # Row boundaries are multiples of the 128-row trellis period.
                        codes[e].copy_(matrix[rows])
                        scales[e, :n].copy_(row[rows])
                        scales[e, n:].copy_(col)
                    else:
                        codes[e].copy_(matrix[:, start//2:end//2])
                        scales[e, :n].copy_(row)
                        scales[e, n:].copy_(col[start//128:end//128])
                    lookup = model.cptc
                else:
                    if table.numel()!=65536 or (lookup is not None and not torch.equal(lookup, table)):
                        raise ValueError(f'non-uniform MAD book {name}')
                    codes[e].view(2, -1, k//2).copy_(bits.view(2, 512, k//2)[:, start:end])
                    scales[e, :n].view(2, -1).copy_(row.view(2, 512)[:, start:end])
                    scales[e, n:].copy_(col)
                    lookup = table
            self.banks.append((codes.to(device), scales.to(device), lookup.to(device)))
        if any(len(pair)!=2 for pair in self.protected.values()):
            raise ValueError('incomplete protected pair')

    def project(self, x, ends, down):
        codes, scales, lookup = self.banks[down]
        m, n, k = len(x), codes.shape[1], codes.shape[2]*2
        if x.shape!=(m, k*(1+down)) or x.dtype!=torch.bfloat16:
            raise ValueError('bad expert activation')
        a = torch.empty((m, k), device=x.device, dtype=torch.int8)
        s = torch.empty((m, k//128), device=x.device)
        y = x.new_empty((m, n))
        invoke(self.lib.rcptc_transform, [x, a, s], m, k, int(down))
        invoke(self.lib.rcptc_expert4, [ends, codes, scales, lookup, a, s, y], n, k, m)
        return y

    def gate_shard(self, x, order, ends):
        return self.project(x[order//8].contiguous(), ends, False).view(len(order), 2, -1)

    def apply_protected(self, y, source, ids, order):
        if self.protected:
            sorted_ids = ids.flatten()[order]
            for e, (gu_w, down_w) in self.protected.items():
                mask = sorted_ids == e
                gate, up = linear(source[mask], gu_w).chunk(2, -1)
                y[mask] = linear(F.silu(gate)*up, down_w)
        return y

    def __call__(self, x, ids, order, ends):
        x = x.to(self.device)
        order, ends = order.to(self.device), ends.to(self.device)
        source = x[order//8].contiguous()
        gu = self.project(source, ends, False)
        y = self.project(gu, ends, True)
        return self.apply_protected(y, source, ids.to(self.device), order)
