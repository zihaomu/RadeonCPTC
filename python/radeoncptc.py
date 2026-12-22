"""ROCm PyTorch bindings for Qwen4 routed projections and the MoE branch."""
import ctypes as ct
import os

import torch


def _library(path):
    lib = ct.CDLL(os.fspath(path))
    p, u, z = ct.c_void_p, ct.c_uint32, ct.c_size_t
    for name, result, args in (
        ("load_matrix", ct.c_int, [ct.c_char_p,u,u,p,z,p,z]),
        ("transform", ct.c_int, [p,p,p,u,u,ct.c_int,p]),
        ("combine", ct.c_int, [p,p,p,p,u,p]),
        ("create", ct.c_int, [ct.POINTER(p),u,u,u,p,p,p]),
        ("workspace_size", z, [p,u]),
        ("run_routed", ct.c_int, [p,u,p,p,p,p,p,z,p]),
        ("destroy", ct.c_int, [p]),
        ("error", ct.c_char_p, [ct.c_int]),
    ):
        fn = getattr(lib, "rcptc_" + name)
        fn.restype, fn.argtypes = result, args
    return lib


def _check(lib, status):
    if status:
        raise RuntimeError(lib.rcptc_error(status).decode())


def pack(paths, library="librcptc_hip.so", shape=(2048,256)):
    """Load one RCPTC4 matrix per expert into CPU tensors in device layout."""
    paths = list(paths)
    if not 1 <= len(paths) <= 256:
        raise ValueError("expected 1 to 256 expert files")
    if shape not in ((2048,256), (2048,512), (512,2048), (1024,2048)):
        raise ValueError("expected a TP1/TP2 Qwen4 projection")
    n,k = shape
    lib = _library(library)
    words = torch.empty((len(paths), n*k//8), dtype=torch.int32, device="cpu")
    scales = torch.empty((len(paths), n+k//128), dtype=torch.float32, device="cpu")
    for i, path in enumerate(paths):
        try:
            _check(lib, lib.rcptc_load_matrix(os.fsencode(path), n,k, words[i].data_ptr(), n*k//8,
                                           scales[i].data_ptr(), n+k//128))
        except RuntimeError as exc:
            raise ValueError(f"Invalid CPTC4 expert {path}") from exc
    return words, scales


class Projection:
    """Use as a context manager. Device offsets must be a valid prefix sum."""

    def __init__(self, paths, device="cuda", library="librcptc_hip.so", shape=(2048,256)):
        if not torch.version.hip:
            raise RuntimeError("ROCm PyTorch required")
        self.lib = _library(library)
        words, scales = pack(paths, library, shape)
        self.n,self.k = shape
        self.experts = len(words)
        self._plan = ct.c_void_p()
        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
            self._words = words.to(self.device)
            self._scales = scales.to(self.device)
            _check(self.lib, self.lib.rcptc_create(ct.byref(self._plan), self.n, self.k,
                   self.experts, None, self._words.data_ptr(), self._scales.data_ptr()))

    def allocate(self, rows):
        """Preallocate an output and scratch pair for a fixed routed batch size."""
        if not self._plan.value or not 1 <= rows <= 1048576:
            raise ValueError("invalid plan or row count")
        size = self.lib.rcptc_workspace_size(self._plan, rows)
        return (torch.empty((rows,self.n), device=self.device, dtype=torch.bfloat16),
                torch.empty(size, device=self.device, dtype=torch.uint8))

    def __call__(self, x, scales, offsets, buffers=None):
        """Enqueue on the current stream. Inputs are already sorted and quantized."""
        if not self._plan.value or x.ndim != 2 or not 1 <= x.size(0) <= 1048576:
            raise ValueError("invalid plan or input")
        m = x.size(0)
        out, scratch = self.allocate(m) if buffers is None else buffers
        size = self.lib.rcptc_workspace_size(self._plan, m)
        items = ((x, torch.int8, (m,self.k)), (scales, torch.float32, (m,self.k//128)),
                 (offsets, torch.int32, (self.experts+1,)),
                 (out, torch.bfloat16, (m,self.n)), (scratch, torch.uint8, (size,)))
        if any(t.device != self.device or not t.is_contiguous() or t.dtype != dtype
               or tuple(t.shape) != shape or t.requires_grad for t, dtype, shape in items):
            raise ValueError("expected contiguous inference tensors on the plan device")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream()
            _check(self.lib, self.lib.rcptc_run_routed(
                self._plan, m, offsets.data_ptr(), x.data_ptr(), scales.data_ptr(),
                out.data_ptr(), scratch.data_ptr(), size, stream.cuda_stream))
            for t, _, _ in items:
                t.record_stream(stream)
        return out

    def close(self):
        if self._plan.value:
            with torch.cuda.device(self.device):
                torch.cuda.synchronize()
                status = self.lib.rcptc_destroy(self._plan)
                self._plan = ct.c_void_p()
                self._words = self._scales = None
                _check(self.lib, status)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RoutedDown(Projection):
    """Backward-compatible TP2 Down plan."""


class MoE:
    """Eight routed experts per token, with FP32 weighted reduction.

    This path takes router logits. Shared experts and cross-rank reduction
    are separate terms. Both weight banks must have the same expert order.
    """

    def __init__(self, gate_up, down, tp=2, device="cuda", library="librcptc_hip.so"):
        if tp not in (1, 2) or len(gate_up) != len(down) or len(down) < 8:
            raise ValueError("expected matching TP1/TP2 expert banks")
        self.width = 512//tp
        self.gu = Projection(gate_up, device, library, (2*self.width, 2048))
        try:
            self.down = Projection(down, device, library, (2048, self.width))
        except Exception:
            self.gu.close()
            raise
        self.lib = self.gu.lib

    def _transform(self, x, gated):
        m, k = x.shape[0], self.width if gated else 2048
        a = torch.empty((m,k), dtype=torch.int8, device=x.device)
        s = torch.empty((m,k//128), dtype=torch.float32, device=x.device)
        stream = torch.cuda.current_stream()
        _check(self.lib, self.lib.rcptc_transform(x.data_ptr(), a.data_ptr(), s.data_ptr(),
                                                m, k, gated, stream.cuda_stream))
        x.record_stream(stream)
        return a, s

    @torch.no_grad()
    def __call__(self, x, logits, *, trace=False):
        if (not self.gu._plan.value or x.device != self.gu.device or logits.device != x.device
                or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.ndim != 2
                or x.shape[1] != 2048 or not 1 <= len(x) <= 65535
                or logits.shape != (len(x),self.gu.experts) or not logits.is_floating_point()):
            raise ValueError("expected BF16 tokens [T,2048] and router logits [T,E]")
        with torch.cuda.device(x.device):
            ids = torch.argsort(logits, descending=True, stable=True)[:, :8].contiguous()
            weights = logits.float().gather(1,ids).softmax(-1)
            experts, order = ids.flatten().sort(stable=True)
            edges = torch.arange(self.gu.experts+1, device=x.device)
            offsets = torch.searchsorted(experts, edges, out_int32=True)
            inverse = torch.argsort(order).int()
            a, s = self._transform(x, False)
            rows = order//8
            gu = self.gu(a[rows], s[rows], offsets)
            aq, sq = self._transform(gu, True)
            down = self.down(aq, sq, offsets)
            result = torch.empty_like(x, dtype=torch.float32)
            _check(self.lib, self.lib.rcptc_combine(down.data_ptr(), inverse.data_ptr(),
                   weights.data_ptr(), result.data_ptr(), len(x), torch.cuda.current_stream().cuda_stream))
            if trace:
                return result, (ids, offsets, order, weights, a, s, gu, aq, sq, down)
            return result

    def close(self):
        self.down.close()
        self.gu.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
