"""Minimal ROCm PyTorch binding for inference on pre-sorted Qwen4 MoE rows."""
import ctypes as ct
import os

import torch


def _library(path):
    lib = ct.CDLL(os.fspath(path))
    p, u, z = ct.c_void_p, ct.c_uint32, ct.c_size_t
    for name, result, args in (
        ("load_host", ct.c_int, [ct.c_char_p,p,z,p,z]),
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


def pack(paths, library="librcptc_hip.so"):
    """Load one RCPTC4 matrix per expert into CPU tensors in device layout."""
    paths = list(paths)
    if not 1 <= len(paths) <= 256:
        raise ValueError("expected 1 to 256 expert files")
    lib = _library(library)
    words = torch.empty((len(paths), 65536), dtype=torch.int32, device="cpu")
    scales = torch.empty((len(paths), 2050), dtype=torch.float32, device="cpu")
    for i, path in enumerate(paths):
        try:
            _check(lib, lib.rcptc_load_host(os.fsencode(path), words[i].data_ptr(), 65536,
                                           scales[i].data_ptr(), 2050))
        except RuntimeError as exc:
            raise ValueError(f"Invalid CPTC4 expert {path}") from exc
    return words, scales


class RoutedDown:
    """Use as a context manager. Device offsets must be a valid prefix sum."""

    def __init__(self, paths, device="cuda", library="librcptc_hip.so"):
        if not torch.version.hip:
            raise RuntimeError("ROCm PyTorch required")
        self.lib = _library(library)
        words, scales = pack(paths, library)
        self.experts = len(words)
        self._plan = ct.c_void_p()
        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
            self._words = words.to(self.device)
            self._scales = scales.to(self.device)
            _check(self.lib, self.lib.rcptc_create(ct.byref(self._plan), 2048, 256,
                   self.experts, None, self._words.data_ptr(), self._scales.data_ptr()))

    def allocate(self, rows):
        """Preallocate an output and scratch pair for a fixed routed batch size."""
        if not self._plan.value or not 1 <= rows <= 1048576:
            raise ValueError("invalid plan or row count")
        size = self.lib.rcptc_workspace_size(self._plan, rows)
        return (torch.empty((rows,2048), device=self.device, dtype=torch.bfloat16),
                torch.empty(size, device=self.device, dtype=torch.uint8))

    def __call__(self, x, scales, offsets, buffers=None):
        """Enqueue on the current stream. Inputs are already sorted and quantized."""
        if not self._plan.value or x.ndim != 2 or not 1 <= x.size(0) <= 1048576:
            raise ValueError("invalid plan or input")
        m = x.size(0)
        out, scratch = self.allocate(m) if buffers is None else buffers
        size = self.lib.rcptc_workspace_size(self._plan, m)
        items = ((x, torch.int8, (m,256)), (scales, torch.float32, (m,2)),
                 (offsets, torch.int32, (self.experts+1,)),
                 (out, torch.bfloat16, (m,2048)), (scratch, torch.uint8, (size,)))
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
