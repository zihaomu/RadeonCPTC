"""Short-query control for comparisons of single-row decode and batched verification."""
from contextvars import ContextVar
import torch.nn.functional as F

uniform = ContextVar('uniform', default=False)
ordered_qsa = ContextVar('ordered_qsa', default=False)
bf16_index = ContextVar('bf16_index', default=False)


def linear(x, weight):
    # Keep the GEMM shape fixed for all short verifier lengths, including greedy.
    if uniform.get() and 0<x.shape[0]<16 and x.ndim==2:
        y = F.pad(x, (0, 0, 0, 16-len(x)))
        return F.linear(y, weight)[:len(x)]
    return F.linear(x, weight)
