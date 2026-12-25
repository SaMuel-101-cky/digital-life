"""CUDA kernels for per-tensor E4M3 activation quantization on Ada."""
import torch
import triton
import triton.language as tl


@triton.jit
def _maxima(X, MAX, N: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + pos, pos < N, 0.).to(tl.float32)
    tl.store(MAX + tl.program_id(0), tl.max(tl.abs(x), 0))


@triton.jit
def _pack(X, SCALE, OUT, N: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + pos, pos < N, 0.).to(tl.float32)
    tl.store(OUT + pos, tl.clamp(x / tl.load(SCALE), -448., 448.), pos < N)


def pack(x):
    x = x.contiguous()
    n = x.numel()
    blocks = triton.cdiv(n, 4096)
    maxima = torch.empty(blocks, device=x.device, dtype=torch.float32)
    _maxima[(blocks,)](x, maxima, n, 4096)
    scale = maxima.amax().clamp_min_(1e-8).div_(448).reshape(1)
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _pack[(blocks,)](x, scale, out, n, 4096)
    return out, scale
