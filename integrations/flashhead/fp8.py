"""Experimental per-tensor E4M3 GEMM for torch 2.7 CUDA without vLLM."""
import torch
from torch import nn


def quantize(x):
    scale = x.abs().amax().float().clamp_min(1e-8).reshape(1) / 448
    return (x.float() / scale).clamp_(-448, 448).to(torch.float8_e4m3fn), scale


class FP8Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        weight, scale = quantize(linear.weight.detach())
        self.register_buffer("packed", weight.t(), persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x):
        if x.numel() // x.shape[-1] < 256 or x.dtype != torch.bfloat16:
            return self.linear(x)
        from .pack import pack
        data, scale = pack(x.reshape(-1, x.shape[-1]))
        out = torch._scaled_mm(data, self.packed, scale_a=scale, scale_b=self.scale,
                               bias=self.linear.bias, out_dtype=x.dtype, use_fast_accum=True)
        return out.reshape(*x.shape[:-1], -1)


def enable_fp8(model):
    count = 0
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Linear) and "blocks." in name and all(d % 16 == 0 for d in layer.weight.shape):
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, FP8Linear(layer))
            count += 1
    return count
