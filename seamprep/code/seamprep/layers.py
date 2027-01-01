from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Linear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.weight.to(x.dtype), bias)


def rms_norm(
    x: torch.Tensor, scale: torch.Tensor | float = 1.0, eps: float = 1e-6
) -> torch.Tensor:
    full = x.float()
    normalized = full * torch.rsqrt(full.square().mean(dim=-1, keepdim=True) + eps)
    if isinstance(scale, torch.Tensor):
        normalized = normalized * scale.float()
    elif scale != 1.0:
        normalized = normalized * scale
    return normalized.to(x.dtype)


def rms_norm_per_head(x: torch.Tensor, head_scales: torch.Tensor) -> torch.Tensor:
    return rms_norm(x, head_scales[:, None])


def swiglu(x: torch.Tensor) -> torch.Tensor:
    values, gate = x.chunk(2, dim=-1)
    return values * F.silu(gate)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.scale, self.eps)


class TimeWaves(nn.Module):
    def __init__(self, num_waves: int, lowest: float = 0.01, highest: float = 10.0):
        super().__init__()
        self.register_buffer(
            "frequencies",
            torch.linspace(lowest, highest, num_waves, device="cpu"),
            persistent=False,
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        angles = time.float().outer(self.frequencies.float())
        return (angles.cos() * math.sqrt(2)).to(time.dtype)


class PositionWaves(nn.Module):
    def __init__(self, num_freqs: int = 8, input_dim: int = 3):
        super().__init__()
        self.register_buffer(
            "frequencies",
            2.0 ** torch.arange(num_freqs, dtype=torch.float32, device="cpu"),
            persistent=False,
        )
        self.out_dim = input_dim * (2 * num_freqs + 1)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        angles = (positions[..., None] * self.frequencies).view(*positions.shape[:-1], -1)
        return torch.cat((positions, angles.sin(), angles.cos()), dim=-1)


def attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    queries, keys, values = (x.transpose(0, 1)[None] for x in (queries, keys, values))
    num_queries, head_dim = queries.shape[2:]
    # Long RDNA3 sequences run much faster with each head's tokens packed together.
    if (torch.version.hip and queries.is_cuda and queries.dtype in (torch.float16, torch.bfloat16)
            and num_queries >= 4096 and head_dim == 64
            and torch.cuda.get_device_properties(queries.device).gcnArchName.startswith("gfx11")):
        queries, keys, values = queries.contiguous(), keys.contiguous(), values.contiguous()
    return F.scaled_dot_product_attention(queries, keys, values, scale=scale)[0].transpose(0, 1)


def farthest_point_sample(
    points: torch.Tensor, num_samples: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    points = points.float()
    newest = torch.randint(len(points), (1,), device=points.device, generator=generator)
    picked = newest.new_empty(num_samples)
    distance_to_picked = points.new_full((len(points),), float("inf"))
    for i in range(num_samples):
        picked[i] = newest[0]
        distance_to_newest = (points - points[newest]).square().sum(-1)
        distance_to_picked = torch.minimum(distance_to_picked, distance_to_newest)
        newest = distance_to_picked.argmax(dim=0, keepdim=True)
    return picked
