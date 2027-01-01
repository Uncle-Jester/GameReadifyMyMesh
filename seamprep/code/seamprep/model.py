from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from seamprep.layers import (
    Linear,
    PositionWaves,
    RMSNorm,
    TimeWaves,
    attention,
    farthest_point_sample,
    rms_norm,
    rms_norm_per_head,
    swiglu,
)

# Attributes such as to_qk or attn_gate are the tensor names inside model.safetensors.
# Renaming one makes every existing checkpoint unreadable.

NUM_TOKEN_TYPES = 2  # edges, surface


@dataclass
class SeamConfig:
    num_heads: int = 16
    head_dim: int = 64
    mlp_mult: float = 4.0
    multi_stream_layers: int = 4
    fused_layers: int = 28
    mapping_dim: int = 768
    time_fourier_dim: int = 256
    fourier_freqs: int = 8
    num_latents: int = 1024
    condition_dim: int = 1024
    condition_heads: int = 8
    condition_layers: int = 8
    point_feats: int = 3
    face_count_control: bool = True
    point_size: int = 40960

    @property
    def model_dim(self) -> int:
        return self.num_heads * self.head_dim

    @classmethod
    def from_json(cls, path: str | Path) -> SeamConfig:
        return cls(**json.loads(Path(path).read_text()))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


class SelfAttentionLayer(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, hidden_dim: int):
        super().__init__()
        dim = num_heads * head_dim
        self.q_scales = nn.Parameter(torch.ones(num_heads))
        self.to_qkv = Linear(dim, dim * 3)
        self.qk_bias = nn.Parameter(torch.zeros(2, num_heads, head_dim))
        self.attn_to_out = Linear(dim, dim)
        self.attn_gate = nn.Parameter(torch.zeros(dim))
        self.to_ff = Linear(dim, hidden_dim * 2)
        self.ff_to_out = Linear(hidden_dim, dim)
        self.ff_gate = nn.Parameter(torch.zeros(dim))
        self.num_heads, self.head_dim = num_heads, head_dim

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        projected = self.to_qkv(tokens).unflatten(-1, (3, self.num_heads, self.head_dim))
        queries_keys, values = projected[:, :2], projected[:, 2]
        queries_keys = queries_keys + self.qk_bias.to(queries_keys.dtype)
        queries, keys = rms_norm_per_head(queries_keys, self.q_scales).unbind(1)
        attended = attention(queries, keys, values).flatten(-2)
        tokens = tokens + rms_norm(self.attn_to_out(attended), self.attn_gate)
        hidden = swiglu(self.to_ff(tokens))
        return tokens + rms_norm(self.ff_to_out(hidden), self.ff_gate)


class CrossAttentionLayer(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, hidden_dim: int):
        super().__init__()
        dim = num_heads * head_dim
        self.q_scales = nn.Parameter(torch.ones(num_heads))
        self.to_q = Linear(dim, dim)
        self.to_kv = Linear(dim, dim * 2)
        self.attn_to_out = Linear(dim, dim)
        self.attn_gate = nn.Parameter(torch.zeros(dim))
        self.to_ff = Linear(dim, hidden_dim * 2)
        self.ff_to_out = Linear(hidden_dim, dim)
        self.ff_gate = nn.Parameter(torch.zeros(dim))
        self.num_heads, self.head_dim = num_heads, head_dim

    def forward(self, tokens: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        queries = self.to_q(tokens).unflatten(-1, (self.num_heads, self.head_dim))
        keys, values = self.to_kv(source).unflatten(-1, (2, self.num_heads, self.head_dim)).unbind(1)
        queries = rms_norm_per_head(queries, self.q_scales)
        keys = rms_norm_per_head(keys, self.q_scales)
        attended = attention(queries, keys, values).flatten(-2)
        tokens = tokens + rms_norm(self.attn_to_out(attended), self.attn_gate)
        hidden = swiglu(self.to_ff(tokens))
        return tokens + rms_norm(self.ff_to_out(hidden), self.ff_gate)


class SurfaceEncoder(nn.Module):
    def __init__(self, config: SeamConfig):
        super().__init__()
        self.num_latents = config.num_latents
        self.point_feats = config.point_feats
        dim, num_heads = config.condition_dim, config.condition_heads
        head_dim = dim // num_heads

        self.position_waves = PositionWaves(config.fourier_freqs, input_dim=3)
        self.cond_proj = Linear(self.position_waves.out_dim + config.point_feats, dim, bias=True)
        self.pc_feats_cross_attn = CrossAttentionLayer(num_heads, head_dim, dim * 3)
        self.pc_feats_transformer = nn.ModuleList(
            SelfAttentionLayer(num_heads, head_dim, dim * 3)
            for _ in range(config.condition_layers)
        )
        self.cond_post_norm = RMSNorm(dim)
        self.cond_dim_proj = Linear(dim, config.model_dim) if dim != config.model_dim else None
        self.face_count_proj = (
            nn.Sequential(Linear(1, dim, bias=True), nn.SiLU(), Linear(dim, dim, bias=True))
            if config.face_count_control
            else None
        )

    def forward(
        self,
        surface: torch.Tensor,
        face_count: int,
        dtype: torch.dtype = torch.bfloat16,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        positions, normals = surface[:, :3], surface[:, 3:]
        picked = farthest_point_sample(positions, self.num_latents, generator)
        picked_points = self.position_waves(positions[picked])
        all_points = self.position_waves(positions)
        if self.point_feats > 0:
            picked_points = torch.cat([picked_points, normals[picked]], dim=-1)
            all_points = torch.cat([all_points, normals], dim=-1)

        tokens = self.pc_feats_cross_attn(
            self.cond_proj(picked_points.to(dtype)), self.cond_proj(all_points.to(dtype))
        )
        for layer in self.pc_feats_transformer:
            tokens = layer(tokens)
        tokens = self.cond_post_norm(tokens)

        if self.face_count_proj is not None:
            count = torch.tensor([[float(face_count)]], device=surface.device)
            log_count = torch.log(count + 1.0) / math.log(1e5)
            tokens = torch.cat([self.face_count_proj(log_count.to(dtype)), tokens])

        if self.cond_dim_proj is not None:
            tokens = self.cond_dim_proj(tokens)
        return tokens


# ``time_features`` holds one row per token, describing the current flow time.
# ``attention_scale`` replaces the usual 1 / sqrt(head_dim).


class EdgeEmbedder(nn.Module):
    def __init__(self, model_dim: int, num_freqs: int):
        super().__init__()
        self.position_waves = PositionWaves(num_freqs, input_dim=3)
        self.proj = Linear(2 * self.position_waves.out_dim + 1, model_dim, bias=True)

    def forward(self, edges: torch.Tensor, noisy_labels: torch.Tensor) -> torch.Tensor:
        start, end = edges[:, :3], edges[:, 3:]
        return self.proj(
            torch.cat([self.position_waves(start), self.position_waves(end), noisy_labels], dim=-1)
        )


class FeedForwardPerType(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, time_dim: int, num_types: int):
        super().__init__()
        self.cond_to_scales = Linear(time_dim, dim * num_types, bias=True)
        self.cond_to_gates = Linear(time_dim, dim * num_types, bias=True)
        self.in_proj = Linear(dim, hidden_dim * 2 * num_types)
        self.out_proj = Linear(hidden_dim, dim * num_types)
        self.num_types = num_types

    def _apply_type(self, layer: Linear, token_type: int, x: torch.Tensor) -> torch.Tensor:
        weight = layer.weight.chunk(self.num_types)[token_type].type_as(x)
        bias = None if layer.bias is None else layer.bias.chunk(self.num_types)[token_type].type_as(x)
        return F.linear(x, weight, bias)

    def forward(
        self, tokens: torch.Tensor, time_features: torch.Tensor, token_counts: tuple[int, ...]
    ) -> torch.Tensor:
        outputs, gates = [], []
        groups = zip(rms_norm(tokens).split(token_counts), time_features.split(token_counts))
        for token_type, (group, group_time) in enumerate(groups):
            scaled = group * self._apply_type(self.cond_to_scales, token_type, group_time)
            hidden = swiglu(self._apply_type(self.in_proj, token_type, scaled))
            outputs.append(self._apply_type(self.out_proj, token_type, hidden))
            gates.append(self._apply_type(self.cond_to_gates, token_type, group_time))
        return tokens + rms_norm(torch.cat(outputs)) * torch.cat(gates)


class AttentionInput(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, time_dim: int):
        super().__init__()
        self.cond_to_scales = Linear(time_dim, dim, bias=True)
        self.to_qk = Linear(dim, num_heads * head_dim * 2, bias=True)
        self.to_v = Linear(dim, num_heads * head_dim)
        self.q_scales = nn.Parameter(torch.ones(num_heads))
        self.num_heads = num_heads

    def forward(
        self, tokens: torch.Tensor, time_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = F.rms_norm(tokens, tokens.shape[-1:]) * self.cond_to_scales(time_features)
        queries_keys = self.to_qk(normalized).unflatten(-1, (2, self.num_heads, -1))
        queries, keys = rms_norm_per_head(queries_keys, self.q_scales).unbind(1)
        values = self.to_v(normalized).unflatten(-1, (self.num_heads, -1))
        return queries, keys, values


class AttentionOutput(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, time_dim: int):
        super().__init__()
        self.cond_to_gates = Linear(time_dim, dim, bias=True)
        self.attn_out = Linear(num_heads * head_dim, dim)

    def forward(
        self, tokens: torch.Tensor, attended: torch.Tensor, time_features: torch.Tensor
    ) -> torch.Tensor:
        change = self.attn_out(attended)
        return tokens + F.rms_norm(change, change.shape[-1:]) * self.cond_to_gates(time_features)


class TimedAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, time_dim: int):
        super().__init__()
        self.pre = AttentionInput(dim, num_heads, head_dim, time_dim)
        self.post = AttentionOutput(dim, num_heads, head_dim, time_dim)

    def forward(
        self, tokens: torch.Tensor, time_features: torch.Tensor, attention_scale: float
    ) -> torch.Tensor:
        queries, keys, values = self.pre(tokens, time_features)
        attended = attention(queries, keys, values, attention_scale).flatten(-2)
        return self.post(tokens, attended, time_features)


class MultiStreamBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, head_dim: int, hidden_dim: int, time_dim: int, num_types: int
    ):
        super().__init__()
        self.attn = TimedAttention(dim, num_heads, head_dim, time_dim)
        self.mlp = FeedForwardPerType(dim, hidden_dim, time_dim, num_types)

    def forward(
        self,
        tokens: torch.Tensor,
        time_features: torch.Tensor,
        token_counts: tuple[int, ...],
        attention_scale: float,
    ) -> torch.Tensor:
        tokens = self.attn(tokens, time_features, attention_scale)
        return self.mlp(tokens, time_features, token_counts)


class FusedBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, hidden_dim: int):
        super().__init__()
        attention_dim = num_heads * head_dim
        self.scales = nn.Parameter(torch.ones(dim))
        self.qk_scales = nn.Parameter(torch.ones(num_heads))
        self.to_qk = Linear(dim, attention_dim * 2, bias=True)
        self.to_v = Linear(dim, attention_dim)
        self.to_mlp = Linear(dim, hidden_dim * 2)
        self.mlp_out = Linear(hidden_dim, dim)
        self.attn_out = Linear(attention_dim, dim)
        self.gates = nn.Parameter(torch.zeros(dim))
        self.num_heads = num_heads

    def forward(self, tokens: torch.Tensor, attention_scale: float) -> torch.Tensor:
        normalized = rms_norm(tokens, self.scales)
        queries_keys = self.to_qk(normalized).unflatten(-1, (2, self.num_heads, -1))
        queries, keys = rms_norm_per_head(queries_keys, self.qk_scales).unbind(1)
        values = self.to_v(normalized).unflatten(-1, (self.num_heads, -1))
        attended = attention(queries, keys, values, attention_scale).flatten(-2)
        change = self.mlp_out(swiglu(self.to_mlp(normalized))) + self.attn_out(attended)
        return tokens + rms_norm(change, self.gates)


class OutputLayer(nn.Module):
    def __init__(self, dim: int, out_dim: int, time_dim: int):
        super().__init__()
        self.out_proj = Linear(dim, out_dim, bias=True)
        self.cond_to_scales = Linear(time_dim, dim, bias=True)

    def forward(self, tokens: torch.Tensor, time_features: torch.Tensor) -> torch.Tensor:
        normalized = F.rms_norm(tokens, tokens.shape[-1:])
        return self.out_proj(normalized * self.cond_to_scales(time_features))


class EdgeTransformer(nn.Module):
    def __init__(self, config: SeamConfig):
        super().__init__()
        self.config = config
        self.grad_checkpointing = False
        dim, time_dim = config.model_dim, config.mapping_dim
        num_heads, head_dim = config.num_heads, config.head_dim
        hidden_dim = _round_up(int(dim * config.mlp_mult), 256)

        self.to_cond = nn.Sequential(
            TimeWaves(config.time_fourier_dim),
            Linear(config.time_fourier_dim, time_dim),
            nn.SiLU(),
        )
        self.edge_embedder = EdgeEmbedder(dim, config.fourier_freqs)
        self.multi_blocks = nn.ModuleList(
            MultiStreamBlock(dim, num_heads, head_dim, hidden_dim, time_dim, NUM_TOKEN_TYPES)
            for _ in range(config.multi_stream_layers)
        )
        self.fused_blocks = nn.ModuleList(
            FusedBlock(dim, num_heads, head_dim, hidden_dim) for _ in range(config.fused_layers)
        )
        self.final = OutputLayer(dim, 1, time_dim)

    def _run_block(self, block: nn.Module, tokens: torch.Tensor, *args) -> torch.Tensor:
        if self.grad_checkpointing and torch.is_grad_enabled() and (
            tokens.requires_grad or any(p.requires_grad for p in block.parameters())
        ):
            return checkpoint(block, tokens, *args, use_reentrant=False)
        return block(tokens, *args)

    def forward(
        self,
        edges: torch.Tensor,  # [E, 6]
        noisy_labels: torch.Tensor,  # [E, 1]
        time: torch.Tensor,  # [1]
        surface_tokens: torch.Tensor,  # [S, model_dim]
    ) -> torch.Tensor:
        dtype = surface_tokens.dtype
        token_counts = (len(edges), len(surface_tokens))
        attention_scale = 1.0 / self.config.head_dim

        edge_tokens = self.edge_embedder(edges, noisy_labels).to(dtype)
        tokens = torch.cat([edge_tokens, surface_tokens])
        time_features = self.to_cond(time).to(dtype).expand(sum(token_counts), -1)

        for block in self.multi_blocks:
            tokens = self._run_block(block, tokens, time_features, token_counts, attention_scale)
        for block in self.fused_blocks:
            tokens = self._run_block(block, tokens, attention_scale)
        return self.final(tokens, time_features)[: len(edges)]


class SeamModel(nn.Module):
    def __init__(self, config: SeamConfig | None = None):
        super().__init__()
        self.config = config or SeamConfig()
        self.surface_encoder = SurfaceEncoder(self.config)
        self.transformer = EdgeTransformer(self.config)

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | torch.device = "cpu") -> SeamModel:
        path = Path(path)
        with torch.device("meta"):
            model = cls(SeamConfig.from_json(path / "config.json"))
        weights = load_file(str(path / "model.safetensors"), device=str(device))
        model.load_state_dict({name: w.float() for name, w in weights.items()}, assign=True)
        return model.eval().to(device)

    def convert_weights(self, dtype: torch.dtype) -> None:
        for name, module in self.named_modules():
            # Edge coordinates are embedded in float32 whatever the dtype.
            if isinstance(module, Linear) and not name.startswith("transformer.edge_embedder"):
                module.to(dtype)

    def forward(
        self,
        edges: torch.Tensor,  # [E, 6]
        noisy_labels: torch.Tensor,  # [E]
        time: float,
        surface_tokens: torch.Tensor,  # [S, model_dim]
    ) -> torch.Tensor:
        time_tensor = surface_tokens.new_full((1,), float(time))
        velocity = self.transformer(edges, noisy_labels[:, None], time_tensor, surface_tokens)
        return velocity[:, 0].float()

    @torch.no_grad()
    def seam_probability(
        self,
        edges: torch.Tensor,  # [E, 6]
        surface_tokens: torch.Tensor,  # [S, model_dim]
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        noise = torch.randn(len(edges), device=edges.device, generator=generator)
        average_label = noise + self(edges, noise, 0.0, surface_tokens)
        return ((average_label + 1) / 2).clamp(0, 1)

    @torch.no_grad()
    def sample(
        self,
        edges: torch.Tensor,  # [E, 6]
        surface_tokens: torch.Tensor,  # [S, model_dim]
        steps: int = 50,
        generator: torch.Generator | None = None,
        progress_callback=None,
    ) -> torch.Tensor:
        labels = torch.randn(len(edges), device=edges.device, generator=generator)
        step_size = 1.0 / steps
        for step in range(steps):
            labels = labels + step_size * self(edges, labels, step * step_size, surface_tokens)
            if progress_callback is not None:
                progress_callback(step + 1, steps)
        return labels
