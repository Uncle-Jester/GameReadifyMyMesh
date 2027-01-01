from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from seamprep.model import SeamModel
from seamprep.layers import Linear

LORA_TARGETS = {
    "attn": ("to_qk", "to_v", "attn_out"),
    "attn+mlp": ("to_qk", "to_v", "attn_out", "to_mlp", "mlp_out"),
}
LORA_DOWN, LORA_UP = ".lora_down", ".lora_up"


class LoRALinear(Linear):
    def __init__(self, base: Linear, rank: int, scale: float):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.scale = scale
        self.lora_down = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_up = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        correction = F.linear(F.linear(x, self.lora_down.to(x.dtype)), self.lora_up.to(x.dtype))
        return super().forward(x) + correction * self.scale


def _block_names(model: SeamModel, last_n: int | None) -> list[str]:
    transformer = model.transformer
    names = [f"transformer.multi_blocks.{i}" for i in range(len(transformer.multi_blocks))]
    names += [f"transformer.fused_blocks.{i}" for i in range(len(transformer.fused_blocks))]
    if last_n is None:
        return names
    if not 1 <= last_n <= len(names):
        raise ValueError(f"last_n must be between 1 and {len(names)}")
    return names[-last_n:]


def _is_inside(name: str, parts: list[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in parts)


def full_part_names(model: SeamModel, parts: list[str]) -> list[str]:
    known = {name for name, _ in model.named_modules() if name}
    full_names = []
    for part in parts:
        head, _, tail = part.rpartition(".")
        first, is_range, last = tail.partition("-")
        if is_range and first.isdigit() and last.isdigit():
            names = [f"{head}.{i}" for i in range(int(first), int(last) + 1)]
        else:
            names = [part]
        for name in names:
            full = name if name in known else f"transformer.{name}"
            if full not in known:
                raise ValueError(f"no such model part: {name}")
            full_names.append(full)
    return full_names


def choose_trainable(
    model: SeamModel,
    strategy: str,
    *,
    last_n: int | None = None,
    freeze: list[str] | None = None,
    rank: int = 8,
    alpha: float = 8.0,
    lora_targets: str = "attn+mlp",
) -> dict[str, nn.Parameter]:
    if strategy == "last_n":
        if last_n is None:
            raise ValueError("the last_n strategy needs last_n")
        parts = _block_names(model, last_n) + ["transformer.final"]
        for name, p in model.named_parameters():
            p.requires_grad_(_is_inside(name, parts))
    elif strategy == "freeze":
        if not freeze:
            raise ValueError("the freeze strategy needs at least one part to freeze")
        parts = full_part_names(model, freeze)
        for name, p in model.named_parameters():
            p.requires_grad_(not _is_inside(name, parts))
    elif strategy == "lora":
        if rank < 1:
            raise ValueError("rank must be at least 1")
        model.requires_grad_(False)
        blocks = _block_names(model, last_n)
        for name, module in list(model.named_modules()):
            parent, _, leaf = name.rpartition(".")
            if leaf in LORA_TARGETS[lora_targets] and _is_inside(name, blocks):
                setattr(model.get_submodule(parent), leaf, LoRALinear(module, rank, alpha / rank))
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("nothing left to train")
    return params


def save_trained(path: str | Path, params: dict[str, nn.Parameter], info: dict) -> None:
    path = Path(path)
    unfinished = path.with_suffix(".unfinished")
    save_file({name: p.detach().cpu().contiguous() for name, p in params.items()}, str(unfinished),
              metadata={"finetune": json.dumps(info)})
    unfinished.replace(path)


def copy_into(params: dict[str, nn.Parameter], values: dict[str, torch.Tensor]) -> None:
    if params.keys() != values.keys():
        raise ValueError("the saved tensors do not match the trainable parameters")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(values[name])


def load_trained(path: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    with safe_open(str(path), "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, json.loads(f.metadata()["finetune"])


def merge_trained(
    state: dict[str, torch.Tensor],
    trained: dict[str, torch.Tensor],
    info: dict,
    strength: float = 1.0,
) -> None:
    for name, value in trained.items():
        if name.endswith(LORA_UP):
            continue
        if name.endswith(LORA_DOWN):
            layer = name[: -len(LORA_DOWN)]
            change = trained[layer + LORA_UP] @ value * (info["alpha"] / info["rank"])
            name = layer + ".weight"
        else:
            change = value - state[name]
        state[name] = state[name] + strength * change
