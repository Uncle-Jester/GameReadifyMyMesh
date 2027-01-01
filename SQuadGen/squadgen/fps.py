"""Deterministic single-cloud FPS fallback; torch-cluster remains preferred."""
import math
import torch


def fps(pos, batch, ratio, random_start=False):
    try:
        from torch_cluster import fps as compiled_fps
    except ModuleNotFoundError as error:
        if error.name != "torch_cluster":
            raise
        compiled_fps = None
    if compiled_fps is not None:
        return compiled_fps(pos, batch, ratio=ratio, random_start=random_start)
    if random_start or batch.ndim != 1 or len(batch) != len(pos) or torch.any(batch != 0):
        raise ValueError("Fallback FPS supports one cloud and random_start=False")
    count = math.ceil(len(pos) * ratio)
    if not 0 < count <= len(pos):
        raise ValueError("FPS count must be between 1 and the number of points")
    selected = torch.empty(count, dtype=torch.long, device=pos.device)
    distance = torch.full((len(pos),), float('inf'), dtype=pos.dtype, device=pos.device)
    current = torch.zeros((), dtype=torch.long, device=pos.device)
    for i in range(count):
        selected[i] = current
        distance = torch.minimum(distance, (pos - pos[current]).square().sum(-1))
        current = distance.argmax()
    return selected
