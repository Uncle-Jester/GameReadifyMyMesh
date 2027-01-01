from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from seamprep.mesh import MeshInput, sample_surface
from seamprep.model import SeamModel


def encode_mesh(
    model: SeamModel,
    vertices: np.ndarray,
    faces: np.ndarray,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    surface_noise: bool = True,
) -> tuple[torch.Tensor, torch.Generator]:
    device = next(model.parameters()).device
    options = {} if surface_noise else {"shell_chance": 0.0, "position_noise": 0.0, "normal_noise": 0.0}
    surface = sample_surface(vertices, faces, model.config.point_size, seed=seed, **options).to(device)
    generator = torch.Generator(device).manual_seed(seed)
    return model.surface_encoder(surface, len(faces), dtype, generator), generator


@dataclass
class SeamPrediction:
    scores: np.ndarray  # [E] flow output, near -1 or +1; > threshold means seam
    threshold: float

    @property
    def is_seam(self) -> np.ndarray:
        return self.scores > self.threshold


class SeamPipeline:
    def __init__(self, model: SeamModel, device: str | torch.device):
        self.model = model
        self.device = torch.device(device)
        self.dtype: torch.dtype | None = None

    @classmethod
    def from_pretrained(
        cls, path: str | Path, device: str | torch.device | None = None
    ) -> SeamPipeline:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(SeamModel.from_pretrained(path, device), device)

    def _set_precision(self, precision: str) -> torch.dtype:
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        if self.dtype is None:
            self.model.convert_weights(dtype)
            self.dtype = dtype
        elif self.dtype != dtype:
            raise ValueError("load a new pipeline to change the precision")
        return dtype

    @torch.no_grad()
    def predict_probabilities(
        self,
        mesh: MeshInput,
        draws: int = 4,
        seed: int = 0,
        surface_noise: bool = True,
        precision: str = "bf16",
    ) -> np.ndarray:
        if draws < 1:
            raise ValueError("draws must be at least 1")
        dtype = self._set_precision(precision)
        edges = torch.from_numpy(mesh.edges).to(self.device)
        total = 0.0
        for draw_seed in range(seed, seed + draws):
            tokens, generator = encode_mesh(self.model, mesh.vertices, mesh.faces, draw_seed, dtype, surface_noise)
            total = total + self.model.seam_probability(edges, tokens, generator)
        return (total / draws).cpu().numpy()

    @torch.no_grad()
    def predict_layout(
        self,
        mesh: MeshInput,
        steps: int = 50,
        threshold: float = 0.0,
        seed: int = 0,
        surface_noise: bool = True,
        precision: str = "bf16",
        progress_callback=None,
    ) -> SeamPrediction:
        if steps < 1 or not np.isfinite(threshold):
            raise ValueError("Invalid sampler options")
        dtype = self._set_precision(precision)
        tokens, generator = encode_mesh(self.model, mesh.vertices, mesh.faces, seed, dtype, surface_noise)
        edges = torch.from_numpy(mesh.edges).to(self.device)
        scores = self.model.sample(edges, tokens, steps, generator, progress_callback)
        return SeamPrediction(scores.cpu().numpy(), threshold)
