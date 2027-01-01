from pathlib import Path

import numpy as np
import torch
import trimesh
from seamprep import SeamPipeline, preprocess_mesh


weights = Path(__file__).resolve().parents[1] / "seamprep/checkpoints/night"
mesh = trimesh.creation.icosphere(subdivisions=2)
sample = preprocess_mesh(mesh.vertices, mesh.faces)
pipe = SeamPipeline.from_pretrained(weights, device="cuda")
prediction = pipe.predict_layout(sample, steps=4, precision="bf16", seed=0)
scores = prediction.scores
if scores.shape != (len(sample.edges),) or not np.isfinite(scores).all():
    raise RuntimeError("SeamPrep returned missing or nonfinite edge scores")
print(f"SeamPrep BF16 on {torch.cuda.get_device_name()}: {len(scores)} finite edge scores")
