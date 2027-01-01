from __future__ import annotations

from pathlib import Path

import numpy as np

from seamprep.mesh import (
    MeshInput,
    apply_transform,
    load_mesh,
    preprocess_mesh,
    scale_rotate_matrix,
    transform_and_normalize,
)

EXTENSIONS = {".glb", ".gltf", ".obj", ".ply", ".npz"}


def load_labeled_mesh(path: Path) -> MeshInput:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "seams" not in archive:
                raise ValueError("no 'seams' array")
            return preprocess_mesh(archive["vertices"], archive["triangles"], seam_edges=archive["seams"],
                                   original_edges=archive["edges"] if "edges" in archive else None)
    vertices, faces, uvs = load_mesh(str(path))
    if uvs is None:
        raise ValueError("no UVs")
    return preprocess_mesh(vertices, faces, uvs)


def load_folder(
    folder: str | Path, max_edges: int, max_seam_fraction: float
) -> list[tuple[Path, MeshInput]]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no such folder: {folder}")
    examples = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS):
        try:
            mesh = load_labeled_mesh(path)
            seam_fraction = float(mesh.is_seam.mean()) if mesh.is_seam is not None else 0.0
            if len(mesh.edges) > max_edges:
                raise ValueError(f"{len(mesh.edges):,} edges, limit is {max_edges:,}")
            if seam_fraction == 0:
                raise ValueError("no seams")
            if seam_fraction > max_seam_fraction:
                raise ValueError(f"{seam_fraction:.0%} of edges are seams, which looks like a broken unwrap")
        except Exception as error:
            print(f"skipped {path.relative_to(folder)}: {error}", flush=True)
            continue
        examples.append((path, mesh))
    return examples


def random_pose(mesh: MeshInput, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    angles = (rng.random(3) * 2 - 1) * np.pi
    scale = rng.uniform(0.95, 1.05, 3)
    vertices, transform = transform_and_normalize(mesh.vertices, scale_rotate_matrix(angles, scale))
    edges = apply_transform(mesh.edges.reshape(-1, 3), transform).reshape(-1, 6)
    return edges.astype(np.float32), vertices.astype(np.float32)
