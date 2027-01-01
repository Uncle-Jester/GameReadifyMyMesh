from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import trimesh

XYZ_RESOLUTION = 2**16
UV_RESOLUTION = 2**16
MODEL_EXTENT = 0.95  # meshes are scaled to fill [-MODEL_EXTENT, MODEL_EXTENT]


@dataclass
class MeshInput:

    edges: np.ndarray  # [E, 6] float32, endpoints in model space
    vertices: np.ndarray  # [V, 3] float32, mesh vertices in model space
    faces: np.ndarray  # [F, 3] int64
    # Seam labels from the input UVs or marked edges, or None if it has neither.
    is_seam: np.ndarray | None  # [E] bool
    # Input vertex pairs behind each edge. Triangulation diagonals have none.
    source_edges: list[list[list[int]]]


def load_mesh(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    scene = trimesh.load(path, force="scene")
    vertices, faces, uvs = [], [], []
    offset = 0
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        geometry = scene.geometry[geometry_name]
        if not isinstance(geometry, trimesh.Trimesh):
            continue
        mesh = trimesh.Trimesh(geometry.vertices, geometry.faces, process=False, validate=False)
        mesh.apply_transform(transform)
        vertices.append(np.asarray(mesh.vertices))
        faces.append(np.asarray(mesh.faces) + offset)
        uv = getattr(geometry.visual, "uv", None)
        uvs.append(None if uv is None else np.asarray(uv))
        offset += len(mesh.vertices)

    if not vertices:
        raise ValueError(f"no triangle geometry in {path}")
    has_uv = all(u is not None and len(u) == len(v) for u, v in zip(uvs, vertices))
    return (
        np.concatenate(vertices),
        np.concatenate(faces),
        np.concatenate(uvs)[:, :2] if has_uv else None,
    )


def normalize_vertices(vertices: np.ndarray):
    lowest, highest = vertices.min(axis=0), vertices.max(axis=0)
    center = (lowest + highest) / 2
    factor = 2 * MODEL_EXTENT / (highest - lowest).max()
    return (vertices - center) * factor, center, factor


def scale_rotate_matrix(angles: np.ndarray, scale: np.ndarray) -> np.ndarray:
    (cx, cy, cz), (sx, sy, sz) = np.cos(angles), np.sin(angles)
    turn_x = np.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]])
    turn_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    turn_z = np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = turn_z @ turn_y @ turn_x @ np.diag(scale)
    return matrix


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((len(points), 1), points.dtype)], axis=-1)
    return (homogeneous @ transform.T)[:, :3]


def transform_and_normalize(vertices: np.ndarray, transform: np.ndarray):
    out, center, factor = normalize_vertices(apply_transform(vertices, transform))
    full_transform = transform.copy()
    full_transform[:3, 3] -= center * factor
    full_transform[:3, :3] *= factor
    return out, full_transform


def weld_vertices(vertices: np.ndarray):
    cells = np.floor((vertices + 1) * 0.5 * XYZ_RESOLUTION).astype(np.int64)
    keys = (cells[:, 0] * XYZ_RESOLUTION + cells[:, 1]) * XYZ_RESOLUTION + cells[:, 2]
    _, first, ids = np.unique(keys, return_index=True, return_inverse=True)
    return ((cells[first] + 0.5) / XYZ_RESOLUTION * 2 - 1).astype(np.float32), ids


class WeldedEdges:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices, self.ids = weld_vertices(vertices)
        welded = self.ids[faces]
        order = np.argsort(welded, axis=1)
        welded = np.take_along_axis(welded, order, axis=1)
        keep = (welded[:, 0] < welded[:, 1]) & (welded[:, 1] < welded[:, 2])
        corners = np.take_along_axis(faces, order, axis=1)[keep]
        # Every triangle side as input vertices, ordered by welded id so that
        # matching sides of neighboring triangles line up.
        self._sides = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [0, 2]]])
        self._keys, self._first, self._side_edge, self._side_count = np.unique(
            self._pair_keys(self._sides), return_index=True, return_inverse=True, return_counts=True
        )

    def __len__(self) -> int:
        return len(self._keys)

    def _pair_keys(self, pairs: np.ndarray) -> np.ndarray:
        welded = np.sort(self.ids[pairs], axis=1)
        return welded[:, 0] * len(self.vertices) + welded[:, 1]

    @property
    def endpoints(self) -> np.ndarray:
        return self.vertices[np.stack(np.divmod(self._keys, len(self.vertices)), axis=1)]

    @property
    def is_boundary(self) -> np.ndarray:
        return self._side_count == 1

    def find(self, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        keys = self._pair_keys(pairs)
        index = np.searchsorted(self._keys, keys).clip(max=len(self) - 1)
        return index, self._keys[index] == keys

    def uv_is_split(self, uv: np.ndarray) -> np.ndarray:
        side_uv = np.floor(uv * UV_RESOLUTION).astype(np.int32)[self._sides]
        differs = (side_uv != side_uv[self._first[self._side_edge]]).any(axis=(1, 2))
        out = np.zeros(len(self), bool)
        out[self._side_edge[differs]] = True
        return out


def _validated_triangles(vertices, faces) -> tuple[np.ndarray, np.ndarray]:
    vertices, raw_faces = np.asarray(vertices, dtype=np.float32), np.asarray(faces)
    faces = raw_faces.astype(np.int64)
    if not np.array_equal(raw_faces, faces):
        raise ValueError("faces must contain integer indices")
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("empty mesh")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices must be finite [V,3]")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("faces must be valid triangle indices; supply triangulation explicitly")
    if np.ptp(vertices, axis=0).max() <= 0:
        raise ValueError("mesh has zero extent")
    return vertices, faces


def _validated_pairs(pairs, n_vertices: int, name: str) -> np.ndarray:
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.size == 0:
        return np.empty((0, 2), np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.min() < 0 or pairs.max() >= n_vertices:
        raise ValueError(f"{name} must be valid [N,2] vertex indices")
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError(f"{name} contains self edges")
    return np.unique(np.sort(pairs, axis=1), axis=0)


def preprocess_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
    original_edges: np.ndarray | None = None,
    seam_edges: np.ndarray | None = None,
) -> MeshInput:
    vertices, faces = _validated_triangles(vertices, faces)
    if original_edges is None:
        original_edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]])
    original_edges = _validated_pairs(original_edges, len(vertices), "original_edges")
    if len(original_edges) == 0:
        raise ValueError("original_edges is empty")

    vertices, _, _ = normalize_vertices(vertices)
    welded = WeldedEdges(vertices, faces)
    if len(welded) == 0:
        raise ValueError("mesh has no non-degenerate edges")

    source_edges = [[] for _ in range(len(welded))]
    index, found = welded.find(original_edges)
    for i, pair in zip(index[found].tolist(), original_edges[found].tolist()):
        source_edges[i].append(pair)

    is_seam = None
    if seam_edges is not None:
        index, found = welded.find(_validated_pairs(seam_edges, len(vertices), "seam_edges"))
        is_seam = welded.is_boundary
        is_seam[index[found]] = True
    elif uvs is not None:
        uvs = np.asarray(uvs, np.float32)
        if uvs.ndim != 2 or uvs.shape[1] < 2 or len(uvs) != len(vertices) or not np.isfinite(uvs).all():
            raise ValueError("uvs must be finite [V,2]")
        is_seam = welded.is_boundary | welded.uv_is_split(uvs[:, :2])

    vertices, transform = transform_and_normalize(vertices, scale_rotate_matrix([0, -np.pi, 0], [1, 1, 1]))
    edges = apply_transform(welded.endpoints.reshape(-1, 3), transform).reshape(-1, 6)
    return MeshInput(
        edges=edges.astype(np.float32),
        vertices=vertices.astype(np.float32),
        faces=faces,
        is_seam=is_seam,
        source_edges=source_edges,
    )


SURFACE_POOL = 249856


def sample_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_points: int = 40960,
    shell_chance: float = 0.3,
    position_noise: float = 0.02,
    normal_noise: float = 0.03,
    seed: int | None = None,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    points, face_idx = trimesh.sample.sample_surface(mesh, SURFACE_POOL, seed=rng.integers(2**31))
    surface = np.concatenate([points, mesh.face_normals[face_idx]], axis=1).astype(np.float32)

    if rng.random() < shell_chance:
        shell_thickness = rng.choice([1 / 128, 1 / 256, 1 / 512, 1 / 768])
        half = num_points // 2
        outer = surface[rng.choice(SURFACE_POOL, half, replace=False)]
        inner = surface[rng.choice(SURFACE_POOL, half, replace=False)]
        inner[:, 3:] *= -1
        outer[:, :3] += outer[:, 3:] * shell_thickness * 0.5
        inner[:, :3] += inner[:, 3:] * shell_thickness * 0.5
        surface = np.concatenate([outer, inner])
    else:
        surface = surface[rng.choice(SURFACE_POOL, num_points, replace=False)]

    surface[:, :3] += rng.standard_normal((len(surface), 3)).astype(np.float32) * position_noise
    surface[:, 3:] += rng.standard_normal((len(surface), 3)).astype(np.float32) * normal_noise
    surface[:, 3:] /= np.linalg.norm(surface[:, 3:], axis=-1, keepdims=True) + 1e-6
    return torch.from_numpy(surface)
