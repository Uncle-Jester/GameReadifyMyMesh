"""Polygon-aware PLY validation; no automatic repairs or vertex welding."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from plyfile import PlyData


def validate(path):
    data = PlyData.read(path)
    vertices = np.column_stack([data['vertex'][k] for k in ('x','y','z')])
    faces = [list(map(int, f)) for f in data['face']['vertex_indices']]
    if not len(vertices) or not faces or not np.isfinite(vertices).all():
        raise ValueError('Empty or nonfinite mesh')
    edges, adjacency = Counter(), defaultdict(set)
    degenerate = 0
    for face in faces:
        if min(face) < 0 or max(face) >= len(vertices):
            raise ValueError('Face index out of bounds')
        p = vertices[face].astype(float)
        area = np.linalg.norm(np.cross(p[1:-1]-p[0], p[2:]-p[0]), axis=1).sum()/2
        degenerate += len(set(face)) != len(face) or area <= 1e-14
        for a,b in zip(face, face[1:]+face[:1]):
            edges[tuple(sorted((a,b)))] += 1
            adjacency[a].add(b); adjacency[b].add(a)
    visited=set(); components=0
    for vertex in adjacency:
        if vertex in visited: continue
        components+=1; stack=[vertex]
        while stack:
            v=stack.pop()
            if v in visited: continue
            visited.add(v); stack.extend(adjacency[v]-visited)
    return {'vertices':len(vertices),'faces':len(faces),
            'quad_percent':100*sum(len(f)==4 for f in faces)/len(faces),
            'face_degree_counts':dict(Counter(map(len,faces))),
            'degenerate_faces':int(degenerate), 'boundary_edges':sum(n==1 for n in edges.values()),
            'nonmanifold_edges':sum(n>2 for n in edges.values()),
            'connected_components':components, 'unused_vertices':len(vertices)-len(visited),
            'note':'Edge incidence only; does not certify vertex manifoldness, self-intersections, fidelity or thin-feature preservation.'}

if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('--output'); args=ap.parse_args()
    result=validate(args.mesh); text=json.dumps(result,indent=2)
    print(text)
    if args.output: Path(args.output).write_text(text+'\n')
