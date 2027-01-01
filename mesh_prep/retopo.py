import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import loops


class Surface:

    def __init__(self, mesh, angle):
        bm = bmesh.new()
        bm.from_mesh(mesh)
        # UV/normal splits are not real borders.
        size = max((max(v.co[i] for v in bm.verts)-min(v.co[i] for v in bm.verts)) for i in range(3))
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=size*1e-6)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.normal_update()
        self.angle = angle
        self.size = size
        self.area = sum(f.calc_area() for f in bm.faces)
        self.closed = all(e.is_manifold for e in bm.edges)
        self.clean = all(e.is_contiguous or e.is_boundary for e in bm.edges)
        self.bvh = BVHTree.FromBMesh(bm)
        self.normals = [f.normal.copy() for f in bm.faces]
        hard = [e for e in bm.edges if is_hard(e, angle)]
        at = {}
        for e in hard:
            for v in e.verts:
                at.setdefault(v, []).append(e)
        self.segments = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in hard]
        self.lines = None
        if hard:
            # Degenerate triangles make BVHTree a fast nearest-segment index.
            pts = [p for s in self.segments for p in s]
            self.lines = BVHTree.FromPolygons(pts, [(2*i, 2*i+1, 2*i+1) for i in range(len(hard))])
        self.corners = []
        for v, es in at.items():
            if len(es) != 2:
                self.corners.append(v.co.copy())
            else:
                a, b = (e.other_vert(v).co-v.co for e in es)
                if a.length and b.length and a.angle(b) < math.radians(180-45):
                    self.corners.append(v.co.copy())
        self.bm = bm
        clean = bpy.data.meshes.new("surface")
        bm.to_mesh(clean)
        self.arrays = triangles(clean)
        bpy.data.meshes.remove(clean)

    def free(self):
        self.bm.free()

    def on_line(self, co, limit):
        if not self.lines:
            return None
        hit = self.lines.find_nearest(co, limit)
        if hit[0] is None:
            return None
        a, b = self.segments[hit[2]]
        d = b-a
        return a + d*min(1, max(0, (co-a).dot(d)/max(d.length_squared, 1e-30)))


def is_hard(e, angle):
    return e.is_boundary or (len(e.link_faces) == 2 and e.calc_face_angle(0) > angle)


def face_normal(face, get):
    p = [get(i) for i in face]
    return (p[2]-p[0]).cross(p[-1]-p[1])


def corners_ok(face, get):
    # A negative corner sine indicates a fold.
    p = [get(i) for i in face]
    m = len(p)
    across = (p[2]-p[0]).cross(p[-1]-p[1])
    if across.length < 1e-20:
        return -1.
    across.normalize()
    worst = 1.
    for k in range(m):
        a, b = p[(k+1) % m]-p[k], p[k-1]-p[k]
        worst = min(worst, a.cross(b).dot(across)/max(a.length*b.length, 1e-30))
    return worst


def fit(mesh, surface, rounds=12, tags=None):
    # Tags mark corners with 2 and feature lines with 1.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    n = len(bm.verts)
    ring = [[e.other_vert(v).index for e in v.link_edges] for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    vf = [[f.index for f in v.link_faces] for v in bm.verts]
    local = [sum(e.calc_length() for e in v.link_edges)/max(1, len(v.link_edges)) for v in bm.verts]
    co = [v.co.copy() for v in bm.verts]
    # Rounded ridges have no hard line to hold them. Limit sliding where the mesh bends.
    slide = []
    for v in bm.verts:
        bend = max((e.calc_face_angle(0) for e in v.link_edges if len(e.link_faces) == 2), default=0)
        slide.append(.35*math.exp(-(bend/math.radians(14))**2))
    bm.free()
    corner, line = {}, set()
    if surface.lines:
        tree = KDTree(n)
        for i, p in enumerate(co):
            tree.insert(p, i)
        tree.balance()
        pairs = sorted((d, k, i) for k, c in enumerate(surface.corners) for _, i, d in tree.find_n(c, 4))
        taken = set()
        for d, k, i in pairs:
            if k in taken or i in corner or d > local[i]*.9:
                continue
            corner[i] = surface.corners[k]
            taken.add(k)
        # Walk the mesh edges that best trace each hard line between its samples.
        line = trace(surface, co, ring, local, tree, corner)

    def ok(i, new):
        for f in vf[i]:
            after = corners_ok(faces[f], lambda j: new if j == i else co[j])
            if after < .12 and after < corners_ok(faces[f], lambda j: co[j])+1e-6:
                return False
        return True

    for step in range(rounds):
        for i in range(n):
            if i in corner:
                goal = corner[i]
            elif i in line:
                near = [j for j in ring[i] if j in line or j in corner]
                p = sum((co[j] for j in near), Vector())/len(near) if len(near) == 2 else co[i]
                goal = surface.on_line(co[i].lerp(p, .5), 1e9)
            else:
                c = sum((co[j] for j in ring[i]), Vector())/len(ring[i]) if ring[i] else co[i]
                hit = surface.bvh.find_nearest(co[i].lerp(c, slide[i] if step < rounds-2 else 0))
                goal = hit[0] or co[i]
            for t in (1, .5, .2):
                p = co[i].lerp(goal, t)
                if ok(i, p):
                    co[i] = p
                    break
    # Release line vertices that would leave a folded quad behind.
    for _ in range(8):
        bad = [f for f in faces if corners_ok(f, lambda j: co[j]) < .03]
        if not bad:
            break
        for i in {i for f in bad for i in f if i not in corner and ring[i]}:
            c = sum((co[j] for j in ring[i]), Vector())/len(ring[i])
            hit = surface.bvh.find_nearest(c)
            if hit[0] and ok(i, hit[0]):
                co[i] = hit[0]
    # Whatever is still folded gets its neighbourhood evened out as a whole, feature lines included.
    folded = lambda k: corners_ok(faces[k], lambda j: co[j]) < 0
    for k in [k for k in range(len(faces)) if folded(k)]:
        for grow in (1, 2, 3, 4):
            if not folded(k):
                break
            patch = set(faces[k])
            for _ in range(grow):
                patch |= {j for i in patch for j in ring[i]}
            near = {f for i in patch for f in vf[i]}
            patch = [i for i in patch if i not in corner and ring[i]]
            before = sum(map(folded, near))
            keep = {i: co[i] for i in patch}
            for _ in range(8*grow):
                for i in patch:
                    hit = surface.bvh.find_nearest(sum((co[j] for j in ring[i]), Vector())/len(ring[i]))
                    co[i] = hit[0] or co[i]
            if sum(map(folded, near)) >= before:
                for i in patch:
                    co[i] = keep[i]
    # A corner lock or a narrow crease can defeat whole-patch smoothing.
    # Try small on-surface moves only on the remaining folded faces.
    bad = [k for k in range(len(faces)) if folded(k)]
    initial = len(bad)
    if tags is None and bad:
        anchors = {i: co[i].copy() for k in bad for i in faces[k]}
        for _ in range(4):
            changed = False
            for k in bad:
                if not folded(k):
                    continue
                face = faces[k]
                best = None
                for j,i in enumerate(face):
                    if local[i] <= 0:
                        continue
                    a,b = co[face[j-1]],co[face[(j+1)%len(face)]]
                    goals = [(a+b)*.5, sum((co[v] for v in ring[i]),Vector())/len(ring[i])]
                    if len(face)==4:
                        goals.append(a+b-co[face[(j+2)%4]])
                    # Near a concave corner the closest convex position can
                    # be across the diagonal rather than at its midpoint.
                    across = (a+b)*.5-co[i]
                    edge = (b-a).normalized()
                    across -= edge*across.dot(edge)
                    goals.append(co[i]+across.normalized()*(.49*local[i]))
                    for v in ring[i]:
                        step = (co[v]-co[i]).normalized()*(.49*local[i])
                        goals.extend((co[i]+step,co[i]-step))
                    before = {f: corners_ok(faces[f],co.__getitem__) for f in vf[i]}
                    normals = {f: face_normal(faces[f],co.__getitem__) for f,s in before.items() if s>0}
                    for goal in goals:
                        for t in (1.,.5,.25):
                            point = surface.bvh.find_nearest(co[i].lerp(goal,t))[0]
                            if point is None or (point-anchors[i]).length > .5*local[i]:
                                continue
                            def moved(v):
                                return point if v==i else co[v]
                            if corners_ok(face,moved) < .03:
                                continue
                            if any(corners_ok(faces[f],moved) < min(.12,s) for f,s in before.items()):
                                continue
                            # The corner test alone cannot detect an entire face
                            # turning over. Keep the orientation of healthy neighbours.
                            if any(n.dot(face_normal(faces[f],moved)) <= 0 for f,n in normals.items()):
                                continue
                            distance = (point-anchors[i]).length/local[i]
                            cost = (i in corner, i in line, distance)
                            if best is None or cost < best[0]:
                                best = cost,i,point
                if best:
                    _,i,co_i = best
                    co[i] = co_i
                    corner.pop(i,None)
                    line.discard(i)
                    changed = True
            if not changed:
                break
            bad = [k for k in bad if folded(k)]
    mesh.vertices.foreach_set("co", np.array(co, np.float32).ravel())
    mesh.update()
    if tags is not None:
        tags[list(line)] = 1
        tags[list(corner)] = 2
    return dict(folded=len(bad), repaired_folds=initial-len(bad), folded_faces=bad,
                corners=len(surface.corners), corners_snapped=len(corner), feature_vertices=len(line))


def trace(surface, co, ring, local, tree, corner):
    import heapq
    adj = {}
    key = lambda p: tuple(round(x/surface.size*1e5) for x in p)
    pos = {}
    for a, b in surface.segments:
        ka, kb = key(a), key(b)
        pos[ka], pos[kb] = a, b
        if ka != kb:
            adj.setdefault(ka, set()).add(kb)
            adj.setdefault(kb, set()).add(ka)
    ends = {key(c) for c in surface.corners}
    owner = {key(c): i for i, c in corner.items()}
    chains, seen = [], set()

    def walk(a, b):
        chain = [a, b]
        seen.add(frozenset((a, b)))
        while chain[-1] not in ends and chain[-1] != chain[0]:
            nxt = [k for k in adj[chain[-1]] if frozenset((chain[-1], k)) not in seen]
            if not nxt:
                break
            seen.add(frozenset((chain[-1], nxt[0])))
            chain.append(nxt[0])
        return chain
    for k in ends:
        for j in list(adj.get(k, ())):
            if frozenset((k, j)) not in seen:
                chains.append(walk(k, j))
    for k in adj:
        for j in list(adj[k]):
            if frozenset((k, j)) not in seen:
                chains.append(walk(k, j))
    found = set()
    for chain in chains:
        pts = [pos[k] for k in chain]
        length = sum((a-b).length for a, b in zip(pts, pts[1:]))
        tree_line = BVHTree.FromPolygons(pts, [(i, i+1, i+1) for i in range(len(pts)-1)])

        def off(i):
            return tree_line.find_nearest(co[i])[3]
        start = owner.get(chain[0], tree.find(pts[0])[1])
        if length < local[start]*.75:
            continue
        closed = chain[0] == chain[-1]
        # Break closed loops into thirds so that Dijkstra goes around.
        marks = [0]
        if closed or length > local[start]*6:
            parts = max(3, int(length/(local[start]*5)))
            total, want = 0, length/parts
            for i, (a, b) in enumerate(zip(pts, pts[1:]), 1):
                total += (a-b).length
                if total >= want*len(marks) and i < len(pts)-1 and len(marks) < parts:
                    marks.append(i)
        marks.append(len(pts)-1)
        stops = [start]+[tree.find(pts[i])[1] for i in marks[1:-1]]
        stops.append(start if closed else owner.get(chain[-1], tree.find(pts[-1])[1]))
        for a, b in zip(stops, stops[1:]):
            if a == b:
                continue
            dist, prev, heap = {a: 0}, {}, [(0, a)]
            while heap:
                d, i = heapq.heappop(heap)
                if i == b:
                    break
                if d > dist[i]:
                    continue
                for j in ring[i]:
                    o = off(j)
                    if o > 1.5*local[j]:
                        continue
                    nd = d+(co[i]-co[j]).length*(.15+(4*o/local[j])**2)
                    if nd < dist.get(j, 1e30):
                        dist[j], prev[j] = nd, i
                        heapq.heappush(heap, (nd, j))
            while b in prev:
                found.add(b)
                b = prev[b]
            found.add(a)
    return found-set(corner)


def quadriflow(ctx, obj, target, sharp, seed=0, tries=4, border=False):
    from . import geometry as geo
    source = obj.data
    # Blender rejects edges below an absolute 1e-4, so solve at a fixed size.
    co = geo.array(source.vertices, "co", 3, np.float32)
    middle, scale = (co.max(0)+co.min(0))/2, 100/max(np.ptp(co, axis=0).max(), 1e-12)
    source.vertices.foreach_set("co", ((co-middle)*scale).ravel())
    closest, ask = 1e9, target
    for _ in range(tries):
        obj.data = source.copy()
        geo.activate(ctx, obj)
        print(f"QuadriFlow requesting {max(8, round(ask))} faces, sharp={sharp}, seed={seed}", flush=True)
        if "FINISHED" not in bpy.ops.object.quadriflow_remesh(
                target_faces=max(8, round(ask)), use_preserve_sharp=sharp, use_preserve_boundary=border,
                use_mesh_symmetry=False, seed=seed):
            ask *= 1.07
            continue
        got = len(obj.data.polygons)
        if not got:
            return
        miss = abs(math.log(got/target))
        if miss < closest:
            closest = miss
            v = geo.array(obj.data.vertices, "co", 3, np.float32)
            obj.data.vertices.foreach_set("co", (v/scale+middle).ravel())
            obj.data.update()
            yield obj.data
        if miss < .04:
            return
        ask *= min(2.5, max(.4, target/got))


def quad_mesh(name, V, F):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(V.tolist(), [], F.tolist())
    if mesh.validate():
        bpy.data.meshes.remove(mesh)
        raise ValueError("Blender rejected quad topology")
    return mesh


def project(surface):
    find = surface.bvh.find_nearest
    return lambda P: np.array([find(p)[0] for p in P.tolist()], float).reshape(-1, 3)


def reshape(V, F, surface, target):
    rough = quad_mesh("layout", V, F)
    try:
        tags = np.zeros(len(V), int)
        fit(rough, surface, 4, tags)
        V, F, tags, info = loops.adapt(array_of(rough), F, target, project(surface), tags)
    finally:
        bpy.data.meshes.remove(rough)
    mesh = quad_mesh("quads", V, F)
    report = fit(mesh, surface)
    q = quality(mesh, surface)
    q.update(report, loops_removed=info["removed"], loops_added=info["added"], raw_faces=info["before"]["faces"],
             requested=target, score=score(q, surface.size, target)+.1*report["folded"])
    return mesh, q


def samples(tris, normals, areas, count, seed=7):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tris), count, p=areas/areas.sum())
    return (tris[pick]*rng.dirichlet([1., 1., 1.], count)[:, :, None]).sum(1), normals[pick]


def triangles(mesh):
    from . import geometry as geo
    v, t, _ = geo.buffers(mesh)
    p = v[t].astype(float)
    n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    area = np.linalg.norm(n, axis=1)
    return v, t, p, n/np.maximum(area, 1e-30)[:, None], area


def quality(mesh, surface, count=3000):
    v, t, p, n, area = triangles(mesh)
    bvh = BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True)
    sv, st, sp, sn, sarea = surface.arrays
    dist, tilt = [], []
    for (pts, nrm), other, normals in ((samples(sp, sn, sarea, count), bvh, n), (samples(p, n, area, count), surface.bvh, surface.normals)):
        for q, m in zip(pts.tolist(), nrm.tolist()):
            hit = other.find_nearest(q)
            dist.append(hit[3])
            tilt.append(Vector(m).dot(Vector(normals[hit[2]])) < .5)
    valence = np.bincount(np.array([i for f in mesh.polygons for i in f.vertices]))
    lengths = np.array([(mesh.vertices[a].co-mesh.vertices[b].co).length for a, b in mesh.edge_keys])
    return dict(faces=len(mesh.polygons), quads=sum(len(f.vertices) == 4 for f in mesh.polygons)/len(mesh.polygons),
                mean=float(np.mean(dist)), p99=float(np.percentile(dist, 99)), max=float(max(dist)),
                tilted=float(np.mean(tilt)), irregular=int(np.count_nonzero((valence != 4) & (valence > 0))),
                edge_spread=float(np.percentile(lengths, 95)/max(np.percentile(lengths, 5), 1e-12)))


def score(q, size, target):
    return (q["mean"]/size*200 + q["p99"]/size*60 + q["tilted"]*20 + q["irregular"]/math.sqrt(q["faces"])*.4
            + abs(math.log(q["faces"]/target))*1.5 + (1-q["quads"])*3)


def guide(ctx, obj, surface, size):
    from . import geometry as geo
    geo.activate(ctx, obj)
    obj.data.remesh_voxel_size = size
    obj.data.remesh_voxel_adaptivity = 0.
    if "FINISHED" not in bpy.ops.object.voxel_remesh() or not len(obj.data.polygons):
        return False
    fit(obj.data, surface, 5)
    return True


def fill_holes(mesh):
    # QuadriFlow can leave holes in closed meshes. Only even boundaries admit a quad fill.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    rim = [e for e in bm.edges if e.is_boundary]
    if rim:
        made = bmesh.ops.holes_fill(bm, edges=rim, sides=0)["faces"]
        while made:
            f = made.pop()
            vs = list(f.verts)
            if len(vs) <= 4:
                continue
            # Cut off the quad with the shortest new edge.
            n = len(vs)
            free = [i for i in range(n) if not bm.edges.get((vs[i], vs[(i+3) % n]))]
            if not free:
                continue
            i = min(free, key=lambda i: (vs[i].co-vs[(i+3) % n].co).length)
            new = bmesh.utils.face_split(f, vs[i], vs[(i+3) % n])[0]
            made += [x for x in (f, new) if x and x.is_valid]
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    bm.free()


def solve(ctx, obj, surface, path, target, sharp=True, seed=0, limit=30000, requested=None):
    if path == "direct" and not surface.clean:
        return
    mesh = bpy.data.meshes.new("flow")
    surface.bm.to_mesh(mesh)
    obj.data = mesh
    edge = math.sqrt(surface.area/target)
    if path == "guided" and not guide(ctx, obj, surface, max(edge*.45, math.sqrt(surface.area/limit))):
        return
    for mesh in quadriflow(ctx, obj, target, sharp, seed, border=not surface.closed):
        print(f"Fitting {len(mesh.polygons)} faces", flush=True)
        if surface.closed:
            fill_holes(mesh)
        info = fit(mesh, surface)
        q = quality(mesh, surface)
        q.update(info, path=path, score=score(q, surface.size, requested or target)+.1*info["folded"])
        yield mesh, q


def array_of(mesh):
    from . import geometry as geo
    return geo.array(mesh.vertices, "co", 3, np.float32)
