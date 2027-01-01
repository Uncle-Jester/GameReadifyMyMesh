import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree


def array(items, key, width, dtype=np.int32):
    data = np.empty(len(items)*width, dtype=dtype)
    items.foreach_get(key, data)
    return data.reshape(-1, width)


def buffers(mesh):
    mesh.calc_loop_triangles()
    v = array(mesh.vertices,"co",3,np.float32)
    t = array(mesh.loop_triangles,"vertices",3)
    e = array(mesh.edges,"vertices",2)
    if not len(t) or not np.isfinite(v).all():
        raise ValueError("Empty mesh or invalid vertex coordinates")
    return v, t, e


def signature(obj):
    h = hashlib.sha256()
    # Include the original face loops as well as Blender's temporary triangles.
    for a in (*buffers(obj.data), array(obj.data.polygons,"loop_total",1),
              array(obj.data.loops,"vertex_index",1), np.array(obj.matrix_world)):
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def analyze(obj, unit):
    v,t,e = buffers(obj.data)
    v = v @ np.array(obj.matrix_world.to_3x3()).T * unit
    used = v[np.unique(t)]
    low, high = used.min(0), used.max(0)
    lengths = np.linalg.norm(v[e[:,0]] - v[e[:,1]], axis=1)
    positive = lengths[lengths>0]
    areas = np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)*.5
    if not len(positive) or not areas.sum() > 0:
        raise ValueError("Mesh has no usable surface")
    incidence = np.bincount(array(obj.data.loops,"edge_index",1).ravel(), minlength=len(e))
    return dict(vertices=len(used), triangles=len(t), polygons=len(obj.data.polygons),
                dimensions_m=(high-low).tolist(), scale=list(obj.matrix_world.to_scale()),
                diameter_m=float(2*np.linalg.norm(used-(low+high)*.5,axis=1).max()),
                area_m2=float(areas.sum()), edge_median_m=float(np.median(positive)),
                edge_p10_m=float(np.percentile(positive,10)), zero_edges=int(sum(lengths==0)),
                degenerate=int(np.count_nonzero(areas==0)), boundary=int(np.count_nonzero(incidence==1)),
                nonmanifold=int(np.count_nonzero(incidence>2)), loose=int(np.count_nonzero(incidence==0)))


def duplicate(ctx, source, name, collection):
    evaluated = source.evaluated_get(ctx.evaluated_depsgraph_get())
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True,
                                          depsgraph=ctx.evaluated_depsgraph_get())
    world = evaluated.matrix_world.copy()
    offset = Matrix.Translation(world.translation)
    mesh.transform(offset.inverted() @ world)
    if world.to_3x3().determinant() < 0:
        mesh.flip_normals()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.matrix_world = offset
    ctx.view_layer.update()
    return obj


def activate(ctx, obj):
    for other in ctx.selected_objects:
        other.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    ctx.view_layer.objects.active = obj


def load_quads(obj, folder):
    with np.load(folder/"result.npz") as result:
        idx = result["indices"]
        lens = result["lengths"]
        v = result["vertices"]
        if not len(lens) or min(lens)<3 or idx.min()<0 or idx.max()>=len(v) or sum(lens)!=len(idx):
            raise ValueError("Invalid quad output")
        faces = [f.tolist() for f in np.split(idx,np.cumsum(lens)[:-1])]
        mesh = bpy.data.meshes.new(obj.name)
        mesh.from_pydata(v.tolist(), [], faces)
        if mesh.validate():
            bpy.data.meshes.remove(mesh)
            raise ValueError("Blender rejected quad topology")
        old, obj.data = obj.data, mesh
        if not old.users:
            bpy.data.meshes.remove(old)


def polygons(mesh):
    return [list(p.vertices) for p in mesh.polygons]


def mark_seams(mesh, pairs):
    chosen = {tuple(sorted(p)) for p in pairs}
    mesh.edges.foreach_set("use_seam", [tuple(sorted(e.vertices)) in chosen for e in mesh.edges])
    mesh.update()


def unwrap(ctx, obj, p, final=True):
    activate(ctx,obj)
    mesh = obj.data
    if not mesh.uv_layers.active:
        mesh.uv_layers.new()
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.reveal()
        bpy.ops.mesh.select_all(action="SELECT")
        if "FINISHED" not in bpy.ops.uv.unwrap(method=p.unwrap, margin=p.margin):
            raise ValueError("Unwrap failed")
        # Exact packing is slow and does not change stretch or folds inside an island.
        if final and p.average:
            bpy.ops.uv.average_islands_scale()
        if final and "FINISHED" not in bpy.ops.uv.pack_islands(margin=p.margin, margin_method="SCALED"):
            raise ValueError("UV packing failed")
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    if final:
        # Leave a border so that LOD reduction cannot push UVs out of the tile.
        layer = mesh.uv_layers.active.uv
        border = max(.01,p.margin)
        uv = array(layer,"vector",2,np.float32)
        layer.foreach_set("vector",(border+uv*(1-2*border)).ravel())
        mesh.update()
    return uv_stats(mesh)


def uv_stats(mesh):
    layer = mesh.uv_layers.active
    if not layer:
        raise ValueError("Missing UV layer")
    uv = array(layer.uv,"vector",2,np.float32).astype(float)
    if not np.isfinite(uv).all():
        raise ValueError("Nonfinite UV coordinates")
    mesh.calc_loop_triangles()
    a,b,c = uv[array(mesh.loop_triangles,"loops",3)].transpose(1,0,2)
    u,v = b-a,c-a
    areas = abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/2
    if areas.sum() <= 1e-14:
        raise ValueError("Collapsed UV map. Inspect seams and retry unwrap")
    return dict(**uv_quality(mesh, uv), area=float(areas.sum()), collapsed=int(np.count_nonzero(areas<=1e-14)),
                outside_tile=bool(uv.min() < -1e-4 or uv.max() > 1.0001))


def uv_quality(mesh, uv, size=768):
    v = array(mesh.vertices,"co",3,np.float32).astype(float)
    p = v[array(mesh.loop_triangles,"vertices",3)]
    t = uv[array(mesh.loop_triangles,"loops",3)]
    a,b = p[:,1]-p[:,0], p[:,2]-p[:,0]
    base = np.maximum(np.linalg.norm(a,axis=1),1e-20)
    x = (a*b).sum(1)/base
    y = np.linalg.norm(np.cross(a,b),axis=1)/base
    good = y > base*1e-4
    p1,p2 = (t[:,1]-t[:,0])[good], (t[:,2]-t[:,0])[good]
    base,x,y = base[good],x[good],y[good]
    du = p1/base[:,None]
    jac = np.stack([du,(p2-du*x[:,None])/y[:,None]],2)
    sv = np.linalg.svd(jac,compute_uv=False)
    weight = base*y
    det = np.linalg.det(jac)
    order = np.argsort(np.sqrt(abs(det)))
    share = np.cumsum(weight[order])/weight.sum()
    low,high = (np.sqrt(abs(det[order[min(len(order)-1,np.searchsorted(share,q))]])) for q in (.05,.95))
    ratio = np.sort(sv[:,0]/np.maximum(sv[:,1],1e-12))
    # Texel centres strictly inside a triangle count once, shared edges at most once.
    grid = np.zeros((size+1,size+1),np.int16)
    first = np.full((size+1,size+1),-1,np.int32)
    owner = array(mesh.loop_triangles,"polygon_index",1).ravel()
    doubled, face_texels = {}, {}
    for k,tri in enumerate(np.clip(t,0,1)*size):
        lo,hi = np.ceil(tri.min(0)-.5).astype(int), np.floor(tri.max(0)-.5).astype(int)
        if (hi<lo).any():
            continue
        gx,gy = np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5,indexing="ij")
        q = tri if np.linalg.det([tri[1]-tri[0],tri[2]-tri[0]])>0 else tri[::-1]
        inside = np.ones_like(gx,bool)
        for i in range(3):
            s,e = q[i],q[(i+1)%3]
            inside &= (e[0]-s[0])*(gy-s[1])-(e[1]-s[1])*(gx-s[0]) > 1e-7
        patch = grid[lo[0]:hi[0]+1,lo[1]:hi[1]+1]
        face_texels[int(owner[k])] = face_texels.get(int(owner[k]),0)+int(inside.sum())
        front = first[lo[0]:hi[0]+1,lo[1]:hi[1]+1]
        twice = inside & (patch>0)
        if twice.any():
            for g,n in zip(*np.unique(front[twice],return_counts=True)):
                pair = (int(g),int(owner[k]))
                doubled[pair] = doubled.get(pair,0)+int(n)
        front[inside & (patch==0)] = owner[k]
        patch += inside
    return dict(stretch_p95=float(ratio[int(.95*(len(ratio)-1))]), scale_spread=float(high/max(low,1e-20)),
                mirrored=int(min((det>0).sum(),(det<0).sum())),
                overlap=float((grid>1).sum()/max(1,(grid>0).sum())), overlap_pairs=doubled, texels=face_texels)


def surface(obj, unit, samples):
    v,t,_ = buffers(obj.data)
    m = np.array(obj.matrix_world)
    v = (v @ m[:3,:3].T + m[:3,3])*unit
    tri = v[t]
    a,b,c = tri.transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    rng = np.random.default_rng(42)
    subset = tri[rng.choice(len(t),samples,p=area/area.sum())]
    pts = (subset*rng.dirichlet([1.,1.,1.],samples)[:,:,None]).sum(1)
    return BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True), pts


def deviation(base, lod):
    errors = [target[0].find_nearest(pt)[3] for source,target in ((base,lod),(lod,base))
              for pt in source[1]]
    return dict(mean_m=float(np.mean(errors)), p95_m=float(np.percentile(errors,95)), max_m=max(errors))


def simplyfive(path):
    # Load the installed helper modules without registering a second UI.
    if not (path/"mesh_ops.py").is_file():
        raise FileNotFoundError(f"Choose the SimplyFiveLight folder containing mesh_ops.py: {path}")
    key = "_meshprep_sf_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    if key not in sys.modules:
        package = types.ModuleType(key)
        package.__path__ = [str(path)]
        sys.modules[key] = package
    ops = importlib.import_module(key+".mesh_ops")
    lib = ops.native_build
    library = path / ("lodgen_meshopt.dll" if sys.platform == "win32" else "lodgen_meshopt.so")
    if not lib.native_available() and not lib.try_load_native(str(library)):
        raise RuntimeError(f"SimplyFive could not load {library}. Check the SimplyFive Light installation.")
    return ops
