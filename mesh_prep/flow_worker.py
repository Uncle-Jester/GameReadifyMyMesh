import importlib
import json
import math
from pathlib import Path
import sys
import types

import bpy
import numpy as np

folder = Path(sys.argv[-1])
cfg = json.loads((folder/"flow.json").read_text())
print(cfg, flush=True)
package = types.ModuleType("meshprep_flow")
package.__path__ = [str(Path(__file__).parent)]
sys.modules["meshprep_flow"] = package
retopo = importlib.import_module("meshprep_flow.retopo")

data = np.load(folder/"input.npz")
bpy.ops.wm.read_factory_settings(use_empty=True)
mesh = bpy.data.meshes.new("source")
mesh.from_pydata(data["vertices"].tolist(), [], data["triangles"].tolist())
obj = bpy.data.objects.new("flow", mesh)
bpy.context.collection.objects.link(obj)
surface = retopo.Surface(mesh, math.radians(cfg["feature_angle"]))
best = None
for quads, report in retopo.solve(bpy.context, obj, surface, cfg["path"], cfg["target"], cfg["sharp"],
                                  cfg["flow_seed"], requested=cfg.get("requested")):
    if best is not None and report["score"] >= best:
        continue
    best = report["score"]
    report.update(solver_target=cfg["target"], flow_seed=cfg["flow_seed"], sharp=cfg["sharp"])
    part = folder/"part.npz"
    faces = [list(p.vertices) for p in quads.polygons]
    np.savez(part, vertices=retopo.array_of(quads), indices=np.concatenate(faces), lengths=[len(f) for f in faces],
             report=json.dumps(report))
    part.replace(folder/"result.npz")
    print(f'{cfg["path"]} • {report["faces"]:,} quads • score {best:.3f}', flush=True)
