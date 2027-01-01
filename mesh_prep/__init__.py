bl_info = {"name":"Mesh Prep • Unreal LOD", "author":"Local tools", "version":(0,5,0),
           "blender":(5,2,0), "location":"3D View > Sidebar > Mesh Prep", "category":"Mesh"}

import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
# Updating the add-on in a running Blender must not mix old and new modules.
for _name in ("budget","geometry","loops","retopo","seams","run"):
    if __name__+"."+_name in sys.modules:
        importlib.reload(sys.modules[__name__+"."+_name])
from . import budget
from .run import Pipeline, STAGES

def project_root():
    if os.environ.get("MESH_PREP_ROOT"):
        return Path(os.environ["MESH_PREP_ROOT"]).expanduser().resolve()
    source = Path(__file__).resolve().parents[1]
    if (source / "SQuadGen/infer_sqdiffuse.py").is_file():
        return source
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        config = Path(os.environ["LOCALAPPDATA"]) / "MeshPrep/project.txt"
        try:
            root = Path(config.read_text(encoding="utf-8-sig").strip())
            if root.is_absolute() and (root / "mesh_prep/worker.py").is_file():
                return root
        except (OSError, ValueError):
            pass
    return Path.home() / "mesh_pipeline"


ROOT = project_root()
VENV_PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
SIMPLYFIVE = Path(bpy.utils.user_resource("EXTENSIONS", path="user_default/simplyfive_light"))
if not (SIMPLYFIVE / "mesh_ops.py").is_file():
    SIMPLYFIVE = ROOT / "tools/SimplyFiveLight"

PATHS = {
    "output":("Benchmark folder","benchmarks"),
    "runtime":("Local ROCm folder","runtime" if (ROOT / "runtime/root/opt/rocm-7.2.1").is_dir() else ""),
    "simplyfive":("SimplyFive Light",SIMPLYFIVE),
    "quad_repo":("SQuadGen project","SQuadGen"),
    "quad_python":("SQuadGen Python",f"SQuadGen/{VENV_PYTHON}"),
    "quad_weights":("SQuadGen weights","SQuadGen/checkpoints/ckpts"),
    "seams_repo":("SeamPrep project","seamprep"),
    "seams_python":("SeamPrep Python",f"seamprep/{VENV_PYTHON}"),
    "seams_weights":("SeamPrep weights","seamprep/checkpoints/night"),
}


def preset(p,ctx):
    _,p.area_px,p.ratio,p.error_px,p.factor = budget.TIERS[p.tier]


class MP_Settings(bpy.types.PropertyGroup):
    source: PointerProperty(type=bpy.types.Object,name="Source",poll=lambda s,o:o.type=="MESH")
    tier: EnumProperty(name="Detail tier",items=[(k,k+" • "+v[0],"") for k,v in budget.TIERS.items()],
                       default="3",update=preset)
    width: IntProperty(name="Width (px)",default=1920,min=1)
    height: IntProperty(name="Height (px)",default=1080,min=1)
    fov: FloatProperty(name="Vertical FOV (°)",default=60,min=1,max=175)
    area_px: FloatProperty(name="Area per triangle (px²)",default=32,min=.01)
    coverage: FloatProperty(name="Silhouette coverage",default=.6,min=.001,max=1)
    visible: FloatProperty(name="Visible fraction",default=.5,min=.001,max=1)
    near_m: FloatProperty(name="Nearest (m)",default=2,min=.001)
    far_m: FloatProperty(name="Furthest (m)",default=200,min=.01)
    ratio: FloatProperty(name="LOD retention",default=.5,min=.01,max=.97)
    floor_tris: IntProperty(name="Minimum triangles",default=64,min=4)
    levels: IntProperty(name="Levels incl. LOD0",default=6,min=1,max=12)
    error_px: FloatProperty(name="Allowed error (px)",default=1,min=.001)
    manual_tris: IntProperty(name="Base guide (0 = auto)",default=0,min=0)
    samples: IntProperty(name="Samples per surface",default=2048,min=32,max=100000)
    variation: FloatProperty(name="Variation ± (0 = off)",default=0,min=0,max=.1,subtype="FACTOR")
    seed: IntProperty(name="Variation seed",default=42)
    factor: FloatProperty(name="Voxel sampling factor",default=.75,min=.01,max=10)
    minimum_m: FloatProperty(name="Minimum voxel (m)",default=.0001,min=.000001,precision=6)
    override_m: FloatProperty(name="Voxel m (0 = auto)",default=0,min=0,precision=6)
    max_cells: IntProperty(name="Max padded cells",default=16000000,min=1000)
    use_voxel: BoolProperty(name="Voxel remesh first",default=False,
        description="Repair step for broken meshes. It rounds off details, and quads then follow the voxel copy")
    quad_engine: EnumProperty(name="Quads",default="FLOW" if os.name=="nt" else "NEURAL",items=[
        ("NEURAL","SQuadGen","Artist-like edge flow, brought to the wanted density by adding and removing whole loops"),
        ("FLOW","QuadriFlow","Quick preview without a GPU. Even quads, but no artist-like flow")])
    quad_draws: IntProperty(name="SQuadGen draws",default=4,min=1,max=8,
        description="Each draw is a different layout. The one with the cleanest loops and best shape wins")
    density: EnumProperty(name="Density",items=[
        ("ERROR","Allowed error","Fewest quads that stay near the allowed pixel error at the nearest distance"),
        ("BUDGET","Pixel budget","Fill the triangle budget of the reference projection"),
        ("MANUAL","Quad count","Use the count below")])
    quads: IntProperty(name="Quad count",default=2000,min=16,max=200000)
    quad_steps: IntProperty(name="SQuadGen steps",default=25,min=0,max=500,
        description="More steps are slower and more careful. Extra draws usually help more. 0 uses the original adaptive solver, about 90 s per draw")
    min_quads: IntProperty(name="Minimum quads",default=96,min=16)
    max_quads: IntProperty(name="Maximum quads",default=12000,min=16,max=200000)
    sharp: BoolProperty(name="Keep hard edges",default=True)
    feature_angle: FloatProperty(name="Hard edge angle (°)",default=30,min=5,max=120)
    quad_seed: IntProperty(name="Quad seed",default=0,min=0)
    flow_timeout: IntProperty(name="Solver time limit (s)",default=120,min=10)
    flow_relax: BoolProperty(name="Allow relaxed edges on retry",default=True,
        description="In Pixel Budget mode, allow QuadriFlow to retry without hard edge constraints if no candidate is ready. Surface fitting still uses features")
    neural_limit: FloatProperty(name="Warn above error (%)",default=2,min=.1,max=20)
    seam_engine: EnumProperty(name="Seams",default="LAYOUT" if os.name=="nt" else "HYBRID",items=[
        ("HYBRID","SeamPrep + layout solver","SeamPrep votes steer a solver that guarantees unwrappable islands"),
        ("LAYOUT","Layout solver only","Fast. Hard edges and quad flow decide")])
    seam_votes: EnumProperty(name="Seam votes",default="DRAWS",items=[
        ("DRAWS","Full draws","Sample complete layouts and use the one that agrees best with the others"),
        ("CHANCE","Seam probability","Much faster. Average a seam chance per edge over all draws, one pass each")])
    seam_chance: FloatProperty(name="Seam probability cutoff",default=.3,min=.05,max=.95,subtype="FACTOR",
        description="Edges with at least this chance count as seams. Lower chances only attract nearby seams")
    seam_seeds: IntProperty(name="SeamPrep draws",default=4,min=1,max=32,
        description="Each draw is a different seam proposal. Smooth shapes often need several")
    seam_tris: IntProperty(name="SeamPrep triangles",default=1600,min=200,max=12000,
        description="Denser meshes are shown to SeamPrep as a proxy of this size. Stay near the density it was trained on")
    island_curvature: FloatProperty(name="Curvature per island (°)",default=250,min=30,max=700,
        description="Lower values give more islands with less stretch. A full sphere has 720°")
    seam_angle: FloatProperty(name="Seam edge angle (°)",default=60,min=10,max=170)
    uv_spread: FloatProperty(name="Allowed texel variation",default=1.7,min=1.05,max=10)
    latents: IntProperty(name="Latent points",default=4096,min=32,max=12500)
    queries: IntProperty(name="Decode batch",default=16384,min=1)
    bf16: BoolProperty(name="BF16 inference",default=True)
    steps: IntProperty(name="SeamPrep steps",default=16,min=1,max=500)
    flow_seed: IntProperty(name="Seam seed",default=0,min=0)
    surface_augment: BoolProperty(name="SeamPrep surface augmentation",default=True,
        description="Use the original noisy point sampling with occasional double shells. Disable to sample a clean surface")
    cut: FloatProperty(name="Seam score threshold",default=0)
    unwrap: EnumProperty(name="Unwrap",items=[("ANGLE_BASED","Angle based",""),
        ("CONFORMAL","Conformal",""),("MINIMUM_STRETCH","Minimum Stretch","")])
    margin: FloatProperty(name="UV margin",default=.005,min=0,max=.1,precision=4)
    average: BoolProperty(name="Average island scale",default=True)
    bake_color: BoolProperty(name="Bake source base color",default=True,
        description="Project Principled base color from the analyzed mesh after UV packing using Cycles")
    bake_size: IntProperty(name="Bake size (px)",default=2048,min=64,max=8192)
    bake_distance: FloatProperty(name="Projection distance (%)",default=1.,min=.01,max=25.,
        description="Ray reach on either side of the target as a percentage of its bounding box diagonal")
    details: BoolProperty(name="Analysis and timing")
    advanced: BoolProperty(name="Advanced settings")
    paths: BoolProperty(name="Tool paths")
    result: StringProperty()
    status: StringProperty()
    error: StringProperty()


for key,(title,rel) in PATHS.items():
    MP_Settings.__annotations__[key] = StringProperty(name=title,default=str(ROOT / rel) if rel else "",
        subtype="FILE_PATH" if key.endswith("_python") else "DIR_PATH")


def settings(p):
    cfg = {k:getattr(p,k) for k in MP_Settings.__annotations__
           if k not in ("source","result","error","status","details","advanced","paths")}
    for k in PATHS:
        if cfg[k]:
            cfg[k] = str(Path(bpy.path.abspath(cfg[k])).expanduser().absolute())
    return cfg


_running = None


class MP_OT_run(bpy.types.Operator):
    bl_idname="meshprep.run"
    bl_label="Run mesh preparation"
    action: StringProperty(default="full")

    def execute(self,ctx):
        global _running
        p = ctx.scene.meshprep
        if _running or ctx.mode!="OBJECT":
            self.report({"ERROR"},"Use Object Mode and wait for any active job")
            return {"CANCELLED"}
        p.error = ""
        try:
            self.job = Pipeline(ctx,p,self.action,settings(p))
        except Exception as exc:
            p.error = str(exc)
            return {"CANCELLED"}
        _running = self.job
        if bpy.app.background:
            while True:
                result = self.advance(ctx)
                if result!={"RUNNING_MODAL"}:
                    return result
                if any(proc.poll() is None for proc in self.job.procs):
                    time.sleep(.2)
        self.timer = ctx.window_manager.event_timer_add(.3,window=ctx.window)
        ctx.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def advance(self,ctx):
        global _running
        try:
            if ctx.scene.meshprep != self.job.state:
                raise RuntimeError("Scene changed during job")
            next(self.job.iterator)
            return {"RUNNING_MODAL"}
        except StopIteration:
            result = {"FINISHED"}
        except Exception as exc:
            traceback.print_exc()
            self.job.failure(str(exc))
            result = {"CANCELLED"}
        _running = None
        if not bpy.app.background:
            ctx.window_manager.event_timer_remove(self.timer)
        return result

    def modal(self,ctx,event):
        if event.type=="ESC" and event.value=="PRESS":
            self.cancel(ctx)
            return {"CANCELLED"}
        if event.type!="TIMER" or time.monotonic() < getattr(self,"next_poll",0):
            return {"PASS_THROUGH"}
        self.next_poll = time.monotonic()+.2
        if _running is not self.job:
            return {"CANCELLED"}
        for area in ctx.screen.areas:
            if area.type=="VIEW_3D":
                area.tag_redraw()
        return self.advance(ctx)

    def cancel(self,ctx):
        global _running
        _running = None
        ctx.window_manager.event_timer_remove(self.timer)
        self.job.failure("Cancelled")


class MP_OT_copy(bpy.types.Operator):
    bl_idname="meshprep.copy"
    bl_label="Copy LOD Settings"

    def execute(self,ctx):
        rows = json.loads(ctx.scene.meshprep.result or "{}").get("lods")
        if not rows:
            return {"CANCELLED"}
        ctx.window_manager.clipboard = budget.clipboard(rows)
        self.report({"INFO"},f"Copied {len(rows)} LODs as tab-separated text")
        return {"FINISHED"}


class MP_OT_select(bpy.types.Operator):
    bl_idname="meshprep.select"
    bl_label="Use active mesh as new input"

    def execute(self,ctx):
        p = ctx.scene.meshprep
        p.source = ctx.active_object
        p.result = p.error = p.status = ""
        return {"FINISHED"}


class MP_OT_folds(bpy.types.Operator):
    bl_idname="meshprep.select_folds"
    bl_label="Select folded faces"
    bl_description="Recheck the quad result and select remaining folds in Edit Mode"
    bl_options={"UNDO"}

    def execute(self,ctx):
        r = json.loads(ctx.scene.meshprep.result or "{}")
        name = r.get("objects",{}).get("quad")
        obj = ctx.view_layer.objects.get(name) if name else None
        if not obj or ctx.mode!="OBJECT" or _running:
            self.report({"ERROR"},"Use Object Mode with a completed quad result")
            return {"CANCELLED"}
        mesh = obj.data
        folded = [run.retopo.corners_ok(f.vertices,lambda i: mesh.vertices[i].co)<0
                  for f in mesh.polygons]
        if not any(folded):
            self.report({"INFO"},"No folded faces found")
            return {"FINISHED"}
        bpy.ops.meshprep.view(target=name)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.mesh.select_all(action="DESELECT")
        import bmesh
        bm = bmesh.from_edit_mesh(mesh)
        for face, bad in zip(bm.faces,folded):
            if bad:
                face.hide_set(False)
                face.select_set(True)
        bmesh.update_edit_mesh(mesh,loop_triangles=False,destructive=False)
        count = sum(folded)
        self.report({"INFO"},f"Selected {count} folded face{'s' if count!=1 else ''}")
        return {"FINISHED"}


class MP_OT_view(bpy.types.Operator):
    bl_idname="meshprep.view"
    bl_label="Show this result and hide other stages in the viewport"
    target: StringProperty()

    def execute(self,ctx):
        p = ctx.scene.meshprep
        r = json.loads(p.result)
        obj = ctx.view_layer.objects.get(self.target)
        if not obj:
            self.report({"ERROR"},"Object missing from current view layer")
            return {"CANCELLED"}
        names = [r["source"],*r["objects"].values(),*[x["object"] for x in r.get("lods",[])]]
        for name in names:
            other = ctx.view_layer.objects.get(name)
            if other:
                other.hide_set(other!=obj)
        run.geo.activate(ctx,obj)
        return {"FINISHED"}


def message(layout,ctx,text):
    import textwrap
    for line in textwrap.wrap(text,max(22,int(ctx.region.width/8))):
        layout.label(text=line)


def table_line(layout, strings):
    row = layout.row(align=True)
    # Reserve room for the fractional screen size in a narrow sidebar.
    for value, fraction in zip(strings,(.10,.17,.15,.17,.25,.16)):
        cell = row.row(align=True)
        cell.ui_units_x = fraction*24
        cell.label(text=value)


class MP_PT_panel(bpy.types.Panel):
    bl_label="Asset Prep • Unreal LOD"
    bl_idname="MP_PT_asset_prep"
    bl_space_type="VIEW_3D"
    bl_region_type="UI"
    bl_category="Mesh Prep"

    def draw(self,ctx):
        layout = self.layout
        p = ctx.scene.meshprep
        r = json.loads(p.result or "{}")
        form = layout.column()
        form.enabled = _running is None
        row = form.row(align=True)
        row.prop(p,"source")
        active = row.row(align=True)
        active.enabled = bool(ctx.active_object and ctx.active_object.type=="MESH")
        active.operator("meshprep.select",text="Use active")
        form.prop(p,"tier")
        form.prop(p,"density")
        if p.density=="MANUAL":
            form.prop(p,"quads")
        form.prop(p,"quad_engine")
        form.prop(p,"use_voxel")
        form.prop(p,"seam_engine")
        if p.seam_engine=="HYBRID":
            form.prop(p,"seam_votes")
        form.operator("meshprep.run",text="Analyze Asset",icon="VIEWZOOM").action="analyze"
        form.operator("meshprep.run",text="Run Full Pipeline",icon="PLAY").action="full"
        if p.status:
            message(layout,ctx,p.status)
        if _running:
            layout.label(text="Esc cancels the job")
        if p.error:
            box=layout.box()
            box.alert=True
            message(box,ctx,p.error)
        if r:
            box=layout.box()
            box.enabled = _running is None
            if "reduce" in r["objects"]:
                message(box,ctx,"Previous results used a reduced mesh. Run SeamPrep again to use the original topology.")
            box.label(text=f'{r["asset"]}  •  {r.get("total_seconds",0):.2f} s')
            if "voxel" in r:
                v=r["voxel"]
                label = "Voxel mesh" if "voxel" in r["objects"] else "Proposed voxel"
                box.label(text=f'{label} {v["size_m"]:.6g} m  •  {v["estimated_cells"]:,} cells')
            if "source_budget" in r:
                box.label(text=f'Base guide  {r["source_budget"]["advisory_target"]:,} tris')
            box.operator("meshprep.view",text="Show original",icon="HIDE_OFF").target=r["source"]
            for k,stats in r["analysis"].items():
                row=box.row(align=True)
                row.operator("meshprep.view",text=k.title(),icon="HIDE_OFF").target=r["objects"][k]
                row.label(text=f'{stats["triangles"]:,} tris')
                row.label(text=f'{r["durations_s"].get(k,0):.2f} s')
            if "quad" in r:
                q = r["quad"]
                if "input_stage" in q:
                    box.label(text="Quad input: "+("Voxel remesh" if q["input_stage"]=="voxel" else "Analyzed mesh"))
                box.label(text=f'Folded faces: {q.get("folded",0):,}  •  Repaired: {q.get("repaired_folds",0):,}')
                if q.get("folded"):
                    box.operator("meshprep.select_folds")
                size = max(r["analysis"]["analyze"]["dimensions_m"])/r["unit_m"]
                box.label(text=f'{q["faces"]:,} quads • {q["irregular"]} irregular • p99 error {100*q["p99"]/size:.2f}%')
            if "seams" in r and "islands" in r["seams"]:
                s = r["seams"]
                box.label(text=f'{s["islands"]} islands • {s["selected"]:,} seam edges')
                if "likely_edges" in s:
                    box.label(text=f'SeamPrep: {s["likely_edges"]:,} likely seam edges')
                elif "seeds" in s:
                    box.label(text=f'SeamPrep: {s["seeds"]-s["empty_draws"]} of {s["seeds"]} draws had seams')
            if "stretch_p95" in r.get("uv",{}):
                u = r["uv"]
                if "base_color" in u:
                    box.label(text=f'Base color packed • {u["base_color"]["size"]} px')
                box.label(text=f'UV stretch {u["stretch_p95"]:.2f} • texel variation {u["scale_spread"]:.2f}')
            if "plan" in r:
                box.label(text=f'LOD0 guide  {r["plan"]["advisory_target"]:,} tris')
                message(box,ctx,"Proposed tris  "+" / ".join(map(str,r["plan"]["proposed"])))
            if r.get("lods"):
                box=layout.box()
                box.enabled = _running is None
                box.label(text="Unreal • Final entry thresholds")
                projection = ("height","width","fov","visible","coverage","area_px","error_px","seed","variation")
                if any(getattr(p,k)!=r["settings"][k] for k in projection):
                    message(box,ctx,"Showing the last calculation. Recalculate to apply changed settings.")
                col=box.column(align=True)
                table_line(col,budget.HEADERS)
                for item in r["lods"]:
                    table_line(col,budget.values(item))
                box.operator("meshprep.copy",icon="COPYDOWN")
                if ctx.region.width < 465:
                    message(box,ctx,"Widen the sidebar to read all digits.")
                box.label(text="Show LOD in viewport")
                row=box.row(align=True)
                for item in r["lods"]:
                    row.operator("meshprep.view",text=str(item["index"])).target=item["object"]
            for warning in dict.fromkeys(r["warnings"]+r.get("threshold_warnings",[])):
                message(layout,ctx,"⚠ "+warning)
            layout.operator("wm.path_open",text="Open benchmark folder",icon="FILE_FOLDER").filepath=r["folder"]
        controls=layout.column()
        controls.enabled = _running is None
        controls.label(text="Run one stage")
        grid=controls.grid_flow(columns=2,even_columns=True,align=True)
        for k,title in list(STAGES.items())[1:]:
            grid.operator("meshprep.run",text=title).action=k
        if r:
            controls.prop(p,"details",icon="TRIA_DOWN" if p.details else "TRIA_RIGHT",emboss=False)
            if p.details:
                box=controls.box()
                a=r["analysis"].get("analyze")
                if a:
                    box.label(text=f'{a["vertices"]:,} used verts  •  {a["area_m2"]:.4g} m²')
                    box.label(text="Size m  "+" × ".join(f"{x:.4g}" for x in a["dimensions_m"]))
                    box.label(text=f'Sphere Ø {a["diameter_m"]:.4g} m')
                    box.label(text=f'Edge p10 / median  {a["edge_p10_m"]:.3g} / {a["edge_median_m"]:.3g} m')
                for k,sec in r["durations_s"].items():
                    box.label(text=f"{STAGES.get(k, k.title())}   {sec:.3f} s")
                if r.get("lods"):
                    box.label(text="Sampled mm • mean / p95 / max")
                    for item in r["lods"]:
                        box.label(text=f'LOD{item["index"]}   '+ " / ".join(
                            f"{item[k]*1000:.4g}" for k in ("mean_m","p95_m","max_m")))
        controls.prop(p,"advanced",icon="TRIA_DOWN" if p.advanced else "TRIA_RIGHT",emboss=False)
        if p.advanced:
            unused = ("steps","cut") if p.seam_votes=="CHANCE" else ("seam_chance",)
            for title,keys in (("Quads","quad_draws quad_steps min_quads max_quads feature_angle neural_limit"),
                               ("QuadriFlow","sharp quad_seed flow_timeout flow_relax"),
                               ("Seams","island_curvature seam_angle uv_spread seam_seeds steps seam_chance seam_tris"),
                               ("Reference projection","width height fov near_m far_m coverage visible area_px manual_tris"),
                               ("LOD limits","levels floor_tris ratio error_px samples variation seed"),
                               ("Voxel remesh","factor minimum_m max_cells override_m"),
                               ("Neural inference","bf16 latents queries cut flow_seed surface_augment"),
                               ("UV islands","unwrap margin average"),
                               ("Texture transfer","bake_color bake_size bake_distance")):
                box=controls.box()
                box.label(text=title)
                for key in keys.split():
                    if key not in unused:
                        box.prop(p,key)
        controls.prop(p,"paths",icon="TRIA_DOWN" if p.paths else "TRIA_RIGHT",emboss=False)
        if p.paths:
            for key in PATHS:
                controls.prop(p,key)


CLASSES = (MP_Settings,MP_OT_run,MP_OT_select,MP_OT_view,MP_OT_folds,MP_OT_copy,MP_PT_panel)



def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.meshprep = PointerProperty(type=MP_Settings)


def unregister():
    global _running
    if _running:
        _running.failure("Add-on disabled")
        _running = None
    del bpy.types.Scene.meshprep
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
