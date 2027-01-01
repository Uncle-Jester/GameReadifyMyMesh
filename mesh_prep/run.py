import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

import bpy
import numpy as np

from . import bake, budget
from . import geometry as geo
from . import loops
from . import retopo
from . import seams as layout

STAGES = dict(analyze="Analyze Asset", voxel="Voxel Remesh", quad="Quad Retopology",
              seams="Seams", uv="Unwrap & Pack", plan="Plan LODs",
              lod="Generate LODs", refresh="Recalculate Thresholds", export="Export JSON")
MESHES = ("analyze","voxel","quad","seams","uv")
WORKER_OPTIONS = (dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == "nt"
                  else dict(start_new_session=True))


def save(state, report):
    text = json.dumps(report, indent=2, allow_nan=False)
    state.result = text
    dest = Path(report["folder"])/"metadata.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(text+"\n")
    tmp.replace(dest)


def launch(stage, obj, p, root):
    repo = getattr(p,stage+"_repo")
    exe = getattr(p,stage+"_python")
    model = "SQuadGen" if stage == "quad" else "SeamPrep"
    if not repo or not Path(repo).is_dir():
        raise FileNotFoundError(f"Tool paths → {model} project folder missing: {repo}")
    if not Path(exe).is_file():
        raise FileNotFoundError(f"Tool paths → {model} Python missing: {exe}")
    folder = Path(tempfile.mkdtemp(prefix=stage+"_",dir=root))
    v,t,e = geo.buffers(obj.data)
    np.savez(folder/"input.npz", vertices=v, triangles=t, edges=e)
    (folder/"settings.json").write_text(json.dumps(vars(p)))
    env = os.environ.copy()
    for key in ("PYTHONHOME","PYTHONPATH","VIRTUAL_ENV"):
        env.pop(key,None)
    env["PYTHONNOUSERSITE"] = "1"
    env["OMP_NUM_THREADS"] = "8"
    if os.name == "nt":
        env["PYTHONUTF8"] = "1"
    elif p.runtime:
        rt = Path(p.runtime)
        hip = rt/"root/opt/rocm-7.2.1"
        env.update(ROCM_PATH=str(hip), XDG_CACHE_HOME=str(rt/"cache"),
                   LD_LIBRARY_PATH=os.pathsep.join(map(str,[hip/"lib",rt/"root/usr/lib/x86_64-linux-gnu"])),
                   PATH=str(hip/"bin")+os.pathsep+env["PATH"])
    worker = Path(__file__).with_name("worker.py")
    with (folder/"log.txt").open("w") as log:
        proc = subprocess.Popen([exe,"-u",str(worker),stage,str(folder)], cwd=repo,
                                stdout=log, stderr=subprocess.STDOUT, env=env, **WORKER_OPTIONS)
    return proc,folder


def launch_flow(obj, target, p, root, paths=("direct","guided"), requested=None):
    # Isolate each candidate so a stalled QuadriFlow solve can be terminated.
    folder = Path(tempfile.mkdtemp(prefix=f"flow{target}_",dir=root))
    v,t,e = geo.buffers(obj.data)
    env = {k:x for k,x in os.environ.items() if k not in ("PYTHONHOME","PYTHONPATH","VIRTUAL_ENV")}
    jobs = []
    for path in paths:
        job = folder/path
        job.mkdir()
        np.savez(job/"input.npz", vertices=v, triangles=t)
        (job/"flow.json").write_text(json.dumps(dict(path=path,target=int(target),sharp=p.sharp,
            flow_seed=p.quad_seed,feature_angle=p.feature_angle,requested=requested)))
        with (job/"log.txt").open("w") as log:
            jobs.append((subprocess.Popen([bpy.app.binary_path,"-b","-noaudio","--factory-startup",
                "--python-exit-code","1","--python",str(Path(__file__).with_name("flow_worker.py")),"--",str(job)],
                stdout=log,stderr=subprocess.STDOUT,env=env,**WORKER_OPTIONS),job))
    return jobs


def stop(proc):
    import signal
    if proc.poll() is not None:
        return
    if os.name == "nt":
        # Stop only this job's process tree, including any nested tools.
        taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
        try:
            subprocess.run([taskkill, "/PID", str(proc.pid), "/T", "/F"], timeout=3,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **WORKER_OPTIONS)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        return
    try:
        os.killpg(proc.pid,signal.SIGTERM)
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def last_line(folder):
    with (folder/"log.txt").open("rb") as log:
        log.seek(max(0,os.fstat(log.fileno()).st_size-4096))
        lines = log.read().decode(errors="replace").strip().splitlines()
        return lines[-1] if lines else "Starting model"


def check_mesh(a, label, warnings):
    if a["degenerate"] or a["nonmanifold"] or a["loose"] or a["zero_edges"]:
        warnings.append(f'{label}: {a["degenerate"]} degenerate tris, {a["nonmanifold"]} overloaded edges, '
                        f'{a["loose"]} loose and {a["zero_edges"]} zero-length edges')
    if a["boundary"]:
        warnings.append(f'{label}: {a["boundary"]} boundary edges')


def collection(ctx,name):
    group = bpy.data.collections.new(name)
    ctx.scene.collection.children.link(group)
    return group


def lod_candidate(ctx, ops, base, a, target, previous, p, unit, label, level, update):
    lod, _, _, _, info = ops.simplify_object(
        ctx,base,target/a["triangles"],.15,0,True,.5,.5,label+f"_LOD{level}",
        True, max(a["diameter_m"]/unit*1e-8,1e-12), use_vertex_update=update,
        use_multi_uv=True, target_tris=target, level=level)
    if lod is None or lod == base:
        raise ValueError("SimplyFive did not return a separate LOD")
    try:
        lod.hide_set(True)
        lod.hide_render=True
        ctx.view_layer.update()
        stats = geo.analyze(lod,unit)
        n = stats["triangles"]
        if (stats["nonmanifold"] > a["nonmanifold"] or stats["degenerate"] > a["degenerate"]
                or info.get("fold_share", 0) > 0):
            raise ValueError(f'{n} tris, {stats["nonmanifold"]} overloaded edges, '
                             f'{stats["degenerate"]} degenerate, {info.get("folds",0)} folded triangles')
        if n >= previous*.98 or n < p.floor_tris:
            raise ValueError(f"{n} tris (duplicate or below minimum)")
        row = dict(object=lod.name, requested=target, triangles=n, analysis=stats, vertex_update=update)
        if base.data.uv_layers.active:
            row["uv"] = geo.uv_stats(lod.data)
            row["uv"].pop("overlap_pairs")
            row["uv"].pop("texels")
        return lod,row,info
    except (ValueError, RuntimeError):
        # Only discard the failed duplicate returned by SimplyFive.
        mesh = lod.data
        bpy.data.objects.remove(lod,do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        raise


def generate(ctx, obj, report, p, unit, state):
    label = report["asset"]
    group = collection(ctx,label+" • LODs")
    base = geo.duplicate(ctx,obj,label+"_LOD0",group)
    a = geo.analyze(base,unit)
    plan = report["plan"]
    rows = [dict(object=base.name, requested=a["triangles"], triangles=a["triangles"],
                 mean_m=0., p95_m=0., max_m=0., analysis=a)]
    report["lod_collection"] = group.name
    report["lods"] = rows
    report["lod_rejections"] = []
    warnings = report["warnings"]
    if base.data.uv_layers.active:
        rows[0]["uv"] = geo.uv_stats(base.data)
        rows[0]["uv"].pop("overlap_pairs")
        rows[0]["uv"].pop("texels")
    if len(plan["proposed"]) > 1:
        ops = geo.simplyfive(Path(p.simplyfive))
        reference = geo.surface(base,unit,p.samples)
    budget.thresholds(rows,a["diameter_m"],p,plan["variation_factor"])
    for target in plan["proposed"][1:]:
        i = len(rows)
        start = time.perf_counter()
        previous = rows[-1]["triangles"]
        attempts = [(target,True),(target,False)]
        midpoint = round((target+previous)/2)
        if target < midpoint < previous*.98:
            attempts.append((midpoint,False))
        for count,update in attempts:
            state.status = f"LOD {i} • target {count:,} tris" + ("" if update else " • retry")
            yield
            try:
                lod,row,info = lod_candidate(ctx,ops,base,a,count,previous,
                                             p,unit,label,i,update)
                break
            except (ops.SimplifyEmpty, ValueError, RuntimeError) as exc:
                report["lod_rejections"].append(dict(target=count,planned=target,vertex_update=update,reason=str(exc)))
        else:
            warnings.append(f'Skipped {target:,} tris after {len(attempts)} attempts. {report["lod_rejections"][-1]["reason"]}')
            continue
        row["planned"] = target
        if not update:
            warnings.append(f"{lod.name} recovered at {row['triangles']:,} tris (planned {target:,}) with vertex updates off")
        check_mesh(row["analysis"],lod.name,warnings)
        row.update(geo.deviation(reference, geo.surface(lod,unit,p.samples)))
        if "uv" in row:
            if row["uv"]["collapsed"] or row["uv"]["outside_tile"]:
                warnings.append(lod.name+" needs UV inspection")
        if info["notes"]:
            warnings.append(f'{lod.name}: {info["notes"]}')
        row["seconds"] = time.perf_counter()-start
        rows.append(row)
        budget.thresholds(rows,a["diameter_m"],p,plan["variation_factor"])
        if row["entry_m"] > p.far_m:
            break
    geo.activate(ctx,base)
    if len(rows)==1 and report["lod_rejections"]:
        warnings.append("Only LOD0 passed. Inspect lod_rejections in metadata.json and try a higher LOD ratio.")


def update_transitions(report, p):
    rows = report["lods"]
    diameter = report["base"]["diameter_m"]
    refreshed = budget.plan(report["base"],p)
    for k in ("variation_factor","focal_px","advisory_target","budget"):
        report["plan"][k] = refreshed[k]
    budget.thresholds(rows,diameter,p,refreshed["variation_factor"])
    warnings = report["threshold_warnings"] = []
    for row in rows[1:]:
        if row["error_conflict"]:
            warnings.append(row["object"]+" delayed by geometric error (>20% diameter reduction)")
        if row["entry_m"] > p.far_m:
            warnings.append(row["object"]+" enters beyond the useful range")
    report["lod_settings_text"] = budget.clipboard(rows)


class Pipeline:
    def __init__(self,ctx,state,action,settings):
        self.ctx, self.state = ctx,state
        self.procs = []
        self.pending = None
        self.p = SimpleNamespace(**settings)
        self.action = action
        self.stage = ""
        self.report = None
        self.start = None
        self.source = state.source or ctx.active_object
        if not self.source or self.source.type != "MESH":
            raise ValueError("Choose a mesh in Object Mode")
        state.source = self.source
        self.unit = ctx.scene.unit_settings.scale_length
        self.iterator = self.run()

    def failure(self,msg):
        for proc in self.procs:
            stop(proc)
        # Let a cancelled stage remove its temporary objects.
        self.iterator.close()
        if self.pending:
            try:
                self.pending.hide_set(True)
                self.pending.hide_render = True
            except (RuntimeError,ReferenceError):
                pass
        self.state.status = "Stopped • "+self.stage
        self.state.error = msg
        if self.report:
            self.report["failure"] = dict(stage=self.stage,message=msg)
            try:
                save(self.state,self.report)
            except OSError:
                pass

    def wait(self, stage, folder):
        proc = self.procs[-1]
        while proc.poll() is None:
            self.state.status = f"{STAGES[stage]} • {int(time.perf_counter()-self.start)}s • "+last_line(folder)[:90]
            yield
        if proc.returncode:
            text = (folder/"log.txt").read_text(errors="replace")
            reason = "GPU out of memory" if "out of memory" in text.lower() else last_line(folder)[-240:]
            raise RuntimeError(reason+" — "+str(folder/"log.txt"))

    def flow(self, obj, target, root, paths=("direct","guided"), flexible=False):
        p = self.p
        jobs = launch_flow(obj,target,p,root,paths)
        self.procs += [proc for proc,_ in jobs]
        retries = []
        if flexible:
            # Keep the original guided solve running for meshes unsuitable for direct flow.
            step = min(15, p.flow_timeout/5)
            floor = min(target,p.min_quads)
            retries.append((step,max(floor,round(.9*target)),(p.quad_seed+1)%2147483648,p.sharp))
            if p.sharp and p.flow_relax:
                retries.append((2*step,target,p.quad_seed,False))
            else:
                retries.append((2*step,max(floor,round(.8*target)),(p.quad_seed+2)%2147483648,p.sharp))
        attempts = [target]
        timed_out = False
        begin, first = time.perf_counter(), None
        while True:
            now = time.perf_counter()-begin
            running = [proc for proc,_ in jobs if proc.poll() is None]
            ready = [proc for proc,job in jobs if (job/"result.npz").exists()]
            if first is None and any(proc.returncode == 0 for proc in ready):
                first = now
            timed_out = now >= p.flow_timeout
            grace = 8 if len(attempts)>1 else max(2*(first or 0),15)
            if timed_out or (first is not None and now >= first+grace):
                for proc in running:
                    stop(proc)
                break
            if retries and not ready and (not running or now >= retries[0][0]):
                _,count,seed,sharp = retries.pop(0)
                path = "guided" if jobs[0][0].returncode is not None else "direct"
                if len(running) >= 3:
                    stop(running[0])
                opts = SimpleNamespace(**dict(vars(p),quad_seed=seed,sharp=sharp))
                proc,job = launch_flow(obj,count,opts,root,(path,),requested=target)[0]
                jobs.append((proc,job))
                self.procs.append(proc)
                attempts.append(count)
            elif not running:
                break
            retry = f" • retry {len(attempts)-1} at {attempts[-1]:,}" if len(attempts)>1 else ""
            self.state.status = f"{STAGES[self.stage]} • {target:,} quads{retry} • {int(now)}s"
            yield
        found = []
        for _,job in jobs:
            if (job/"result.npz").exists():
                with np.load(job/"result.npz") as data:
                    found.append((json.loads(str(data["report"])),job))
        if not found:
            reason = f"timed out after {p.flow_timeout}s" if timed_out else "returned no mesh"
            counts = " / ".join(f"{n:,}" for n in attempts)
            raise RuntimeError(f"QuadriFlow {reason} at {counts} quads. See worker logs in {root}")
        report,job = min(found,key=lambda x:x[0]["score"])
        report["candidates"] = {str(folder.relative_to(root)) if len(attempts)>1 else r["path"]:r["score"]
                                for r,folder in found}
        report["attempted_targets"] = attempts
        return job,report

    def retopologize(self, obj, r):
        p,scale = self.p, self.unit
        a = geo.analyze(obj,scale)
        source = obj.data.copy()
        try:
            if p.quad_engine == "NEURAL":
                return (yield from self.neural(obj,source,a,r))
            target = budget.quad_target(a,p)
            job,q = yield from self.flow(obj,target,r["folder"],flexible=p.density=="BUDGET")
            if p.density == "ERROR":
                want = budget.quad_target(a,p,dict(faces=q["faces"],p99_m=q["p99"]*scale))
                r["quad_probe"] = dict(q,requested=target)
                if abs(math.log(want/q["faces"])) > .12:
                    try:
                        job,q = yield from self.flow(obj,want,r["folder"])
                        target = want
                    except RuntimeError as exc:
                        r["warnings"].append(f"Kept the {q['faces']:,} quad probe. {exc}")
            r["jobs"]["quad"] = str(job)
            q["requested"] = target
            geo.load_quads(obj,job)
            if p.sharp and not q["sharp"]:
                r["warnings"].append(f'QuadriFlow relaxed hard edges on retry. Got {q["faces"]:,} of {target:,} requested quads. Check creases.')
            elif q["solver_target"] != target or abs(q["faces"]/target-1) > .15:
                r["warnings"].append(f'Quads: asked for {target:,}, closest solution has {q["faces"]:,}')
            return q
        finally:
            if not source.users:
                bpy.data.meshes.remove(source)

    def neural(self, obj, source, a, r):
        p = self.p
        proc,folder = launch("quad",obj,p,r["folder"])
        self.procs.append(proc)
        r["jobs"]["quad"] = str(folder)
        yield from self.wait("quad",folder)
        with np.load(folder/"layouts.npz") as data:
            found = [dict(x,V=data[f"v{i}"].astype(float),F=data[f"f{i}"].astype(int))
                     for i,x in enumerate(json.loads(str(data["report"])))]
        shape = retopo.Surface(source,math.radians(p.feature_angle))
        best,tried = None,[]
        try:
            target = budget.quad_target(a,p)
            def attempt(item, target):
                nonlocal best
                try:
                    mesh,q = retopo.reshape(item["V"],item["F"],shape,target)
                except ValueError as exc:
                    r["warnings"].append(f'SQuadGen draw {item["draw"]}: {exc}')
                    return
                q.update(path="squadgen",loop_score=item["loop_score"],draw=item["draw"],division=item["division"])
                # Loops that close or end cleanly are what makes a layout easy to edit and to cut.
                q["score"] += 2*(1-item["loop_score"])
                tried.append({k:q[k] for k in ("draw","division","faces","irregular","loop_score","p99","folded","score")})
                if best is None or q["score"] < best[1]["score"]:
                    if best:
                        bpy.data.meshes.remove(best[0])
                    best = mesh,q,item
                else:
                    bpy.data.meshes.remove(mesh)
            for i,item in enumerate(found):
                self.state.status = f"Fitting layout {i+1} of {len(found)}"
                yield
                attempt(item,target)
            if best is None:
                raise RuntimeError("No SQuadGen layout could be fitted. Raise SQuadGen draws or repair the mesh")
            if p.density == "ERROR":
                probe,item = best[1],best[2]
                want = budget.quad_target(a,p,dict(faces=probe["faces"],p99_m=probe["p99"]*self.unit))
                r["quad_probe"] = probe
                if abs(math.log(want/probe["faces"])) > .12:
                    self.state.status = f"Fitting {want:,} quads"
                    yield
                    first,best = best,None
                    attempt(item,want)
                    if best is None:
                        best = first
                    else:
                        bpy.data.meshes.remove(first[0])
            mesh,q,_ = best
            best = None
            old,obj.data = obj.data,mesh
            if not old.users:
                bpy.data.meshes.remove(old)
        finally:
            shape.free()
            if best:
                bpy.data.meshes.remove(best[0])
        q["candidates"] = tried
        q["extraction_angle"] = found[0].get("sharp_angle",150)
        if q["extraction_angle"] == 90:
            r["warnings"].append("SQuadGen needed a 90° extraction retry. Check fine edges and small disconnected parts.")
        q["inference"] = json.loads((folder/"run/input/run_metrics.json").read_text())
        for line in (folder/"log.txt").read_text(errors="replace").splitlines():
            if line.startswith("Removed ") and "temporary extraction mesh" in line:
                r["warnings"].append(line+". Inspect small holes or enable Voxel remesh first.")
        worst = 100*q["max"]/shape.size
        if worst > p.neural_limit or q["folded"]:
            r["warnings"].append(f'Inspect quads: {worst:.1f}% largest error, {q["folded"]} folded. '
                                 'More SQuadGen draws or a higher quad count may help')
        if abs(q["faces"]/q["requested"]-1) > .15:
            r["warnings"].append(f'Quads: asked for {q["requested"]:,}, the layout allows {q["faces"]:,}')
        return q

    def proxy(self, obj, target, r):
        mesh = obj.data
        if any(len(f.vertices) != 4 for f in mesh.polygons):
            job,_ = yield from self.flow(obj,target,r["folder"])
            made = bpy.data.objects.new("seam_proxy",bpy.data.meshes.new("seam_proxy"))
            geo.load_quads(made,job)
            return made
        shape = retopo.Surface(mesh,math.radians(self.p.feature_angle))
        try:
            V,F,_,_ = loops.adapt(geo.array(mesh.vertices,"co",3,np.float32),geo.array(mesh.polygons,"vertices",4),
                                  target,retopo.project(shape))
        finally:
            shape.free()
        return bpy.data.objects.new("seam_proxy",retopo.quad_mesh("seam_proxy",V,F))

    def vote(self, obj, plan, r):
        p,proxy = self.p, None
        mesh = obj.data
        try:
            mesh.calc_loop_triangles()
            work = obj
            if len(mesh.loop_triangles) > p.seam_tris*1.5:
                work = proxy = yield from self.proxy(obj,p.seam_tris//2,r)
            proc,folder = launch("seams",work,p,r["folder"])
            self.procs.append(proc)
            r["jobs"]["seams"] = str(folder)
            yield from self.wait("seams",folder)
            with np.load(folder/"votes.npz") as data:
                pairs,scores = data["pairs"],data["scores"]
            info = dict(json.loads((folder/"timing.json").read_text()),seam_votes=p.seam_votes,
                        proxy=proxy is not None)
            votes = {}
            if p.seam_votes == "CHANCE":
                chance = scores[0]
                info.update(seam_chance=p.seam_chance,likely_edges=int((chance >= p.seam_chance).sum()))
                votes = layout.chance_votes(pairs,chance,p.seam_chance)
            else:
                on = scores > p.cut
                drawn = on[on.any(1)]
                info["empty_draws"] = int(len(on)-len(drawn))
                # One stray draw among empty ones is noise. It puts thin strips on smooth shapes.
                if len(drawn)*2 > len(on):
                    votes = {tuple(sorted(map(int,e))):1. for e,x in zip(pairs,layout.central_draw(drawn)) if x}
            if votes and proxy:
                votes = layout.transfer(votes,geo.array(proxy.data.vertices,"co",3,np.float32).astype(float),plan)
            return votes,info
        finally:
            if proxy:
                bpy.data.meshes.remove(proxy.data)

    def cut(self, obj, r):
        p,mesh = self.p,obj.data
        verts,faces = geo.array(mesh.vertices,"co",3,np.float32), geo.polygons(mesh)
        votes,info = {},{}
        if p.seam_engine == "HYBRID":
            try:
                votes,info = yield from self.vote(obj,layout.Layout(verts,faces),r)
                if not votes:
                    found = "SeamPrep found no likely seams." if p.seam_votes == "CHANCE" else "Most SeamPrep draws had no seams."
                    r["warnings"].append(found+" Seams come from the layout solver and the quad flow alone.")
            except (RuntimeError,OSError,ValueError) as exc:
                r["warnings"].append(f"SeamPrep unavailable, used the layout solver alone. {exc}")
        limit,best = p.island_curvature,None
        angles = (p.seam_angle*.5,p.seam_angle)
        plan = layout.Layout(verts,faces,votes,limit,angles)
        chosen,s = plan.solve()
        for attempt in range(6):
            self.state.status = f"Seam layout • unwrap check {attempt+1}"
            yield
            geo.mark_seams(mesh,plan.pairs(chosen))
            trial = bpy.data.objects.new("uv_trial",mesh.copy())
            self.ctx.scene.collection.objects.link(trial)
            try:
                uv = geo.unwrap(self.ctx,trial,p,final=False)
            except ValueError:
                uv = dict(overlap=1.,scale_spread=99.,stretch_p95=99.,overlap_pairs={},texels={})
            finally:
                bpy.data.meshes.remove(trial.data)
                geo.activate(self.ctx,obj)
            doubled = plan.folded(chosen,uv.pop("overlap_pairs"),uv.pop("texels"))
            bent = max(0,uv["scale_spread"]-p.uv_spread)+max(0,uv["stretch_p95"]-1.6)
            flaw = bent+(sum(map(len,doubled)) and .05*len(doubled)+10*uv["overlap"])
            s.update(info,curvature_limit_deg=limit,folded_islands=len(doubled),trial_uv=uv,attempts=attempt+1)
            if best is None or flaw < best[0]:
                best = flaw,set(chosen),s
            if flaw <= 0:
                break
            if bent:
                limit *= .65
                plan = layout.Layout(verts,faces,votes,limit,angles)
                chosen,s = plan.solve()
            else:
                # Only the islands that fold over themselves need another cut.
                chosen,s = plan.split(set(chosen),doubled)
        geo.mark_seams(mesh,plan.pairs(best[1]))
        return best[2]

    def run(self):
        ctx,state,p,unit = self.ctx,self.state,self.p,self.unit
        src = self.source
        fresh = self.action in ("full","analyze") or not state.result
        if self.action in ("refresh","export") and fresh:
            raise ValueError("Run Analyze Asset or generate LODs first")
        if fresh:
            Path(p.output).mkdir(parents=True,exist_ok=True)
            label = bpy.path.clean_name(src.name)[:45] or "Asset"
            folder = tempfile.mkdtemp(prefix=label+"_",dir=p.output)
            r = dict(asset=label, source=src.name, folder=folder, unit_m=unit, settings=vars(p),
                     analysis={}, objects={}, durations_s={}, warnings=[], jobs={}, stage_settings={},
                     collection=collection(ctx,label+" • Preparation").name)
        else:
            r = json.loads(state.result)
            if src.name != r["source"] or unit != r["unit_m"]:
                raise ValueError("Source or units changed. Run Analyze Asset first")
            # A 0.2.0 scene may contain cuts, UVs and LODs from a simplified
            # working mesh. Keep its benchmark and Blender objects intact.
            if "reduce" in r["objects"]:
                if self.action not in ("seams","quad","voxel"):
                    raise ValueError("This run used a reduced mesh. Run SeamPrep on the original topology first.")
                Path(p.output).mkdir(parents=True,exist_ok=True)
                previous = r["folder"]
                r["folder"] = tempfile.mkdtemp(prefix=r["asset"]+"_",dir=p.output)
                r["resumed_from"] = previous
                for field in ("objects","analysis","jobs","stage_settings","durations_s"):
                    r[field] = {k:v for k,v in r[field].items() if k in ("analyze","voxel","quad")}
                for field in ("reduce","seams","uv","base","plan","lods","lod_collection",
                              "lod_settings_text","threshold_warnings"):
                    r.pop(field,None)
                r["warnings"] = []
                r["total_seconds"] = sum(r["durations_s"].values())
        self.report = r
        group = bpy.data.collections.get(r["collection"])
        if not group:
            raise ValueError("Preparation collection missing. Analyze again")
        r.pop("failure",None)
        stages = [k for k in STAGES if k!="voxel" or p.use_voxel] if self.action=="full" else [self.action]
        if self.action == "quad" and p.use_voxel:
            cached = bpy.data.objects.get(r["objects"].get("voxel",""))
            previous = r["stage_settings"].get("voxel",{})
            analyzed = bpy.data.objects.get(r["objects"].get("analyze",""))
            if (cached is None or analyzed is None or
                r["voxel"].get("input_signature") != geo.signature(analyzed) or
                any(previous.get(k) != getattr(p,k)
                    for k in ("factor","override_m","minimum_m","max_cells"))):
                stages.insert(0,"voxel")
        if fresh and stages[0] != "analyze":
            stages.insert(0,"analyze")
        for stage in stages:
            self.stage = stage
            state.status = STAGES[stage]
            yield
            self.start = time.perf_counter()
            if ctx.mode != "OBJECT":
                raise ValueError("Return to Object Mode before processing")
            if stage=="refresh":
                if not r.get("lods"):
                    raise ValueError("Generate LODs before recalculating")
                merged = dict(r["settings"])
                for k in ("width","height","fov","visible","coverage","area_px","near_m","far_m",
                          "error_px","seed","variation","manual_tris"):
                    merged[k] = getattr(p,k)
                update_transitions(r,SimpleNamespace(**merged))
                r["settings"] = merged
            elif stage != "export":
                r["settings"] = vars(p)
            prior = MESHES[:MESHES.index(stage)] if stage in MESHES else MESHES
            if stage=="quad":
                prior = ("voxel",) if p.use_voxel else ("analyze",)
                if p.use_voxel and "voxel" not in r["objects"]:
                    raise ValueError("Voxel mesh missing. Retry Voxel Remesh.")
            key = next((k for k in reversed(prior) if k in r["objects"]),None)
            obj = bpy.data.objects.get(r["objects"][key]) if key else src
            if obj is None:
                raise ValueError(f"Missing {key} intermediate. Retry that stage")
            if stage in MESHES:
                name = r["asset"]+"_"+stage
                new = geo.duplicate(ctx,obj,name,group)
                self.pending = new
                geo.activate(ctx,new)
                if stage == "voxel":
                    r["voxel"] = budget.voxel(geo.analyze(new,unit),p)
                    r["voxel"]["input_signature"] = geo.signature(obj)
                    if r["voxel"]["limited"]:
                        r["warnings"].append("Voxel size increased by workload or minimum size")
                    new.data.remesh_voxel_size = r["voxel"]["size_m"]/unit
                    new.data.remesh_voxel_adaptivity = 0.
                    if "FINISHED" not in bpy.ops.object.voxel_remesh():
                        raise ValueError("Voxel remeshing failed")
                elif stage in ("quad","seams"):
                    before = geo.signature(new)
                    if stage=="quad":
                        r["quad"] = yield from self.retopologize(new,r)
                        r["quad"].update(input_stage=key,input_object=obj.name,input_signature=before)
                    else:
                        r["seams"] = yield from self.cut(new,r)
                        if geo.signature(new) != before:
                            raise ValueError("Marking seams changed geometry or topology")
                        r["seams"].update(input_object=obj.name,input_signature=before)
                    if ctx.mode != "OBJECT":
                        raise ValueError("Return to Object Mode before processing")
                elif stage=="uv":
                    r["uv"] = geo.unwrap(ctx,new,p)
                    r["uv"].pop("overlap_pairs")
                    r["uv"].pop("texels")
                    high = bpy.data.objects.get(r["objects"].get("analyze",""))
                    if p.bake_color and high is None:
                        r["warnings"].append("Analyzed mesh missing. Run Analyze Asset again for texture transfer.")
                    if p.bake_color and high and any(high.data.materials):
                        state.status = "Baking source base color"
                        yield
                        try:
                            color = bake.transfer(ctx,high,new,p)
                            r["uv"]["base_color"] = color
                            if color["omitted"]:
                                r["warnings"].append("Base color only. Unbaked inputs include "+", ".join(color["omitted"]))
                        except (ValueError,RuntimeError,TypeError) as exc:
                            r["warnings"].append(f"Base color bake failed. {exc}")
                    if r["uv"]["collapsed"] or r["uv"]["outside_tile"] or r["uv"]["overlap"] > .005:
                        r["warnings"].append(f'Inspect UVs: {r["uv"]["collapsed"]} collapsed triangles, '
                                             f'{100*r["uv"]["overlap"]:.1f}% overlap')
                stats = geo.analyze(new,unit)
                check_mesh(stats,stage,r["warnings"])
                if stage=="voxel" and (stats["degenerate"] or stats["nonmanifold"]):
                    raise ValueError("Invalid remesh. Adjust voxel size and retry")
                if stage=="voxel" and self.action=="voxel":
                    state.use_voxel = p.use_voxel = True
                if stage=="analyze":
                    if not p.use_voxel and (stats["degenerate"] or stats["zero_edges"] or stats["nonmanifold"]):
                        r["warnings"].append("Damaged input geometry. Consider enabling Voxel remesh first before retopology.")
                    stats["source_scale"] = list(src.matrix_world.to_scale())
                    stats["estimated_coverage"] = p.coverage
                    r["voxel"] = budget.voxel(stats,p)
                    r["source_budget"] = budget.plan(stats,p)
                    if r["voxel"]["limited"]:
                        r["warnings"].append("Proposed voxel size limited by safety settings")
                for later in MESHES[MESHES.index(stage)+1:]:
                    for k in ("objects","analysis","jobs","stage_settings"):
                        r[k].pop(later,None)
                    if later in ("quad","seams","uv"):
                        r.pop(later,None)
                self.pending = None
                r["objects"][stage] = new.name
                r["analysis"][stage] = stats
                if obj != src:
                    obj.hide_set(True)
                    obj.hide_render=True
                geo.activate(ctx,new)
            if stage not in ("export","refresh"):
                for k in ("plan","lods","lod_rejections","base","lod_collection","lod_settings_text","threshold_warnings"):
                    r.pop(k,None)
            if stage in ("plan","lod"):
                r["base"] = geo.analyze(obj,unit)
                r["plan"] = budget.plan(r["base"],p)
                if stage=="lod":
                    yield from generate(ctx,obj,r,p,unit,state)
                    update_transitions(r,p)
                    obj.hide_set(True)
                    obj.hide_render=True
            if stage not in ("export","refresh"):
                r["stage_settings"][stage] = vars(p)
                for downstream in list(STAGES)[list(STAGES).index(stage)+1:]:
                    r["durations_s"].pop(downstream,None)
                    r["stage_settings"].pop(downstream,None)
            if stage=="export":
                save(state,r)
            r["durations_s"][stage] = time.perf_counter()-self.start
            r["total_seconds"] = sum(r["durations_s"].values())
            save(state,r)
        state.status = "Complete • "+STAGES[stages[-1]]
