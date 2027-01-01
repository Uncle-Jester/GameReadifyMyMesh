import json
import os
from pathlib import Path
import sys
import numpy as np

stage, folder = sys.argv[1:]
job = Path(folder)
cfg = json.loads((job / "settings.json").read_text())
data = np.load(job / "input.npz", allow_pickle=False)
vertices, triangles = data["vertices"], data["triangles"]
if stage == "quad":
    sys.path.insert(0, str(Path.cwd()))
    import infer_sqdiffuse
    import torch
    from plyfile import PlyData

    extraction = infer_sqdiffuse.quadtool("QuadExtraction")
    quality = infer_sqdiffuse.quadtool("QuadQuality")
    if not torch.cuda.is_available():
        raise RuntimeError("SQuadGen needs a working GPU. Run the GPU check or select QuadriFlow.")
    print(f"Loading SQuadGen on {torch.cuda.get_device_name()}", flush=True)
    source = job / "input.ply"
    with source.open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\n"
                      f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
                      f"element face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        vertices.astype("<f4").tofile(stream)
        faces = np.empty(len(triangles), dtype=[("count","u1"),("indices","<i4",3)])
        faces["count"], faces["indices"] = 3, triangles
        faces.tofile(stream)
    ck = Path(cfg["quad_weights"])
    sys.argv = ["infer_sqdiffuse.py", "--input", str(source), "--results_dir", str(job),
                "--name", "run", "--device", "cuda", "--is_skip", "0",
                "--ae_config", "squadgen/network/config/sqvae_geomae.yaml",
                "--model_config", "squadgen/network/config/sqdiffuse.yaml",
                "--ae_pth", str(ck / "sqvae_geomae.safetensors"),
                "--model_pth", str(ck / "sqdiffuse.safetensors"),
                "--res", str(cfg["latents"]), "--n_max_query", str(cfg["queries"]),
                "--mix_precision", str(cfg["bf16"]), "--n_gen", str(cfg["quad_draws"]),
                "--ode_steps", str(cfg["quad_steps"]), "--fields_only"]
    infer_sqdiffuse.main()

    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    run = job / "run/input"

    def extract(item):
        # Each color split can preserve corners lost by the other.
        draw, div, angle = item
        folder = run / f"gen_{draw:03d}"
        name = f"div{div}" if angle == 150 else f"div{div}_angle{angle}"
        out = folder / name / "quads.ply"
        out.parent.mkdir()
        log = out.parent / "log.txt"

        def reject(reason):
            message = f"Draw {draw+1}, division {div}, sharp angle {angle}: {reason}"
            with log.open("ab") as stream:
                stream.write(("\n"+message+"\n").encode())
            print(message, flush=True)

        proc = subprocess.run([extraction, "-i", run / "gt_mesh_subdiv.ply", "-f", folder / "extract_mesh.npz",
                               "-o", out, "--ringsize=8", "-a", str(angle), f"--div={div}", "-t", "0.1", "-s", "3", "-r", "15"],
                              capture_output=True)
        log.write_bytes(proc.stdout + proc.stderr)
        if proc.returncode:
            return reject(f"QuadExtraction exited 0x{proc.returncode & 0xffffffff:08X}")
        if not out.exists():
            return reject("QuadExtraction wrote no mesh")
        mesh = PlyData.read(out)
        loops = mesh["face"]["vertex_indices"]
        if not len(loops) or any(len(f) != 4 for f in loops):
            return reject("Empty mesh or non-quad faces")
        result = subprocess.run([quality, "-i", out, "-j", out.parent, "-v"], capture_output=True)
        with log.open("ab") as stream:
            stream.write(result.stdout + result.stderr)
        if result.returncode:
            return reject(f"QuadQuality exited 0x{result.returncode & 0xffffffff:08X}")
        parts = [x for f in out.parent.glob("*.json") for x in json.loads(f.read_text())]
        total = sum(x["NumOfFaces"] for x in parts)
        simple = sum(x["NumOfFaces"]*(x["FratioN"]+x["EratioN"])/2 for x in parts)/total if total else 0.
        return dict(draw=draw, division=div, sharp_angle=angle, faces=len(loops), loop_score=simple), \
            np.column_stack([mesh["vertex"][k] for k in "xyz"]), np.stack(loops)
    print("Extracting quad layouts", flush=True)
    with ThreadPoolExecutor(min(8, max(2, (os.cpu_count() or 4)//2))) as pool:
        # Dense detail can overconstrain feature tracing. Reuse the same predicted
        # fields and retain only stronger creases if every normal layout failed.
        for angle in (150, 90):
            if angle == 90:
                print("Retrying extraction at 90 degrees using saved SQuadGen predictions", flush=True)
            jobs = [(k, d, angle) for k in range(cfg["quad_draws"]) for d in (0, 1)]
            found = [x for x in pool.map(extract, jobs) if x]
            if found:
                break
    if not found:
        raise RuntimeError("Quad extraction failed at 150 and 90 degrees. Inspect the draw logs or try QuadriFlow.")
    arrays = {f"v{i}": v for i, (_, v, _) in enumerate(found)} | {f"f{i}": f for i, (_, _, f) in enumerate(found)}
    np.savez(job / "layouts.npz", report=json.dumps([r for r, _, _ in found]), **arrays)
elif stage == "seams":
    import time
    import torch
    sys.path.insert(0, str(Path.cwd() / "code"))
    from seamprep import preprocess_mesh, SeamPipeline

    start = time.perf_counter()
    mesh = preprocess_mesh(vertices, triangles, original_edges=data["edges"])
    if not torch.cuda.is_available():
        raise RuntimeError("SeamPrep needs a working GPU. Run the GPU check or select Layout solver only.")
    gpu = torch.cuda.get_device_name()
    precision = "bf16" if cfg["bf16"] else "fp32"
    print(f"Loading SeamPrep • {len(mesh.edges):,} model edges • {gpu} • {precision}", flush=True)
    pipe = SeamPipeline.from_pretrained(cfg["seams_weights"], device="cuda")
    torch.cuda.synchronize()
    ready = time.perf_counter()
    draws = []
    count, steps = cfg["seam_seeds"], cfg["steps"]
    if cfg["seam_votes"] == "CHANCE":
        print(f"SeamPrep seam probability • {count} passes", flush=True)
        steps = 1
        draws.append(pipe.predict_probabilities(mesh, draws=count, seed=cfg["flow_seed"],
                                                surface_noise=cfg["surface_augment"], precision=precision))
        count = 0
    for k in range(count):
        def progress(i, n):
            done = (k*n+i)/(count*n)
            left = (time.perf_counter()-ready)*(1-done)/done
            print(f"SeamPrep draw {k+1}/{count} • step {i}/{n} • ~{left:.0f}s left", flush=True)
        # The model often draws "no seams at all" on smooth shapes. Other seeds decide differently.
        pred = pipe.predict_layout(mesh, steps=steps, threshold=cfg["cut"],
                                   surface_noise=cfg["surface_augment"], seed=cfg["flow_seed"]+k,
                                   precision=precision, progress_callback=progress)
        draws.append(pred.scores)
    if not np.isfinite(draws).all():
        raise ValueError("Nonfinite seam scores")
    pairs = [(pair, i) for i, group in enumerate(mesh.source_edges) for pair in group]
    np.savez(job / "votes.npz", pairs=np.array([p for p, _ in pairs]).reshape(-1, 2),
             scores=np.stack(draws)[:, [i for _, i in pairs]])
    timing = dict(gpu=gpu, precision=precision, model_edges=len(mesh.edges), steps=steps, seeds=cfg["seam_seeds"], setup_s=ready-start,
                  inference_s=time.perf_counter()-ready, peak_vram_bytes=torch.cuda.max_memory_allocated())
    (job / "timing.json").write_text(json.dumps(timing, indent=2))
else:
    raise ValueError(stage)
