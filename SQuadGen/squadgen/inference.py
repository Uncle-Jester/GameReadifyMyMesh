"""External-process API suitable for Blender and ComfyUI callers (stdlib only)."""
from pathlib import Path
import subprocess
import sys


def retopologize(input_mesh, output_dir, *, python=sys.executable,
                 checkpoints=None, resolution=4096, query_batch=4096,
                 mixed_precision=True, extract_div=0, device='cuda'):
    root = Path(__file__).resolve().parents[1]
    checkpoints = Path(checkpoints or root / 'checkpoints/ckpts').resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    source = Path(input_mesh).resolve()
    command = [str(python), str(root / 'infer_sqdiffuse.py'), '--input', str(source),
               '--results_dir', str(output), '--name', 'run',
               '--ae_config', str(root / 'squadgen/network/config/sqvae_geomae.yaml'),
               '--model_config', str(root / 'squadgen/network/config/sqdiffuse.yaml'),
               '--ae_pth', str(checkpoints / 'sqvae_geomae.safetensors'),
               '--model_pth', str(checkpoints / 'sqdiffuse.safetensors'),
               '--res', str(resolution), '--n_max_query', str(query_batch),
               '--n_gen', '1', '--mix_precision', str(mixed_precision),
               '--extract_div', str(extract_div), '--device', device, '--is_skip', '0']
    subprocess.run(command, cwd=root, check=True)
    result = output / 'run' / source.stem / 'gen_000/extracted_quad.ply'
    if not result.is_file() or result.stat().st_size == 0:
        raise RuntimeError(f'Missing quad mesh: {result}')
    return result
