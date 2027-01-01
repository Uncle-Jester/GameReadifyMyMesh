# SeamPrep

Predicts UV seams on triangle meshes for Mesh Prep, and can be fine-tuned on your
own assets. Run the commands below from the folder that holds
`code/`, `checkpoints/` and `.venv/`.

## Training data

Put meshes in one folder (subfolders are fine):

- `.glb`, `.gltf`, `.obj` or `.ply` **with UVs**. Seams are read from where the
  UV islands split.
- `.npz` with `vertices [V, 3]`, `triangles [F, 3]`, `seams [S, 2]` and
  optionally `edges [E, 2]`. This is Mesh Prep's `input.npz` plus a list of the
  seam edges as vertex pairs.

Open mesh boundaries always count as seams, as in the original training. Files
without UVs or seams, with more than 45,000 edges (`--max-edges`), or with over 60% seam edges
are skipped, and the reason is printed. Train on the same mesh density you plan
to use the model on. Mesh Prep's **SeamPrep triangles** setting (default 1,600,
maximum 12,000) decides what the model sees there: denser meshes are swapped for
a light proxy of about that size first.

## Training

Training starts from `checkpoints/night`, our own trained model. Use `--base` to
start from another checkpoint.

```powershell
$py = ".\.venv\Scripts\python.exe"

# LoRA: small add-on layers in every transformer block
& $py -m seamprep.train --data D:\meshes --out runs\lora1 --strategy lora

# Last N transformer blocks, plus the output layer
& $py -m seamprep.train --data D:\meshes --out runs\last4 --strategy last_n --last-n 4

# Layer freeze: name what stays fixed, train the rest
& $py -m seamprep.train --data D:\meshes --out runs\half --strategy freeze `
    --freeze surface_encoder edge_embedder to_cond multi_blocks fused_blocks.0-13
```

Parts that can be frozen: `surface_encoder`, `edge_embedder`, `to_cond`,
`multi_blocks` (0-3), `fused_blocks` (0-27), `final`, or anything inside them.
Ranges like `fused_blocks.0-13` work. The blocks run in the order multi 0-3,
then fused 0-27, and `--last-n` counts from the end of that list. `--last-n`
also limits LoRA to the last N blocks.

Measured on the RX 7900 GRE (16 GB), per mesh:

| Strategy | Trained | Pipeline-sized mesh | 12,000 edges |
| --- | --- | --- | --- |
| `lora`, rank 8 | 5.0M | 1.8 s, 3.7 GB | 9.4 s, 5.1 GB |
| `last_n`, 4 | 68M | 0.8 s, 4.2 GB | 2.9 s, 5.0 GB |
| `freeze`, as above | 236M | 1.1 s, 6.5 GB | 5.1 s, 6.9 GB |

Dense meshes fit too, but time grows with the square of the edge count. At
42,000 edges (28,000 triangles) LoRA takes 91 s and 9.7 GB per mesh, LoRA with
`--last-n 8` takes 34 s and 7.7 GB, and `last_n` 4 takes 24 s and 7.8 GB.

A step is 4 meshes (`--batch`) and a run is 1,000 steps (`--steps`). See
`--help` for the rest. To continue a stopped run, repeat its command with
`--resume`.

10% of the meshes are held out for validation. If your set has variants of the
same asset, use `--val-data` with a separate folder so they cannot land on both
sides. Each run folder contains:

- `log.jsonl`: training loss, and `val_loss`, precision, recall and F1. Step 0
  is the model before this run, so later rows show whether training helped.
  If `val_loss` barely moves, raise `--lr` (default 3e-4 for LoRA, 3e-5
  otherwise); if it climbs, lower it or stop earlier.
- `best.safetensors` and `last.safetensors`: trained tensors at the lowest
  validation loss and at the last save.
- `state.pt`: everything `--resume` needs.

## Using the result

```powershell
& $py -m seamprep.export runs\lora1 checkpoints\my_seams
```

This writes a complete checkpoint. In Mesh Prep, set **SeamPrep weights** to
that folder. If the result strays too far from the model you started with, export again
with `--strength 0.5` for half the change. If the base checkpoint has moved since
training, add `--base <its folder>`.

## From Python

```python
from seamprep import SeamPipeline, preprocess_mesh

mesh = preprocess_mesh(vertices, triangles, original_edges=edges)
pipe = SeamPipeline.from_pretrained("checkpoints/night")
chance = pipe.predict_probabilities(mesh)  # 0 to 1 per edge, one pass per draw
layout = pipe.predict_layout(mesh)   # one complete layout, 50 passes
```

`mesh.source_edges` links each edge back to your vertex pairs. Mesh Prep's worker
uses `predict_layout` for **Full draws** and `predict_probabilities` for
**Seam probability**.

## Setup

```powershell
& $py -m pip install --no-deps -e code
& $py rocm\check_gpu.py
cd code; ..\.venv\Scripts\python.exe -m pytest
```

The first command registers the `seamprep` package. Run it again if `.venv` was
copied from elsewhere, or Python will import the other copy's code.
