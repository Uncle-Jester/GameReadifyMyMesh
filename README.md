# Mesh Prep for Blender

Mesh Prep turns a mesh into editable quads, marks seams, unwraps and packs UVs, and builds LODs for Unreal Engine. It keeps the original object and estimates when each LOD should appear on screen.

For a first run, all you need is **Blender 5.2** and **SimplyFive Light** (tested with 1.5.0). The optional AMD GPU setup adds SQuadGen for retopology and SeamPrep for seam placement.

## Install the add-on

Install and enable SimplyFive Light in Blender. If you already have `MeshPrep.zip`, skip the build step. (At some point i will make the build a github action like with the rest of my repos, but this one is a little bit trickier so i cant be bothered to do it at this very moment)

To build the add-on, open a terminal in the folder containing this README.

**Windows PowerShell**

```powershell
$files = Get-ChildItem .\mesh_prep\*.py | ForEach-Object { "mesh_prep/$($_.Name)" }
tar.exe -a -cf MeshPrep.zip $files
```

**Linux**

```bash
zip -q MeshPrep.zip mesh_prep/*.py
```

1. In Blender, go to **Edit > Preferences > Add-ons > Install from Disk**. Select `MeshPrep.zip` and enable **Mesh Prep • Unreal LOD**. Keep this ZIP compressed.
2. In the 3D View, press **N** and open **Mesh Prep > Tool paths**.
3. Check that **SimplyFive Light** points to the extension folder containing `mesh_ops.py` and either `lodgen_meshopt.dll` (Windows) or `lodgen_meshopt.so` (Linux). Choose a writable **Benchmark folder** for results and logs.

## Run your first mesh

1. Select one mesh in **Object Mode**. Click **Use active**, then **Analyze Asset**.
2. Choose **QuadriFlow** under **Quads** and **Layout solver only** under **Seams**. Both run on the CPU. For a quick test, try an icosphere with **Density > Quad count** set to 400.
3. Click **Run Full Pipeline**. Press **Esc** to cancel.
4. Inspect the quads, seams, UVs and LODs. You can retry individual stages. Save the Blender file to keep the generated objects and any baked texture.
5. Use **Copy LOD Settings** to copy the screen sizes for Unreal. Disable automatic LOD distances in Unreal and check the transitions in your scene.

## Optional AMD GPU setup

Use Python 3.12 and keep the project folder on disk. Each model runs in its own virtual environment outside Blender. The setup was tested on a Radeon RX 7900 GRE (16 GB) with PyTorch 2.9.1 and ROCm 7.2.1.

**Unpack SeamPrep before installing it.** The 28 files in `seamprep/checkpoints/archive/` form one split ZIP. Keep them together. The first command for each platform joins the parts, extracts `model.safetensors` beside `seamprep/checkpoints/night/config.json` and verifies the checksum. Allow about 6 GB of free space for extraction. SQuadGen downloads another 4 GB of weights. The Python environments need additional space.

### Windows

Install Python 3.12 x64 and a compatible [AMD driver](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/windows/install-pytorch.html). For SQuadGen, install Visual Studio Build Tools with **Desktop development with C++**, the x64 MSVC toolset and a Windows SDK.

Run these commands in PowerShell from the project folder.

```powershell
py -3.12 .\seamprep\unpack.py
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\windows\install.ps1 -Model Both
.\windows\start-blender.cmd
```

To install just one model, replace `Both` with `SeamPrep` or `SQuadGen`. Skip unpacking if you only want SQuadGen. For a custom Blender location, run `.\windows\start-blender.cmd "D:\Blender\blender.exe"`. The installer saves the project path for future desktop launches.

### Linux

Install the AMD driver, ROCm 7.2.1 libraries, Python 3.12 with venv support, a C++17 compiler, Make, GLU and OpenGL. On Ubuntu the graphics libraries are `libglu1-mesa` and `libopengl0`.

Run these commands from the project folder. You can skip the lines for either model.

```bash
python3.12 seamprep/unpack.py
export PYTHON=python3.12
bash seamprep/rocm/install.sh
bash SQuadGen/rocm/install.sh
bash SQuadGen/rocm/build_quadtools.sh
SQuadGen/.venv/bin/python SQuadGen/rocm/download_checkpoints.py
MESH_PREP_ROOT="$PWD" blender
```

### Use the models

In **Mesh Prep**, select **SQuadGen** under **Quads** and **SeamPrep + layout solver** under **Seams**. You can pair either model with the CPU option for the other stage. If SeamPrep produces too few votes, the layout solver can finish the seams on its own.

Older scenes may keep saved paths. Check **Tool paths** against the folders below. Each project's Python executable is in `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Linux.

| Project | Weights |
| --- | --- |
| `SQuadGen/` | `SQuadGen/checkpoints/ckpts/` |
| `seamprep/` | `seamprep/checkpoints/night/` |

## Tips and troubleshooting

- **Missing details or folded faces** — Use **Select folded faces** to inspect the result. For overlapping shells or degenerate triangles, try **Voxel remesh first**. Check the copy for rounded corners or lost details.
- **Textures** — Connect a Principled BSDF directly to each source material output. Mesh Prep bakes Base Color to the new UVs at 2048 × 2048 by default. Other maps and original UVs do not transfer. Adjust **Advanced settings > Texture transfer > Projection distance** if the bake misses areas or nearby surfaces bleed together. Retry **Unwrap & Pack**, then **Generate LODs**. Use **Image > Save As** to export the packed texture.
- **Missing LODs** — Try a higher reduction ratio for a gentler first step. **Open benchmark folder** shows logs and `metadata.json`, including rejected levels, solver retries and GPU usage.
- **Updated QuadTools** — Rebuild with `bash SQuadGen/rocm/build_quadtools.sh` on Linux or `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\windows\build-quadtools.ps1 -CMake .\SQuadGen\.venv\Scripts\cmake.exe` on Windows.

## NVIDIA GPU support

CUDA support for SQuadGen and SeamPrep is a work in progress. The current GPU installers target AMD GPUs with ROCm. (Which i know is funny since they are basically already CUDA only projects on their own... but i ported them for this pipeline, and the installers currently target team red hardware only)

## Credits

Mesh Prep includes modified SQuadGen inference code (MIT), with removed external dependencies that would have "Research Only" or other restrictive licences.

SeamPrep is inspired by the SeamFlow architecture. See the [SeamPrep guide](seamprep/code/readme.md) for training and fine-tuning.
