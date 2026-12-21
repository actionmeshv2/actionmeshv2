<div align="center">

<p>
<img src="https://github.com/user-attachments/assets/2fe5738a-d34c-4420-9364-17fec987bbad#gh-light-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
<img src="https://github.com/user-attachments/assets/b18c4309-efbd-43f7-a28c-4ebd32185749#gh-dark-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
</p>

<a href="https://rsabathier.com/">Remy Sabathier</a><sup>1,3</sup>,&nbsp;
<a href="https://d-novotny.github.io/">David Novotny</a><sup>2</sup>,&nbsp;
<a href="https://geometry.cs.ucl.ac.uk/">Niloy J. Mitra</a><sup>3</sup>,&nbsp;
<a href="https://tmonnier.com/">Tom Monnier</a><sup>1</sup>
<br>
<sup>1</sup>Meta Reality Labs&emsp;<sup>2</sup>SpAItial&emsp;<sup>3</sup>University College London

</div>

https://github.com/user-attachments/assets/80dd00be-aa39-430b-8687-d7d6345293f9

**ActionMeshV2** animates 3D assets, as meshes or 3D Gaussians, from videos of any length.
Give it a video and it returns an animated 3D asset. Give it a video and your own 3D asset,
and it makes that asset follow the motion in the video.

**Contents:** [Overview](#overview) · [How it works](#how-it-works) · [Installation](#installation) · [Quick start](#quick-start) · [Examples](#examples) · [Input](#input) · [Options](#options) · [Output](#output) · [Rendering](#rendering) · [Troubleshooting](#troubleshooting) · [License](#license) · [Citation](#citation)

## Overview

| Mode | You provide | You get |
|------|-------------|---------|
| **Video → 4D** | A video | A 3D asset generated from the first frame, animated to follow the video |
| **{Video + 3D} → 4D** | A video and a 3D asset | Your own asset, animated to follow the video |

Both modes work with either representation:

| Representation | Input asset | Animated output | Choose it when |
|----------------|-------------|-----------------|----------------|
| **Mesh** (default) | GLB or OBJ | One animated GLB; an input mesh keeps its topology, UVs and textures | You want to open the result in Blender or any glTF viewer |
| **3D Gaussians** | PLY | One PLY per frame | Your asset or your viewer uses Gaussian splats |

- **Long videos:** the asset's identity is extracted once and stays fixed, so it does not drift as the
  video gets longer. The authors show sequences of more than 100 frames.
- **Speed:** the authors report about 11× faster end-to-end generation than the original ActionMesh.
- **Editable motion:** the pose and the identity can be separated, so you can also drive an asset with
  [your own motion](#decouple--couple).

## How it works

ActionMeshV2 splits a 3D asset into two parts: its **identity** (the shape, which never changes) and
its **pose** (128 deformation nodes on the surface). Only the pose is animated.

```mermaid
flowchart LR
    A[3D asset] --> D[Decoupler]
    D --> I[Identity]
    D --> P[Reference pose<br>128 nodes]
    V[Video] --> M[Motion diffusion model]
    I --> M
    P --> M
    M --> N[Node positions and<br>rotations per frame]
    N --> O[Animated asset]
    I --> O
```

1. **Get the asset.** Use yours, or generate one from the first frame of the video with TripoSG
   (meshes) or TripoSplat (3D Gaussians).
2. **Decouple it** into its identity and its reference pose.
3. **Generate the motion.** A diffusion model, conditioned on the video and the identity, predicts how
   the nodes move over time.
4. **Apply the motion.** Meshes are deformed by their nodes. 3D Gaussians are rebuilt in every frame by
   the coupler, which combines the identity with each new pose.

## Installation

[View all releases](../../releases)

| Platform | Download | Run |
|----------|----------|-----|
| **Windows x64** | [actionmeshv2-x64.7z](../../releases) | Run installer → launch actionmeshv2 |
| **Linux x64** | [actionmeshv2-Linux-x64.run](../../releases) | `chmod +x` → run installer |
| **macOS Apple Silicon** | [actionmeshv2-macOS-arm64.dmg](../../releases) | Open DMG → drag to Applications |

## Quick start

Run these commands from the root of the repository. The inputs are included in `assets/`.

### Video → 4D

```bash
# Mesh
python inference/video_to_4d.py --input assets/alien --output output/alien
# 3D Gaussians
python inference/video_to_4d.py --input assets/robot_dance --representation gaussians --output output/robot_dance
```

### {Video + 3D} → 4D

The asset should be posed as the first frame of the video (see [Input](#input)).

```bash
# Mesh
python inference/video_to_4d.py --input assets/kangaroo --asset assets/kangaroo.glb --output output/kangaroo
# 3D Gaussians
python inference/video_to_4d.py --input assets/camel --asset assets/camel.ply --representation gaussians --output output/camel
```

> **Tip:** on a GPU with less memory, add `--low_vram` (`low_vram=True` in Python): same
> results, slower.

The animated mesh is saved as `animated.glb` in the output folder, and 3D Gaussians as PLY files in
`gaussians/` (see [Output](#output)).

### Python

The same pipeline from Python, for both modes:

```python
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.video import BackgroundRemover, load_frames, preprocess_frames, video_fps

amv2 = ActionMeshV2.from_pretrained(representation="mesh")  # representation="gaussians" for 3D Gaussians
frames = preprocess_frames(load_frames("video.mp4"), BackgroundRemover("cuda"))
animation = amv2.animate(frames, asset="mesh.glb")  # or "gaussians.ply" for 3D Gaussians; asset=None: Video → 4D
animation.save("output/", fps=video_fps("video.mp4"))  # 3D Gaussians: animation.save("output/")
```

### Decouple / couple

The factorization on its own: decouple an asset (mesh or 3D Gaussians) into its pose and its
identity, animate the pose in any way, then couple the identity with the new poses to decode
the asset in them:

```python
from actionmeshv2.pipeline import ActionMeshV2

amv2 = ActionMeshV2.from_pretrained(representation="mesh")  # representation="gaussians" for 3D Gaussians

# asset -> pose (its 128 reference nodes) + identity
factorization = amv2.decouple("mesh.glb")  # or "gaussians.ply"
pose, identity = factorization.node_positions, factorization.identity  # (128, 3), (L, 64)

# Animate the pose: node positions (T, 128, 3) and rotations from the reference pose
# (T, 128, 3, 3), in the frame of the asset
new_positions, new_rotations = ...

# new poses + identity -> the asset in each new pose
assets = amv2.couple(factorization, new_positions, new_rotations)  # T meshes or Gaussians
```

## Examples

We provide example inputs in `assets/`, with the output you should get, to test
your installation (commands in [Quick start](#quick-start)). The caption under each result is the
[rendering](#rendering) script and options used to make it:

| Example | Type | Expected output |
|---------|------|-----------------|
| `alien/` | Video → 4D, Mesh<br>Synthetic<br>91 frames | <img src="https://github.com/user-attachments/assets/733fa480-1117-42b4-8359-5baa94d29e82" width="120"><br><sub>`render_mesh_blender.py --azimuth -90 --fps 12`</sub> |
| `kangaroo/` + `kangaroo.glb` | {Video + 3D} → 4D, Mesh<br>Real<br>46 frames | <img src="https://github.com/user-attachments/assets/74d53073-c47c-415c-9f40-4aa288344795" width="120"><br><sub>`render_mesh_blender.py --azimuth 90`</sub> |
| `robot_dance/` | Video → 4D, 3D Gaussians<br>Synthetic<br>91 frames | <img src="https://github.com/user-attachments/assets/b3abc763-fdd3-40da-8ab1-c5e424af5488" width="120"><br><sub>`render_gaussians.py --fps 12`</sub> |
| `camel/` + `camel.ply` | {Video + 3D} → 4D, 3D Gaussians<br>Real<br>90 frames | <img src="https://github.com/user-attachments/assets/f6b6d1a3-c314-4822-ab1a-47e1bebed1c6" width="120"><br><sub>`render_gaussians.py --azimuth -90`</sub> |

## Input

- `--input`: a video file, or a folder of frames (sorted by file name), of at least 16 frames.
- `--asset` ({Video + 3D} → 4D): a mesh (GLB or OBJ) or 3D Gaussians (PLY), posed as the first
  frame of the video (pick it with `--start_frame`), with Y as up axis (the glTF convention).
  A mesh keeps its topology, UVs and textures.

> **Note:** the subject is cropped by its mask: the frames' own alpha, or else one from
> RMBG-1.4, which only handles simple, flat backgrounds (e.g. white). For real videos,
> extract the subject first, e.g. with the [SAM 2 demo](https://sam2.metademolab.com/demo).

**Checklist for a good result**

- The video has at least 16 frames.
- The subject is cut out (frames with alpha), or stands on a plain background.
- Your asset, if you provide one, has Y up and the same pose as the first frame used.

## Options

Options of `inference/video_to_4d.py`:

| Option | Description |
|--------|-------------|
| `--input` | Video file, or folder of frames |
| `--output` | Folder for the results |
| `--asset` | 3D asset to animate (GLB, OBJ or PLY). Without it, the asset is generated from the video |
| `--representation gaussians` | Use 3D Gaussians instead of a mesh |
| `--start_frame` | Frame of the video to start from, which the asset's pose should match |
| `--low_vram` | Use less GPU memory: same results, slower |
| `--local_dir` | Folder for the model weights, instead of the Hugging Face cache |
| `--save_frames` | Also save one mesh per frame |
| `--glb_format morph` | Save the GLB with one morph target per frame: exact, but larger than the default skin |

## Output

| | Mesh | 3D Gaussians |
|---|---|---|
| Animated asset | `animated.glb` (Blender, any glTF viewer): a glTF skin with up to 4 joints per vertex, or one morph target per frame with `--glb_format morph` (exact but larger)<br>`frames/mesh_###.glb`: one mesh per frame, with `--save_frames` | `gaussians/frame_###.ply`: the 3D Gaussians of every frame |
| Deformation nodes | `nodes.npz` | `nodes.npz` |

`nodes.npz` holds the deformation node positions `(T, K, 3)` and rotations `(T, K, 3, 3)` relative to the
reference pose, and the deformation node indices `(K,)` among the vertices or Gaussians of the reference asset.

## Rendering

The scripts in `rendering/` turn the outputs into videos, from a camera that frames the
whole animation. They are optional.

| | `render_mesh_blender.py` | `render_gaussians.py` | `render_mesh_pytorch3d.py` |
|---|---|---|---|
| Input | `animated.glb` | `gaussians/` | `animated.glb` |
| Result | The mesh with its textures (mint clay if it has none) | The 3D Gaussians, on white | A quick clay preview of the mesh |
| Needs | [Blender](https://www.blender.org/download/) >= 3.5 (nothing to install in Python) | gsplat (see [Installation](#installation)) | [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) |
| Command | `blender -b -P rendering/render_mesh_blender.py -- --input output/kangaroo/animated.glb` | `python rendering/render_gaussians.py --input output/camel/gaussians` | `python rendering/render_mesh_pytorch3d.py --input output/kangaroo/animated.glb` |

All three take `--azimuth`, `--elevation` and `--size`. Blender renders with Cycles, on
the GPU when there is one (the first GPU render compiles its kernels, for a few minutes).

## Troubleshooting

| Problem | What to try |
|---------|-------------|
| The GPU runs out of memory | Add `--low_vram` (`low_vram=True` in Python) |
| The subject is badly cropped, or background is left in | The automatic mask only handles simple, flat backgrounds. Extract the subject first and pass frames with alpha |
| Your asset does not follow the video well | Check that it has Y up and is posed as the first frame, or pick a closer frame with `--start_frame` |
| The animated GLB is slightly off from the exact deformation | The default skin is limited to 4 joints per vertex. Use `--glb_format morph` |
| The first Blender render seems stuck | The first GPU render compiles its kernels, for a few minutes |

## License

ActionMeshV2 is released under the FAIR Noncommercial Research License. The code, the weights and
their outputs are for noncommercial research uses only. See `LICENSE.txt` for the full terms.
The third-party models listed in [Model weights](#model-weights) have their own licenses.

## Citation

If you use ActionMeshV2 in your research, please cite:

```bibtex
@article{ActionMeshV2,
  author = {Remy Sabathier and David Novotny and Niloy J. Mitra and Tom Monnier},
  title = {ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation},
  year = {2026},
}
```
