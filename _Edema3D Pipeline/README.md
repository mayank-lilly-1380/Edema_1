# Edema3D Pipeline

Phone-video foot reconstruction for edema tracking.

This project is intentionally separate from the Gaussian Splatting and general
neural-surface experiments. Its target is measurable foot shape and volume, not
photorealistic rendering.

```text
phone video/photos
  -> frames
  -> VGGT pose-free cameras + coarse point cloud
  -> fast path: clean point cloud -> Poisson mesh -> measurements
  -> high-fidelity path: VGGT poses -> Nerfstudio transforms.json -> NeuS mesh
```

## Why This Shape

For Edema3D, the clinically useful output is a stable surface/volume estimate.
The default path avoids COLMAP because phone foot videos can be short,
texture-poor, handheld, and unrigged. VGGT gives camera poses and coarse
geometry directly. The fast path produces a mesh quickly. The NeuS path is only
for scans that need a cleaner watertight surface.

NeRF and 3D Gaussian Splatting are not primary reconstruction paths here. They
are more useful later for patient-facing visualization.

## Setup

```bash
cd "_Edema3D Pipeline"
python -m pip install -U pip
python -m pip install -r requirements.txt
```

VGGT is expected in one of these places:

```text
_Edema3D Pipeline/third_party/vggt
VGGT_ROOT=/path/to/vggt
../_Neural Surface Rendering/third_party/vggt
```

The optional NeuS path needs Nerfstudio/SDFStudio commands on `PATH`:

```text
ns-train
ns-export
```

NeuS training is expected to run on an NVIDIA CUDA environment. The notebook
can still run frame extraction, VGGT, fast meshing, and measurement without
CUDA if VGGT runs on your available device.

## Notebook

Open:

```text
notebooks/edema3d_vggt_neus_pipeline.ipynb
```

Outputs default to:

```text
~/edema3d_runs/edema3d_pipeline/data/runs/<run-name>/
```

## Measurement Caveat

VGGT reconstruction scale is not metric by itself. Length, width, height, and
volume are in reconstruction units until you calibrate scale. Use a known foot
length, a visible scale marker, an ArUco board, or another controlled scale
reference before treating values as millimeters or milliliters.

For longitudinal edema tracking, keep capture protocol consistent:

- same phone camera mode
- same scan distance and orbit
- foot supported in the same posture
- scale marker visible in every scan
- diffuse lighting and minimal motion blur

## Outputs

```text
frames/                         extracted video frames
vggt/                           VGGT point cloud, poses, diagnostics
outputs/point_clouds/           cleaned point clouds
outputs/meshes/                 Poisson mesh and optional NeuS mesh
neus/nerfstudio_data/           VGGT-pose Nerfstudio dataset
neus/train/                     NeuS training outputs
neus/exports/                   exported NeuS mesh
reports/                        JSON reports and measurements
run_manifest.json               run summary
```
