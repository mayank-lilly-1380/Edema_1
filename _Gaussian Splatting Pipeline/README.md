# Gaussian Splatting Pipeline

A notebook-friendly pipeline for turning photos or video into a trained 3D Gaussian
Splatting scene:

```text
video/photos -> frames -> COLMAP/Nerfstudio data -> splatfacto train -> .ply splat export
```

This branch is intentionally separate from `_Neural Surface Rendering`; it uses
Gaussian splats as the final representation instead of NeRF/NeuS-style surfaces.

## Setup

Use a fresh Python environment with CUDA/PyTorch support if you are training on
an NVIDIA GPU.

```bash
cd "_Gaussian Splatting Pipeline"
python -m pip install -U pip
python -m pip install -r requirements.txt
```

You also need external command-line tools available on `PATH`:

- `ffmpeg` or `opencv-python`, only when the input is a video.
- `colmap`, used by `ns-process-data` for camera poses and sparse points.
- `ns-process-data`, `ns-train`, and `ns-export`, installed by Nerfstudio.

## Jupyter Notebook

Open:

```text
notebooks/gaussian_splatting_pipeline.ipynb
```

The notebook defaults to the existing shared video:

```text
../videos/cup_2.mp4
```

It also lists the other available workspace videos so you can switch the
`VIDEO_NAME` cell to `cup.mp4`, `cup_3.mp4`, `foot_2.mp4`, `foot_scan.mp4`, or
one of the raw sample turntables.

Run outputs are written to `~/gsp_runs/gaussian_splatting_pipeline/` by default
so Nerfstudio/COLMAP do not have to operate inside the OneDrive workspace path
with spaces.

`splatfacto` training requires a CUDA-enabled PyTorch environment. On a Mac CPU
or Apple MPS environment, the notebook will still run frame extraction and
Nerfstudio/COLMAP preparation, then skip training/export with a recorded reason
in `run_manifest.json`.

## Full Run

```bash
python -m gsp.cli run \
  --run-name cup_2_gaussian_01 \
  --input "../videos/cup_2.mp4" \
  --fps 2 \
  --matching-method sequential \
  --iterations 30000
```

For unordered photos, use `--matching-method exhaustive`. For a turntable or
walking video sequence, `sequential` is usually faster and more stable.

Outputs are isolated under:

```text
data/runs/<run-name>/
  frames/
  nerfstudio_data/
  train/
  exports/
  reports/
  run_manifest.json
```

The exported splat is written to `exports/*.ply`.

## NeuS Surface Notebook

Open the separate NeuS route here:

```text
notebooks/neus_pipeline.ipynb
```

It reuses the same frame extraction and Nerfstudio/COLMAP preparation stages,
then trains `neus-facto` and exports a surface mesh with `ns-export
marching-cubes`. Outputs are written to `~/gsp_runs/neus_pipeline/`.

## Stage-by-stage

```bash
python -m gsp.cli ingest --run-name cup_2_gaussian_01 --input "../videos/cup_2.mp4" --fps 2
python -m gsp.cli prepare --run-name cup_2_gaussian_01 --matching-method sequential
python -m gsp.cli train --run-name cup_2_gaussian_01 --iterations 30000
python -m gsp.cli export --run-name cup_2_gaussian_01
```

## Viewing

The exported `.ply` can be opened in common Gaussian splat viewers. If you keep
the Nerfstudio viewer enabled during training:

```bash
python -m gsp.cli train --run-name cup_2_gaussian_01 --viewer
```

## Notes for Foot/Object Scans

- Capture 80-200 sharp images with high overlap.
- Avoid glossy, transparent, or textureless backgrounds where possible.
- Keep exposure locked and motion blur low.
- Masking can help for difficult backgrounds, but the first version of this
  pipeline leaves images unmasked so COLMAP can use all available features.
