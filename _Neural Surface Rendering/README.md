# Neural Surface Rendering

A notebook-first **learned reconstruction** pipeline for 3D foot scans:
video/photos → frame preparation → pose-free reconstruction → optional neural
surface refinement.

This is Path B, the learned sibling of `Classical SfM + MVS`.  It deliberately
skips classical feature matching, two-view geometry, and SfM: DUSt3R, MASt3R,
or VGGT jointly estimate geometry and camera poses in one reconstruction stage.

## Pipeline

```
video / photos → 1 frames → 2 quality → 4+5 pose-free recon → optional neural surface
                                      DUSt3R | MASt3R | VGGT       NeRF | NeuS
```

Stage 3 (classical feature detection/matching) is intentionally skipped.  The
numbering keeps this branch comparable to the classical pipeline.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/learned_reconstruction_pipeline.ipynb
```

For the local MASt3R route, select the installed Jupyter kernel **Python
(edema3d — learned reconstruction)**. It uses the official source checkout in
`third_party/mast3r` and automatically downloads the public checkpoint to the
Hugging Face cache on first use. The concrete runner is
[`tools/run_mast3r.py`](tools/run_mast3r.py); it exports `mast3r_pointcloud.ply`,
`mast3r_scene.glb`, `mast3r_poses.npz`, and `mast3r_result.json`.

Open the notebook, choose a `RUN_NAME`, point `INPUT` at a video or photo
directory, and set a method plus its runner command.  Model dependencies and
weights are *not* vendored into this repository; see [PIPELINE.md](PIPELINE.md)
for the supported adapter contract and setup links.

## Layout

```
nsr/                         importable learned-pipeline package
  capabilities.py            optional dependency detection and install hints
  registry.py                method registry + dispatch
  config.py                  data/runs/<name>/ layout
  io_utils.py  proc.py
  stages/
    s01_frames.py            video/photo ingestion
    s02_quality.py           sharpness/exposure/duplicate filtering
    s45_posefree.py          DUSt3R / MASt3R / VGGT adapter stage
    s05_neural_surface.py    optional NeRF / NeuS adapter stage
notebooks/learned_reconstruction_pipeline.ipynb
tools/build_notebook.py      regenerate the notebook
PIPELINE.md                  stage contract and model setup notes
requirements.txt
```

Every run is isolated at `data/runs/<run_name>/`; filtered inputs live in
`selected_frames/`, generated model output in `recon/`, and neural-surface
output in `neural/`.

## Why adapters?

DUSt3R, MASt3R, VGGT, NeRF, and NeuS are research projects with independently
versioned model code, checkpoints, and GPU requirements.  The adapters here
give all of them one stable project contract: input frames plus a command;
output artifacts plus a manifest.  The pipeline validates those artifacts and
records the exact command/config used, rather than depending on brittle private
Python APIs from a particular upstream commit.

For a first pass, MASt3R is the sensible default when you need stronger
matching; DUSt3R is a straightforward baseline; VGGT is attractive when a
single foundation model for multi-view geometry fits your environment.
