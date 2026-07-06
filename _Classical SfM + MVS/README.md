# Classical SfM + MVS

A notebook-first **classical photogrammetry** pipeline for 3D foot
reconstruction: video/photos → Structure-from-Motion → Multi-View Stereo →
mesh → metric measurements.

This is the *classical* branch (COLMAP/GLOMAP + OpenMVS + Open3D), one of several
parallel approaches alongside Neural Surface Rendering, Foot-Specific Model
Fitting, and Modern 3D Foundation Models.

**Every stage exposes all of its method options, and you choose one in the
notebook cell** by setting a `METHOD = "..."` constant. See
[`PIPELINE.md`](PIPELINE.md) for the full spec of all 12 stages and every option.

## Quick start

```bash
# Use a Python env that has open3d + opencv. The edema3d env works:
PYBIN="/Users/mayankpal/Library/CloudStorage/OneDrive-InnoCellenceSystemsPteLtd/CODE/edema3d_experiments/.conda-edema3d/bin/python"

"$PYBIN" -m pip install -r requirements.txt      # core deps (see file for optional extras)
"$PYBIN" -m jupyter lab notebooks/classical_sfm_mvs_pipeline.ipynb
```

Then in the notebook: set `RUN_NAME` and `INPUT`, and run top to bottom. To
compare options, change a stage's `METHOD` and re-run from that cell down.

## Layout

```
csfm/                       importable pipeline package
  capabilities.py           detect tools/pkgs; clear install hints when missing
  registry.py               method registry + dispatch (the "choose" mechanism)
  config.py                 per-run directory layout (data/runs/<name>/...)
  io_utils.py  viz.py  proc.py
  stages/
    s01_frames.py  s02_quality.py  s03_segment.py  s04_features.py
    s05_match.py   s06_twoview.py  s07_sfm.py      s08_mvs.py
    s09_cloud_clean.py  s10_mesh.py  s11_mesh_clean.py  s12_scale_measure.py
notebooks/classical_sfm_mvs_pipeline.ipynb   the lab (regenerate: tools/build_notebook.py)
PIPELINE.md                 full stage/option spec + capture protocol
requirements.txt
```

## Dependencies & capability gating

Core stages (frames, quality, segmentation baselines, classical features,
matching, two-view, cloud/mesh cleanup, meshing, measurement) run with just
`opencv-python`, `numpy`, `open3d`, `scipy`, `scikit-learn`, `pandas`,
`matplotlib`.

Some method options need extra tools and are **gated** — selecting one without
its dependency raises a clear install hint rather than crashing:

| capability | unlocks | install |
|---|---|---|
| `colmap` | Stage 7 `colmap_cli`/`glomap`, Stage 8 `colmap` | `brew install colmap` / apt / CUDA build; or `COLMAP_PATH=` |
| `glomap` | Stage 7 `glomap` (global SfM) | `brew install glomap` or build from source |
| `openmvs` | Stage 8 `openmvs`, Stage 10 OpenMVS mesh | build [openMVS](https://github.com/cdcseacave/openMVS); `OPENMVS_BIN=` |
| `ffmpeg` | Stage 1 `ffmpeg` | `brew install ffmpeg` |
| `torch`,`lightglue` | Stage 4 deep features, Stage 5 `lightglue` | `pip install torch lightglue` |
| `pycolmap` | Stage 7 `pycolmap` | `pip install pycolmap` |
| `rembg` | Stage 3 `rembg` | `pip install rembg onnxruntime` |
| `segment_anything` | Stage 3 `sam` | `pip install segment-anything` + checkpoint |
| `pymeshlab` | Stage 10 `screened_poisson` | `pip install pymeshlab` |

Check what you have:

```python
from csfm import capabilities
capabilities.report()    # {'colmap': False, 'open3d-stages': True, ...}
```

> COLMAP/GLOMAP/OpenMVS are external binaries. On Windows a CUDA COLMAP build is
> ideal (dense MVS is slow on CPU). A bundled Windows `tools/colmap/bin/colmap.exe`
> is auto-detected on Windows and ignored on macOS/Linux.

## Capture quality matters most

The dominant failure mode is a thin, one-sided shell — surfaces the camera never
saw, which no meshing setting can recover. Raise the foot, orbit at several
heights including low angles, use diffuse light, and include a scale reference.
Full protocol in [`PIPELINE.md`](PIPELINE.md#capture-protocol).
