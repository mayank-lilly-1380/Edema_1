# Learned Reconstruction Pipeline Specification

This branch is the pose-free, learned path.  It retains only the useful shared
preparation steps from classical photogrammetry, then replaces feature matching,
two-view geometry and SfM with a foundation-model reconstruction stage.

```
video / photos → 1 frames → 2 quality → 4 + 5 pose-free reconstruction → optional neural surface
                                       DUSt3R | MASt3R | VGGT          NeRF | NeuS
```

## Stage 1 — frame extraction · `nsr/stages/s01_frames.py`

| method | use |
|---|---|
| `image_dir` | Copies a still-photo directory into the isolated run folder. |
| `opencv_every_n` | Extracts every Nth video frame with OpenCV. |

Keep roughly 30–150 sharp, overlapping views.  Fewer, better frames are often
friendlier to GPU memory than hundreds of near-duplicates.

## Stage 2 — quality filtering · `nsr/stages/s02_quality.py`

`laplacian`, `tenengrad`, and `combined` score sharpness. `select` drops the
bottom sharpness percentile and frames outside a brightness interval;
`materialize_selection` copies the kept frames into `selected_frames/` for model
input. This is
intentionally conservative: learned geometry still benefits from crisp coverage
of the toes, heel, sole, and both sides.

## Stage 3 — skipped

Classical local features, image matching, and two-view fitting are not separate
operations in this path. Their learned equivalents are internal to the selected
reconstruction model.

## Merged stages 4 + 5 — pose-free reconstruction · `nsr/stages/s45_posefree.py`

| method | role | capability |
|---|---|---|
| `dust3r` | dense point maps and global alignment | `torch`, `dust3r` |
| `mast3r` | DUSt3R-family geometry with stronger matching | `torch`, `mast3r` |
| `vggt` | multi-view foundation model for geometry/poses | `torch`, `vggt` |

Each method uses the same command-adapter interface:

```python
s45_posefree.run(
    "mast3r",
    image_dir=paths.frames,
    output_dir=paths.recon,
    command=(
        "python /absolute/path/to/your_mast3r_runner.py "
        "--images {image_dir} --output {output_dir}"
    ),
)
```

The runner command is split safely (not run through a shell) after replacing
these placeholders:

| placeholder | value |
|---|---|
| `{image_dir}` | prepared run frames |
| `{output_dir}` | `data/runs/<name>/recon/` |
| `{manifest}` | destination manifest path (available if your runner wants it) |

Your runner should write its native artifacts under `{output_dir}`: point cloud,
mesh, poses/intrinsics, rendered views, and/or a model checkpoint.  The adapter
then writes `run_manifest.json`, recording the selected method, exact rendered
command, input count, and outputs. This is the reproducibility seam between
this stable project and rapidly changing upstream research code.

### Local MASt3R implementation

This project includes `tools/run_mast3r.py`, backed by the official repository
at `third_party/mast3r`. It selects MPS on Apple Silicon and exports an
inspectable point cloud, GLB scene, and camera poses. The notebook uses eight
evenly-spaced views with 30 coarse + 30 fine optimization steps as a practical
M2-laptop default. Increase `MAX_IMAGES`, `COARSE_ITERS`, and `FINE_ITERS` only
after checking this initial reconstruction.

Install the desired official repository into the same virtual environment (or
make its import package visible to the notebook kernel) so capability gating can
catch missing dependencies before execution:

- [DUSt3R](https://github.com/naver/dust3r)
- [MASt3R](https://github.com/naver/mast3r)
- [VGGT](https://github.com/facebookresearch/vggt)

## Optional Stage 5 — neural surface upgrade · `nsr/stages/s05_neural_surface.py`

| method | role | capability |
|---|---|---|
| `nerf` | appearance-focused neural radiance field refinement | `nerfstudio` |
| `neus` | signed-distance surface optimization and mesh extraction | `torch`, `neus` |

This stage is optional because a good DUSt3R/MASt3R/VGGT mesh or point cloud is
often enough for inspection. Use it when you need a smoother, more complete
surface and can afford training time.

```python
s05_neural_surface.run(
    "nerf",
    recon_dir=paths.recon,
    output_dir=paths.neural,
    command="ns-train nerfacto --data {recon_dir} --output-dir {output_dir}",
)
```

It supports `{recon_dir}`, `{image_dir}` (an alias for the reconstruction
directory), `{output_dir}`, and `{manifest}`. A real NeRF/NeuS runner normally
needs images plus camera poses; arrange your pose-free runner to export them in
the dataset convention expected by the chosen training tool.

## Capture guidance

Neural methods are not clairvoyant — unseen geometry remains unseen. Raise the
foot, orbit at several heights, add a dedicated sole pass, use diffuse light,
lock exposure/focus if possible, and avoid motion. A scale target remains
necessary if metric measurements matter: learned reconstructions do not
magically resolve absolute scale.
