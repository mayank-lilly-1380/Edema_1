"""Generate notebooks/classical_sfm_mvs_pipeline.ipynb.

The notebook is the lab: one section per pipeline stage, and every stage starts
with a `METHOD = "..."` choice cell that prints the available options. Keeping the
notebook generated from this script makes it easy to regenerate/diff.

Run:  python tools/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "classical_sfm_mvs_pipeline.ipynb"


def md(*lines: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _src(lines)}


def code(*lines: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": _src(lines)}


def _src(lines):
    text = "\n".join(lines)
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


cells: list[dict] = []

cells.append(md(
    "# Classical SfM + MVS - Foot Reconstruction Lab",
    "",
    "Notebook-first photogrammetry pipeline. **Every stage has multiple method",
    "options**; you choose one *in the cell* by setting the `METHOD` constant, then",
    "run the stage. Each choice cell prints the available options and which need",
    "extra dependencies.",
    "",
    "Pipeline: **frames -> quality -> segment -> features -> match -> two-view ->",
    "SfM -> MVS -> cloud cleanup -> mesh -> mesh cleanup -> scale & measure**.",
    "",
    "See `PIPELINE.md` for the full spec of every option and its trade-offs.",
))

# ---- setup ----
cells.append(md("## 0. Setup", "",
                "Add the project root to `sys.path`, import the stages, and print a",
                "capability report so you know which optional methods are available."))
cells.append(code(
    "import sys, json",
    "from pathlib import Path",
    "",
    "# Project root = parent of the notebooks/ folder.",
    "ROOT = Path.cwd() if (Path.cwd() / 'csfm').exists() else Path.cwd().parent",
    "sys.path.insert(0, str(ROOT))",
    "",
    "import numpy as np",
    "from csfm import capabilities as cap, io_utils, viz",
    "from csfm.config import run_paths",
    "from csfm.stages import (s01_frames, s02_quality, s03_segment, s04_features,",
    "                         s05_match, s06_twoview, s07_sfm, s08_mvs,",
    "                         s09_cloud_clean, s10_mesh, s11_mesh_clean, s12_scale_measure)",
    "",
    "print('Capability report (True = available on this machine):')",
    "for name, ok in cap.report().items():",
    "    print(f'  {\"OK \" if ok else \"-- \"} {name}')",
))

cells.append(md("### Run configuration",
                "`RUN_NAME` namespaces all outputs under `data/runs/<RUN_NAME>/`.",
                "Set `INPUT` to a video file, or to a folder of images."))
cells.append(code(
    "RUN_NAME = 'minerva_turntable'",
    "INPUT    = ROOT.parent / 'videos' / 'raw_samples' / 'head_of_minerva_turntable.ogv'",
    "# INPUT  = ROOT / 'data' / 'raw' / 'my_photos'          # ... or an image folder",
    "USE_CUDA = False   # office Mac: False; CUDA desktop: True",
    "",
    "paths = run_paths(RUN_NAME, root=ROOT)",
    "print('Run dir:', paths.run_dir)",
))

# ---- Stage 1 ----
cells.append(md("## Stage 1 - Frame extraction",
                "Turn the input into candidate frames on disk.", "",
                "| method | needs | notes |",
                "|---|---|---|",
                "| `ffmpeg` | ffmpeg | fixed-rate, robust decode |",
                "| `opencv_every_n` | - | keep every Nth frame |",
                "| `blur_adaptive` | - | sharpest frame per window |",
                "| `image_dir` | - | use an existing photo folder |"))
cells.append(code(
    "METHOD = 'opencv_every_n'    # choose: " + "ffmpeg | opencv_every_n | blur_adaptive | image_dir",
    "print('available:', s01_frames.METHODS)",
    "",
    "if METHOD == 'image_dir':",
    "    frames = s01_frames.run(METHOD, image_dir=INPUT, output_dir=paths.frames)",
    "else:",
    "    frames = s01_frames.run(METHOD, video_path=INPUT, output_dir=paths.frames,",
    "                            every_n_frames=5, max_frames=300)",
    "print(f'{len(frames)} frames ->', paths.frames)",
    "frames.head()",
))

# ---- Stage 2 ----
cells.append(md("## Stage 2 - Frame quality filtering",
                "Score sharpness, then keep sharp / well-exposed / non-duplicate frames.", "",
                "Sharpness methods: `laplacian | tenengrad | fft | combined`."))
cells.append(code(
    "METHOD = 'laplacian'    # sharpness scorer: laplacian | tenengrad | fft | combined",
    "print('available:', s02_quality.METHODS)",
    "",
    "scored   = s02_quality.score_frames(frames, method=METHOD)",
    "selected = s02_quality.select(scored, min_sharpness=None,  # None = adaptive percentile",
    "                              sharpness_percentile=25.0)",
    "kept = selected[selected['keep']]",
    "print(f'kept {len(kept)} / {len(selected)} frames (min_sharpness='",
    "      f'{selected.attrs[\"min_sharpness\"]:.1f})')",
    "kept_paths = kept['path'].tolist()",
    "viz.show_grid([io_utils.read_bgr(p) for p in kept_paths[:8]], cols=4)",
))

# ---- Stage 3 ----
cells.append(md("## Stage 3 - Segmentation / masking",
                "Isolate the foot so the background/floor doesn't dominate SfM/MVS.", "",
                "`none | threshold | grabcut | rembg(needs rembg) | sam(needs torch+SAM)`",
                "",
                "Masks are written to `paths.masks` and can be passed to COLMAP via",
                "`--ImageReader.mask_path`."))
cells.append(code(
    "METHOD = 'threshold'    # none | threshold | grabcut | rembg | sam",
    "print('available:', s03_segment.METHODS)",
    "",
    "mask_paths = []",
    "for p in kept_paths:",
    "    img  = io_utils.read_bgr(p)",
    "    mask = s03_segment.run(METHOD, img)              # add kwargs per method as needed",
    "    out  = paths.masks / (Path(p).stem + '.png')",
    "    io_utils.write_bgr(out, mask)",
    "    mask_paths.append(out)",
    "viz.show_grid([io_utils.read_bgr(m) for m in mask_paths[:8]], cols=4)",
))

# ---- Stage 4 ----
cells.append(md("## Stage 4 - Feature detection & description",
                "Classical: `sift | orb | akaze | brisk`. Deep (need torch+lightglue):",
                "`superpoint | disk | aliked`.", "",
                "> Note: COLMAP/GLOMAP in Stage 7 extract their **own** SIFT internally.",
                "> This stage drives the diagnostic/custom-matcher path (Stages 5-6)."))
cells.append(code(
    "METHOD = 'sift'    # sift | orb | akaze | brisk | superpoint | disk | aliked",
    "print('available:', s04_features.METHODS)",
    "",
    "feature_sets = [s04_features.run(METHOD, io_utils.read_bgr(p), max_features=4000)",
    "                for p in kept_paths]",
    "print('keypoints per image:', [fs.num for fs in feature_sets[:8]])",
    "viz.show_image(s04_features.draw(io_utils.read_bgr(kept_paths[0]), feature_sets[0]),",
    "               title=f'{METHOD} keypoints')",
))

# ---- Stage 5 ----
cells.append(md("## Stage 5 - Feature matching",
                "Matcher: `bf_ratio | flann | mnn | lightglue(needs deep feats)`.",
                "Pair strategy: `exhaustive | sequential | retrieval`."))
cells.append(code(
    "MATCHER  = 'bf_ratio'      # bf_ratio | flann | mnn | lightglue",
    "STRATEGY = 'sequential'    # exhaustive | sequential | retrieval",
    "print('matchers:', s05_match.MATCHER_METHODS, '| strategies:', s05_match.STRATEGY_METHODS)",
    "",
    "pair_matches = s05_match.match_set(MATCHER, feature_sets, strategy=STRATEGY,",
    "                                   strategy_kwargs={'window': 5})",
    "print('pairs matched:', len(pair_matches),",
    "      '| median matches/pair:', int(np.median([pm.num for pm in pair_matches])))",
    "pm0 = pair_matches[0]",
    "viz.show_image(s05_match.draw_pair(io_utils.read_bgr(kept_paths[pm0.i]), feature_sets[pm0.i],",
    "                                   io_utils.read_bgr(kept_paths[pm0.j]), feature_sets[pm0.j], pm0))",
))

# ---- Stage 6 ----
cells.append(md("## Stage 6 - Two-view geometry (verification)",
                "Robustly fit `fundamental | essential | homography` to filter matches",
                "and gauge pair quality (high homography inlier ratio => near-planar /",
                "pure-rotation pair, weak for SfM)."))
cells.append(code(
    "METHOD = 'fundamental'    # fundamental | essential | homography",
    "print('available:', s06_twoview.METHODS)",
    "",
    "K = s06_twoview.intrinsics_from_image(*feature_sets[0].image_size)",
    "for pm in pair_matches[:5]:",
    "    res = (s06_twoview.run('essential', pm, K=K) if METHOD == 'essential'",
    "           else s06_twoview.run(METHOD, pm))",
    "    print(f'pair ({pm.i},{pm.j}): {pm.num:4d} matches -> {res.num_inliers:4d} inliers'",
    "          f' (ratio {res.inlier_ratio:.2f})')",
))

# ---- Stage 7 ----
cells.append(md("## Stage 7 - Sparse reconstruction (SfM)",
                "`colmap_cli(needs colmap) | pycolmap(needs pycolmap) | glomap(needs",
                "colmap+glomap)`. Writes a COLMAP-format sparse model. COLMAP runs its",
                "own feature extraction + matching internally; pick the COLMAP matcher",
                "with `match_method`."))
cells.append(code(
    "METHOD = 'colmap_cli'    # colmap_cli | pycolmap | glomap",
    "print('available:', s07_sfm.METHODS)",
    "",
    "sparse_model = s07_sfm.run(METHOD, image_dir=paths.frames, workspace=paths.colmap,",
    "                           camera_model='SIMPLE_RADIAL', match_method='sequential', use_gpu=USE_CUDA)",
    "print('sparse model ->', sparse_model)",
    "sparse_ply = s07_sfm.model_to_ply(sparse_model, paths.point_clouds / 'sparse.ply')",
    "viz.show_point_cloud(io_utils.load_point_cloud(sparse_ply), title='sparse cloud')",
))

# ---- Stage 8 ----
cells.append(md("## Stage 8 - Dense reconstruction (MVS)",
                "`colmap(needs colmap, GPU preferred) | openmvs(needs colmap+openmvs)`.",
                "Writes a fused dense point cloud. **Mesh this dense cloud, not the",
                "sparse one** (the sparse cloud is far too thin).", "",
                "On a CUDA desktop use `colmap`. On this office Mac, select",
                "`sparse_fallback` to continue with a **coarse preview only**; it",
                "exports the Stage 7 sparse cloud and is not a dense MVS result."))
cells.append(code(
    "METHOD = 'colmap'    # CUDA desktop: colmap | office preview: sparse_fallback | openmvs",
    "print('available:', s08_mvs.METHODS)",
    "",
    "dense_ply = s08_mvs.run_mvs(METHOD, image_dir=paths.frames, sparse_model=sparse_model,",
    "                            workspace=paths.dense, output_ply=paths.point_clouds / 'dense_fused.ply',",
    "                            max_image_size=1600, geom_consistency=True)",
    "dense = io_utils.load_point_cloud(dense_ply)",
    "print('dense points:', len(dense.points))",
    "viz.show_point_cloud(dense, title='dense fused cloud')",
))

# ---- Stage 9 ----
cells.append(md("## Stage 9 - Point-cloud cleanup",
                "Composable ops applied in order. For a foot on a table the key combo is",
                "**`remove_dominant_plane` (floor) -> `keep_largest_cluster` (foot)**,",
                "then `estimate_normals` for meshing.", "",
                "ops: `voxel_downsample | statistical_outlier | radius_outlier |",
                "remove_dominant_plane | keep_largest_cluster | estimate_normals | crop_bbox`"))
cells.append(code(
    "# Sparse office previews do not have a reliable dominant plane; preserve the object.",
    "OPS = (['statistical_outlier', 'keep_largest_cluster', 'estimate_normals']",
    "       if METHOD == 'sparse_fallback' else",
    "       ['statistical_outlier', 'remove_dominant_plane', 'keep_largest_cluster', 'estimate_normals'])",
    "print('available ops:', s09_cloud_clean.METHODS)",
    "",
    "PARAMS = {",
    "    'statistical_outlier': {'nb_neighbors': 30, 'std_ratio': 1.5},",
    "    'remove_dominant_plane': {'distance_threshold': 1.0, 'max_planes': 1, 'min_plane_fraction': 0.15},",
    "    'keep_largest_cluster': {'eps': 1.2, 'min_points': 20},",
    "}",
    "cleaned = s09_cloud_clean.clean(dense, OPS, params=PARAMS)",
    "print('before', s09_cloud_clean.summary(dense)['points'],",
    "      '-> after', s09_cloud_clean.summary(cleaned)['points'])",
    "io_utils.save_point_cloud(paths.point_clouds / 'cleaned.ply', cleaned)",
    "viz.show_point_cloud(cleaned, title='cleaned foot cloud')",
))

# ---- Stage 10 ----
cells.append(md("## Stage 10 - Surface meshing",
                "`poisson | ball_pivoting | alpha_shape | screened_poisson(needs",
                "pymeshlab)`. (OpenMVS `ReconstructMesh` is available via",
                "`s10_mesh.openmvs_reconstruct_mesh(scene_dense.mvs, ...)`.)"))
cells.append(code(
    "METHOD = 'poisson'    # poisson | ball_pivoting | alpha_shape | screened_poisson",
    "print('available:', s10_mesh.METHODS)",
    "",
    "mesh = s10_mesh.run(METHOD, cleaned, depth=9, density_quantile=0.03)",
    "print('mesh:', len(mesh.vertices), 'verts /', len(mesh.triangles), 'tris')",
    "io_utils.save_mesh(paths.meshes / 'mesh_raw.ply', mesh)",
))

# ---- Stage 11 ----
cells.append(md("## Stage 11 - Mesh cleanup",
                "Composable: `remove_degenerate | keep_largest_component | smooth_taubin |",
                "smooth_laplacian | decimate | fill_holes`."))
cells.append(code(
    "OPS = ['remove_degenerate', 'keep_largest_component', 'smooth_taubin']",
    "print('available ops:', s11_mesh_clean.METHODS)",
    "",
    "PARAMS = {'smooth_taubin': {'iterations': 10}}",
    "mesh_clean = s11_mesh_clean.clean(mesh, OPS, params=PARAMS)",
    "print(s11_mesh_clean.summary(mesh_clean))",
    "io_utils.save_mesh(paths.meshes / 'mesh_clean.ply', mesh_clean)",
))

# ---- Stage 12 ----
cells.append(md("## Stage 12 - Metric scale & measurement",
                "`manual | reference_distance | aruco | charuco`. Reconstructions are",
                "scale-free; recover the factor, scale the mesh, then measure.", "",
                "`reference_distance` is the simplest: pick two points in the cloud whose",
                "real-world distance you know (e.g. a ruler captured in the scene)."))
cells.append(code(
    "METHOD = 'reference_distance'    # manual | reference_distance | aruco | charuco",
    "print('available:', s12_scale_measure.METHODS)",
    "",
    "if METHOD == 'manual':",
    "    scale = s12_scale_measure.run('manual', scale=1.0)   # <- your units->mm factor",
    "elif METHOD == 'reference_distance':",
    "    # Replace with two real reconstructed points + their known distance (mm).",
    "    pts = np.asarray(mesh_clean.vertices)",
    "    p_a, p_b = pts[pts[:,0].argmin()], pts[pts[:,0].argmax()]",
    "    scale = s12_scale_measure.run('reference_distance', point_a=p_a, point_b=p_b,",
    "                                  known_distance_mm=250.0)",
    "else:",
    "    raise NotImplementedError('aruco/charuco need K + recon camera centres; see PIPELINE.md')",
    "",
    "scaled = s12_scale_measure.apply_scale(mesh_clean, scale)",
    "measurements = s12_scale_measure.measure_foot(np.asarray(scaled.vertices))",
    "print('scale factor:', round(scale, 4))",
    "print(json.dumps({k: v for k, v in measurements.items() if k.endswith('_mm')}, indent=2))",
    "io_utils.write_json(paths.reports / 'measurements.json', {'scale': scale, **measurements})",
    "io_utils.save_mesh(paths.meshes / 'mesh_metric.ply', scaled)",
))

cells.append(md("---",
                "### Where outputs land",
                "```",
                "data/runs/<RUN_NAME>/",
                "  frames/  masks/  colmap/{database.db, sparse/, dense/}",
                "  outputs/point_clouds/{sparse,dense_fused,cleaned}.ply",
                "  outputs/meshes/{mesh_raw,mesh_clean,mesh_metric}.ply",
                "  reports/measurements.json",
                "```",
                "Swap any stage's `METHOD` and re-run from that cell down to compare options."))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("wrote", OUT, f"({len(cells)} cells)")
