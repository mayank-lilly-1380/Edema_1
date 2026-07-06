"""Generate the learned-reconstruction lab notebook.

Run from the project root: ``python tools/build_notebook.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "learned_reconstruction_pipeline.ipynb"


def src(lines):
    text = "\n".join(lines)
    return [line + "\n" for line in text.split("\n")[:-1]] + [text.split("\n")[-1]]


def md(*lines): return {"cell_type": "markdown", "metadata": {}, "source": src(lines)}
def code(*lines): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src(lines)}


cells = [
    md("# Learned Reconstruction — Foot Reconstruction Lab", "", "Path B: **frames → quality → pose-free recon → optional neural surface**.", "", "Stages 4 + 5 are merged: choose **DUSt3R**, **MASt3R**, or **VGGT**. Classical feature matching and SfM are intentionally skipped."),
    md("## 0. Setup"),
    code(
        "import sys, importlib, shlex",
        "from pathlib import Path",
        "ROOT = Path.cwd() if (Path.cwd() / 'nsr').exists() else Path.cwd().parent",
        "sys.path.insert(0, str(ROOT))",
        "from nsr import capabilities as cap",
        "cap = importlib.reload(cap)  # pick up local pipeline edits in an already-running kernel",
        "from nsr import diagnostics as diag",
        "diag = importlib.reload(diag)",
        "from nsr import viz",
        "viz = importlib.reload(viz)",
        "from nsr import config as config",
        "config = importlib.reload(config)",
        "run_paths = config.run_paths",
        "from nsr.stages import (s01_frames, s02_quality, s03_mask, s45_posefree, s05_neural_surface,",
        "                       s06_cloud_clean, s07_mesh, s08_measure)",
        "cap.refresh()  # this kernel may have been open while dependencies were installed",
        "print('Python:', sys.executable)",
        "print('Capability report:', cap.report())",
        "if not (cap.have('torch') and cap.have('mast3r')):",
        "    raise RuntimeError('Use the `Python (edema3d — learned reconstruction)` kernel, then re-run this cell.')",
    ),
    md("## Run configuration", "`RUN_NAME` isolates artifacts under `data/runs/<RUN_NAME>/`. Set `INPUT` to a video or an image directory."),
    code(
        "RUN_NAME = 'foot_learned_01'",
        "INPUT = ROOT.parent / 'videos' / 'foot_2.mp4'  # or ROOT / 'data' / 'raw' / 'photos'",
        "paths = run_paths(RUN_NAME, ROOT)",
        "print(paths.run_dir)",
    ),
    md("## Stage 1 — Frame extraction"),
    code(
        "METHOD = 'opencv_every_n'  # image_dir | opencv_every_n",
        "if METHOD == 'image_dir':",
        "    frames = s01_frames.run(METHOD, image_dir=INPUT, output_dir=paths.frames)",
        "else:",
        "    frames = s01_frames.run(METHOD, video_path=INPUT, output_dir=paths.frames, every_n_frames=12, max_frames=120)",
        "frames.head(), len(frames)",
    ),
    md("## Stage 2 — Quality filtering", "Drop blurry and badly exposed views before spending GPU time."),
    code(
        "METHOD = 'laplacian'  # laplacian | tenengrad | combined",
        "scored = s02_quality.score_frames(frames, METHOD)",
        "selected = s02_quality.select(scored, sharpness_percentile=25)",
        "kept = s02_quality.materialize_selection(selected, paths.selected_frames)",
        "print(f'keeping {len(kept)} / {len(selected)} frames -> {paths.selected_frames}')",
    ),
    md("### Preflight diagnostics", "Inspect coverage before reconstruction. A useful scan shows the foot from all sides with little blur, limited background, and no long sequence of nearly identical views."),
    code(
        "from IPython.display import Image, display",
        "contact_sheet = diag.input_contact_sheet(paths.selected_frames, paths.reports / 'input_contact_sheet.jpg')",
        "display(Image(filename=str(contact_sheet)))",
        "display(selected[['sharpness', 'brightness', 'keep']].describe())",
        "print('If the foot occupies only a small part of these frames or the background dominates, stop here: crop/mask inputs before MASt3R.')",
    ),
    md("### Optional object-focus crop", "For this scan, cropping away the knee and most of the floor is essential. Adjust `FOCUS_BOX` after looking at the contact sheet; do not proceed unless every crop still contains the whole foot."),
    code(
        "# (left, top, right, bottom), normalized to each image. Start conservatively, then inspect.",
        "FOCUS_BOX = (0.05, 0.32, 0.95, 0.98)  # set None to use un-cropped selected frames",
        "model_input_dir = paths.selected_frames",
        "if FOCUS_BOX is not None:",
        "    model_input_dir = diag.crop_frames(paths.selected_frames, paths.model_frames, FOCUS_BOX)",
        "    crop_sheet = diag.input_contact_sheet(model_input_dir, paths.reports / 'model_input_contact_sheet.jpg')",
        "    display(Image(filename=str(crop_sheet)))",
        "print('MASt3R input:', model_input_dir)",
    ),
    md("### Optional foreground masking", "For the new capture, use GrabCut only when its contact sheet isolates the foot cleanly. It is a prompt-box baseline; if it leaks floor/leg, set `MASK_METHOD = 'none'` and improve capture or use a manual/SAM mask later."),
    code(
        "MASK_METHOD = 'none'  # none | grabcut",
        "if MASK_METHOD == 'grabcut':",
        "    MASK_BOX = (0.02, 0.02, 0.98, 0.98)  # foreground rectangle within the cropped frame",
        "    s03_mask.grabcut_masks(model_input_dir, paths.masks, box=MASK_BOX)",
        "    model_input_dir = s03_mask.composite(model_input_dir, paths.masks, paths.masked_frames, background=127)",
        "    mask_sheet = diag.input_contact_sheet(paths.masked_frames, paths.reports / 'masked_input_contact_sheet.jpg')",
        "    display(Image(filename=str(mask_sheet)))",
        "print('Final MASt3R input:', model_input_dir)",
    ),
    md("## Merged stages 4 + 5 — Pose-free reconstruction", "MASt3R runs locally through the project runner. On this M2 laptop the runner uses Metal/MPS and samples eight views to keep memory and runtime reasonable."),
    code(
        "METHOD = 'mast3r'",
        "MAX_IMAGES, COARSE_ITERS, FINE_ITERS, MIN_CONFIDENCE = 12, 80, 80, 1.5",
        "RUNNER = shlex.quote(str(ROOT / 'tools' / 'run_mast3r.py'))",
        "COMMAND = (f'{shlex.quote(sys.executable)} {RUNNER} '",
        "           '--images {image_dir} --output {output_dir} '",
        "           f'--max-images {MAX_IMAGES} --coarse-iters {COARSE_ITERS} --fine-iters {FINE_ITERS} --min-confidence {MIN_CONFIDENCE}')",
        "result = s45_posefree.run(METHOD, image_dir=model_input_dir, output_dir=paths.recon, command=COMMAND)",
        "result",
    ),
    md("### Reconstruction diagnostics", "Do not judge only the 3D scatter plot. Check point-cloud projections and camera path together: outlying clouds or repeated/erratic camera centres indicate a bad reconstruction."),
    code(
        "import json",
        "diagnostics = diag.reconstruction_diagnostics(paths.recon, paths.reports)",
        "display(Image(filename=diagnostics['artifacts']['cloud_projections']))",
        "display(Image(filename=diagnostics['artifacts']['camera_path']))",
        "confidence_dir = paths.recon / 'per_view_diagnostics'",
        "if confidence_dir.exists():",
        "    confidence_sheet = diag.input_contact_sheet(confidence_dir, paths.reports / 'confidence_contact_sheet.jpg')",
        "    display(Image(filename=str(confidence_sheet)))",
        "    print((confidence_dir / 'per_view_metrics.json').read_text())",
        "print(json.dumps(diagnostics, indent=2))",
        "pose_gate = diag.pose_quality_gate(diagnostics)",
        "print('POSE GATE:', json.dumps(pose_gate, indent=2))",
        "if not pose_gate['passed']:",
        "    print('WARNING: do not trust a mesh/measurement from this run until the camera path is improved.')",
        "print('Healthy orbit: non-zero, reasonably even camera steps. Healthy cloud: compact projections with one dominant object.')",
    ),
    md("### Interactive 3D viewers + export check", "Rotate/zoom these Plotly views directly in the notebook. The GLB is a MASt3R scene containing the point cloud and camera markers; it is not yet a watertight triangle mesh."),
    code(
        "exports = diag.verify_exports(paths.run_dir)",
        "print(json.dumps(exports, indent=2))",
        "public_cloud = paths.point_clouds / 'mast3r_pointcloud.ply'",
        "public_scene = paths.meshes / 'mast3r_scene.glb'",
        "assert public_cloud.exists() and public_scene.exists(), 'Expected public output artifacts were not saved.'",
        "viz.point_cloud_figure(public_cloud, max_points=80_000).show()",
        "viz.camera_path_figure(paths.recon / 'mast3r_poses.npz').show()",
        "print('Point cloud:', public_cloud)",
        "print('3D scene:', public_scene)",
    ),
    md("## Stage 6 — Confidence-aware cloud cleanup", "This removes isolated points and minor disconnected fragments. It cannot fix a cloud whose dominant component is still floor/leg, so inspect the result before meshing."),
    code(
        "CLEANED_CLOUD = paths.point_clouds / 'mast3r_cleaned.ply'",
        "cleaned, clean_report = s06_cloud_clean.clean(public_cloud, CLEANED_CLOUD,",
        "    voxel_size=0.012, nb_neighbors=24, std_ratio=1.5, cluster_eps=0.06, cluster_min_points=30)",
        "(paths.reports / 'cloud_cleanup.json').write_text(json.dumps(clean_report, indent=2) + '\\n')",
        "print(json.dumps(clean_report, indent=2))",
        "viz.point_cloud_figure(CLEANED_CLOUD, max_points=80_000).show()",
    ),
    md("## Stage 7 — Surface mesh", "Poisson makes a watertight surface from the cleaned cloud. Do not treat this as valid anatomy unless the cleaned cloud itself is already a compact foot."),
    code(
        "MESH = paths.meshes / 'mast3r_poisson_mesh.ply'",
        "mesh, mesh_report = s07_mesh.poisson(CLEANED_CLOUD, MESH, depth=8, density_percentile=4, target_triangles=150_000)",
        "(paths.reports / 'mesh_report.json').write_text(json.dumps(mesh_report, indent=2) + '\\n')",
        "print(json.dumps(mesh_report, indent=2))",
        "viz.mesh_figure(MESH).show()",
    ),
    md("## Stage 8 — Optional metric measurement", "Reconstructions have arbitrary scale. Enter `MM_PER_UNIT` only after calibrating with a known ruler/marker/reference distance; otherwise the report stays in reconstruction units."),
    code(
        "MM_PER_UNIT = None  # e.g. known_reference_mm / measured_reference_in_reconstruction_units",
        "measurement = s08_measure.measure(MESH, mm_per_unit=MM_PER_UNIT)",
        "s08_measure.save(measurement, paths.reports / 'measurements.json')",
        "measurement",
    ),
    md("## Optional Stage 5 — Neural surface upgrade", "Run only when the pose-free output is a valid posed dataset for your NeRF/NeuS trainer."),
    code(
        "METHOD = 'nerf'  # nerf | neus",
        "COMMAND = 'ns-train nerfacto --data {recon_dir} --output-dir {output_dir}'",
        "# result = s05_neural_surface.run(METHOD, recon_dir=paths.recon, output_dir=paths.neural, command=COMMAND)",
        "# result",
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (edema3d — learned reconstruction)",
            "language": "python",
            "name": "edema3d-learned",
        },
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, indent=1) + "\n")
print(OUT)
