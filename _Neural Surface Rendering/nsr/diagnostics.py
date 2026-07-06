"""Visual and numeric diagnostics for learned reconstruction runs."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .io_utils import image_files, write_json


def input_contact_sheet(image_dir: str | Path, output_path: str | Path, cols: int = 5) -> Path:
    """Save labelled, evenly sampled input frames so coverage is inspectable."""
    paths = image_files(image_dir)
    if not paths:
        raise ValueError(f"No images in {image_dir}")
    shown = [paths[i] for i in np.linspace(0, len(paths) - 1, min(20, len(paths)), dtype=int)]
    thumbs = []
    for index, path in enumerate(shown):
        image = cv2.imread(str(path)); image = cv2.resize(image, (320, 240))
        cv2.putText(image, f"{index}: {path.name}", (8, 225), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1, cv2.LINE_AA)
        thumbs.append(image)
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), np.vstack(rows))
    return output_path


def crop_frames(image_dir: str | Path, output_dir: str | Path, box: tuple[float, float, float, float]) -> Path:
    """Apply one normalized (left, top, right, bottom) crop to every frame.

    Use this as a deliberate object-focus step, not an automatic segmentation
    claim. Inspect its contact sheet before reconstructing.
    """
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("crop box must be normalized (left, top, right, bottom) within 0..1")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(image_files(image_dir)):
        image = cv2.imread(str(path)); height, width = image.shape[:2]
        crop = image[round(top * height):round(bottom * height), round(left * width):round(right * width)]
        cv2.imwrite(str(output_dir / f"frame_{index:06d}.jpg"), crop)
    return output_dir


def _find_recon_artifacts(recon_dir: Path) -> tuple[Path, Path]:
    """Return (pointcloud_path, poses_path) for whichever reconstruction method was used."""
    candidates = [
        (recon_dir / "mast3r_pointcloud.ply", recon_dir / "mast3r_poses.npz"),
        (recon_dir / "vggt_pointcloud.ply",   recon_dir / "vggt_poses.npz"),
        (recon_dir / "dust3r_pointcloud.ply",  recon_dir / "dust3r_poses.npz"),
    ]
    for cloud_path, poses_path in candidates:
        if cloud_path.exists() and poses_path.exists():
            return cloud_path, poses_path
    # Fallback: find any .ply + any .npz
    plys  = list(recon_dir.glob("*pointcloud*.ply"))
    npzs  = list(recon_dir.glob("*poses*.npz"))
    if plys and npzs:
        return plys[0], npzs[0]
    raise FileNotFoundError(
        f"No point-cloud/poses pair found in {recon_dir}. "
        "Expected e.g. mast3r_pointcloud.ply + mast3r_poses.npz or vggt_* equivalents."
    )


def reconstruction_diagnostics(recon_dir: str | Path, reports_dir: str | Path, max_points: int = 50_000) -> dict:
    """Measure cloud scale/density and camera-orbit health; write two diagnostic plots."""
    recon_dir, reports_dir = Path(recon_dir), Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cloud_path, poses_path = _find_recon_artifacts(recon_dir)
    cloud = trimesh.load(cloud_path)
    points, colors = np.asarray(cloud.vertices), np.asarray(cloud.colors)[:, :3] / 255.0
    valid = np.isfinite(points).all(axis=1)
    points, colors = points[valid], colors[valid]
    rng = np.random.default_rng(0)
    sample = rng.choice(len(points), min(max_points, len(points)), replace=False)
    sample_points, sample_colors = points[sample], colors[sample]
    nn = cKDTree(sample_points).query(sample_points, k=2)[0][:, 1]

    poses = np.load(poses_path)
    centres = poses["camera_to_world"][:, :3, 3]
    step = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    stats = {
        "point_count": int(len(points)),
        "bounds": {"min": points.min(0).tolist(), "max": points.max(0).tolist(), "extent": (points.max(0) - points.min(0)).tolist()},
        "robust_1_99_extent": (np.percentile(points, 99, axis=0) - np.percentile(points, 1, axis=0)).tolist(),
        "nearest_neighbor": {"median": float(np.median(nn)), "p95": float(np.percentile(nn, 95)), "p99": float(np.percentile(nn, 99))},
        "camera_orbit": {"views": int(len(centres)), "step_distances": step.tolist(), "median_step": float(np.median(step)), "min_step": float(step.min()), "max_step": float(step.max())},
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, dims, label in zip(axes, ((0, 1), (0, 2), (1, 2)), ("XY", "XZ", "YZ")):
        ax.scatter(sample_points[:, dims[0]], sample_points[:, dims[1]], c=sample_colors, s=.2, linewidths=0)
        ax.set_title(f"Cloud projection: {label}"); ax.set_aspect("equal"); ax.set_xlabel("XYZ"[dims[0]]); ax.set_ylabel("XYZ"[dims[1]])
    fig.tight_layout(); cloud_plot = reports_dir / "cloud_projections.png"; fig.savefig(cloud_plot, dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(centres[:, 0], centres[:, 1], "o-", color="tab:blue")
    for index, centre in enumerate(centres): ax.annotate(str(index), centre[:2], fontsize=8)
    ax.set_title("Estimated camera path (XY)"); ax.set_aspect("equal"); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(alpha=.3)
    fig.tight_layout(); camera_plot = reports_dir / "camera_path_xy.png"; fig.savefig(camera_plot, dpi=180); plt.close(fig)

    stats["artifacts"] = {"cloud_projections": str(cloud_plot), "camera_path": str(camera_plot)}
    write_json(reports_dir / "reconstruction_diagnostics.json", stats)
    return stats


def verify_exports(run_dir: str | Path) -> dict:
    """Verify public output copies exist and exactly match working artifacts (method-agnostic)."""
    run_dir = Path(run_dir)
    recon_dir = run_dir / "recon"
    # Detect which method was used by finding any pointcloud ply in the recon dir
    method = "mast3r"
    for m in ("mast3r", "vggt", "dust3r"):
        if (recon_dir / f"{m}_pointcloud.ply").exists():
            method = m
            break
    pairs = {
        "point_cloud": (recon_dir / f"{method}_pointcloud.ply", run_dir / "outputs" / "point_clouds" / f"{method}_pointcloud.ply"),
        "scene": (recon_dir / f"{method}_scene.glb", run_dir / "outputs" / "meshes" / f"{method}_scene.glb"),
    }
    result = {}
    for name, (working, public) in pairs.items():
        exists = working.is_file() and public.is_file()
        same = exists and working.stat().st_size == public.stat().st_size
        if same:
            same = hashlib.sha256(working.read_bytes()).digest() == hashlib.sha256(public.read_bytes()).digest()
        result[name] = {"working": str(working), "public": str(public), "exists": exists, "identical": same,
                        "bytes": public.stat().st_size if public.is_file() else 0}
    if not all(item["identical"] for item in result.values()):
        raise RuntimeError(f"Export verification failed: {result}")
    return result


def pose_quality_gate(diagnostics: dict, *, min_relative_step: float = 0.20, max_relative_step: float = 2.0) -> dict:
    """Simple transparent warning gate for duplicate views and pose jumps."""
    orbit = diagnostics["camera_orbit"]
    median = orbit["median_step"]
    min_ratio = orbit["min_step"] / median if median else 0.0
    max_ratio = orbit["max_step"] / median if median else float("inf")
    warnings = []
    if min_ratio < min_relative_step: warnings.append("near-duplicate or collapsed camera pose")
    if max_ratio > max_relative_step: warnings.append("large camera-pose jump")
    return {"passed": not warnings, "min_step_over_median": min_ratio, "max_step_over_median": max_ratio,
            "warnings": warnings, "thresholds": {"min_relative_step": min_relative_step, "max_relative_step": max_relative_step}}
