"""Shape and volume measurements for reconstructed feet."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d


def _pca_basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    centered = points - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return center, vt.T


def _pca_extents(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center, basis = _pca_basis(points)
    aligned = (points - center) @ basis
    return aligned.max(axis=0) - aligned.min(axis=0), basis


def measure_geometry(path: str | Path, *, mm_per_unit: float | None = None) -> dict:
    """Measure length/width/height and mesh volume when available.

    Values are in reconstruction units unless `mm_per_unit` is supplied. VGGT
    scale is not metric by itself, so clinical measurements need a scale marker,
    known foot length, or another calibration step.
    """
    path = Path(path)
    mesh = o3d.io.read_triangle_mesh(str(path))
    points = np.asarray(mesh.vertices)
    if not len(points):
        points = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError(f"No finite geometry points found in {path}")

    extents, _ = _pca_extents(points)
    ordered = np.sort(extents)[::-1]
    scale = 1.0 if mm_per_unit is None else mm_per_unit
    unit = "reconstruction_units" if mm_per_unit is None else "mm"

    result = {
        "source": str(path),
        "unit": unit,
        "length": float(ordered[0] * scale),
        "width": float(ordered[1] * scale),
        "height": float(ordered[2] * scale),
        "mm_per_unit": mm_per_unit,
        "scale_warning": None
        if mm_per_unit is not None
        else "VGGT is not metric by default; supply mm_per_unit before using clinical units.",
    }

    if len(mesh.vertices) and len(mesh.triangles):
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_degenerate_triangles()
        result["mesh_watertight"] = bool(mesh.is_watertight())
        try:
            volume = float(mesh.get_volume())
        except RuntimeError:
            volume = None
        result["volume"] = None if volume is None else volume * (scale**3)
        result["volume_unit"] = f"{unit}^3" if volume is not None else None

    return result


def calibrate_scale_from_length(measured_length_units: float, known_length_mm: float) -> float:
    if measured_length_units <= 0:
        raise ValueError("measured_length_units must be positive.")
    if known_length_mm <= 0:
        raise ValueError("known_length_mm must be positive.")
    return known_length_mm / measured_length_units


def save_measurement(report: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
