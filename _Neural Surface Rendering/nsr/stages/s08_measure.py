"""Scale-aware basic dimensions for a learned reconstruction mesh or cloud."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d


def _pca_extents(points: np.ndarray) -> np.ndarray:
    """Return OBB edge lengths via PCA without calling Open3D's crash-prone OBB."""
    centered = points - points.mean(axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    aligned = centered @ Vt.T
    return np.sort(aligned.max(axis=0) - aligned.min(axis=0))[::-1]


def measure(path: str | Path, *, mm_per_unit: float | None = None) -> dict:
    path = Path(path)
    mesh = o3d.io.read_triangle_mesh(str(path))
    points = np.asarray(mesh.vertices)
    if not len(points): points = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    if not len(points): raise ValueError(f"No geometry points found in {path}")
    # Filter NaN/Inf vertices — Open3D's Poisson mesher can produce a small number
    # of degenerate vertices; passing these to OBB causes a SIGSEGV.
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points): raise ValueError(f"All vertices in {path} are non-finite.")
    extents = _pca_extents(points)
    result = {"source": str(path), "units": "reconstruction units",
              "length": float(extents[0]), "width": float(extents[1]), "height": float(extents[2])}
    if mm_per_unit is not None:
        result.update({"units": "mm", "length": float(extents[0] * mm_per_unit),
                       "width": float(extents[1] * mm_per_unit), "height": float(extents[2] * mm_per_unit),
                       "mm_per_unit": mm_per_unit})
    return result


def save(report: dict, path: str | Path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path
