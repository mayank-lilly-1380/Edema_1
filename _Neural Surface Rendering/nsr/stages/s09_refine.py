"""Optional mesh refinement: smoothing, hole filling, vertex-color baking."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d


# ── Smoothing ────────────────────────────────────────────────────────────────

def smooth(
    mesh_path: str | Path,
    output_path: str | Path,
    *,
    iterations: int = 5,
    method: str = "taubin",
) -> dict:
    """
    Reduce Poisson surface ripples.

    method='taubin' (default) preserves volume better than laplacian.
    method='laplacian' shrinks the mesh slightly but is faster.
    iterations: 3–5 subtle, 10–20 aggressive (may lose fine detail).
    """
    mesh_path, output_path = Path(mesh_path), Path(output_path)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.compute_vertex_normals()
    before = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    if method == "taubin":
        smoothed = mesh.filter_smooth_taubin(number_of_iterations=iterations)
    else:
        smoothed = mesh.filter_smooth_laplacian(number_of_iterations=iterations)

    smoothed.compute_vertex_normals()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), smoothed)

    return {"method": method, "iterations": iterations, **before, "output": str(output_path)}


# ── Hole filling ─────────────────────────────────────────────────────────────

def fill_holes(mesh_path: str | Path, output_path: str | Path) -> dict:
    """
    Fill small holes left by occluded regions.
    Uses trimesh's repair utilities (no extra deps beyond trimesh).
    """
    import trimesh
    import trimesh.repair

    mesh_path, output_path = Path(mesh_path), Path(output_path)
    tm = trimesh.load(str(mesh_path), force="mesh")
    before_faces = len(tm.faces)
    trimesh.repair.fill_holes(tm)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(output_path))

    return {
        "faces_before": before_faces,
        "faces_after": len(tm.faces),
        "holes_filled": len(tm.faces) - before_faces,
        "is_watertight": bool(tm.is_watertight),
        "output": str(output_path),
    }


# ── Vertex color baking ───────────────────────────────────────────────────────

def bake_vertex_colors(
    mesh_path: str | Path,
    poses_path: str | Path,
    *,
    output_path: str | Path,
    min_cosine: float = 0.15,
) -> dict:
    """
    Back-project image colors onto mesh vertices using saved camera poses.

    Uses the preprocessed images saved by run_vggt.py (vggt_inputs/ folder)
    which are already in the same pixel space as the intrinsics matrix.

    For each vertex the color is the weighted average of all cameras that
    can see it (front-facing, in-bounds), weighted by cos(view-angle).
    Vertices with no coverage stay mid-grey.
    """
    import cv2

    mesh_path  = Path(mesh_path)
    poses_path = Path(poses_path)
    output_path = Path(output_path)

    # ── Load poses ────────────────────────────────────────────────────────────
    poses = np.load(poses_path)
    c2w   = poses["camera_to_world"]                              # (N, 4, 4)
    N = len(c2w)

    # Prefer full intrinsic matrices; fall back to focal-only
    if "intrinsics" in poses and "image_hw" in poses:
        K_all   = poses["intrinsics"]                             # (N, 3, 3)
        H_proc, W_proc = int(poses["image_hw"][0]), int(poses["image_hw"][1])
        use_full_K = True
    else:
        focals      = poses["focals"]
        use_full_K  = False
        H_proc = W_proc = None

    # ── Find input images ─────────────────────────────────────────────────────
    # Prefer the preprocessed images saved by the runner (exact camera space)
    inputs_dir = poses_path.parent / "vggt_inputs"
    if inputs_dir.exists():
        img_paths = sorted(inputs_dir.glob("frame_*.png"))[:N]
    else:
        # Fall back to original model_frames (stored in poses)
        img_paths = [Path(p) for p in poses["image_paths"]][:N]

    images = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is None:
            images.append(None)
            continue
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32))

    # ── Load mesh ─────────────────────────────────────────────────────────────
    mesh   = o3d.io.read_triangle_mesh(str(mesh_path))
    verts  = np.asarray(mesh.vertices)                            # (V, 3)
    V = len(verts)
    verts_h = np.hstack([verts, np.ones((V, 1))])                 # (V, 4)

    color_sum  = np.zeros((V, 3), dtype=np.float64)
    weight_sum = np.zeros(V,      dtype=np.float64)

    for i, img in enumerate(images):
        if img is None:
            continue

        img_h, img_w = img.shape[:2]

        # Build intrinsic values for this camera
        if use_full_K:
            K  = K_all[i]
            fx, fy = float(K[0, 0]), float(K[1, 1])
            # K was computed for H_proc×W_proc; scale if loaded image differs
            sx = img_w / W_proc
            sy = img_h / H_proc
            fx, fy = fx * sx, fy * sy
            cx = float(K[0, 2]) * sx
            cy = float(K[1, 2]) * sy
        else:
            fx = fy = float(focals[i]) * (img_w / (W_proc or img_w))
            cx, cy = img_w / 2.0, img_h / 2.0

        # world → camera space
        w2c   = np.linalg.inv(c2w[i])                            # (4, 4)
        v_cam = (w2c @ verts_h.T).T                              # (V, 4)
        z     = v_cam[:, 2]

        # Visible = in front of camera
        front  = z > 1e-4
        norm_z = z / np.sqrt((v_cam[:, :3] ** 2).sum(axis=1) + 1e-8)
        cos_w  = np.clip(norm_z, 0.0, 1.0)
        use    = front & (cos_w > min_cosine)
        if not use.any():
            continue

        # Project to pixel coordinates
        px = np.where(use, fx * v_cam[:, 0] / np.where(front, z, 1.0) + cx, -1.0)
        py = np.where(use, fy * v_cam[:, 1] / np.where(front, z, 1.0) + cy, -1.0)

        in_bounds = use & (px >= 0) & (px < img_w) & (py >= 0) & (py < img_h)
        if not in_bounds.any():
            continue

        xi = np.clip(np.round(px[in_bounds]).astype(int), 0, img_w - 1)
        yi = np.clip(np.round(py[in_bounds]).astype(int), 0, img_h - 1)

        sampled = img[yi, xi]                                     # (M, 3)
        w = cos_w[in_bounds]

        color_sum[in_bounds]  += sampled * w[:, None]
        weight_sum[in_bounds] += w

    # ── Blend ─────────────────────────────────────────────────────────────────
    covered = weight_sum > 0
    vertex_colors = np.full((V, 3), 127.0, dtype=np.float64)
    vertex_colors[covered] = color_sum[covered] / weight_sum[covered, None]
    vertex_colors = np.clip(vertex_colors, 0, 255)

    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors / 255.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)

    return {
        "vertices": V,
        "cameras_used": sum(1 for img in images if img is not None),
        "coverage_pct": float(covered.sum() / V * 100),
        "uncovered_vertices": int((~covered).sum()),
        "output": str(output_path),
    }
