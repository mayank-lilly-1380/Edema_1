"""Stage 10 - Surface reconstruction (meshing).

Turn the cleaned dense point cloud into a triangle mesh. Methods that take a
point cloud share the signature ``method(pcd, ...) -> TriangleMesh``; OpenMVS
reconstructs from its own dense scene and lives in ``openmvs_reconstruct_mesh``.

Methods (point-cloud based)
---------------------------
poisson          Screened Poisson (Open3D). Watertight, smooth; great for organic
                 shapes like a foot. Needs oriented normals. ``density_quantile``
                 trims low-confidence extrapolated regions.
ball_pivoting    Rolling-ball triangulation (Open3D). Preserves detail, leaves
                 holes where sampling is sparse. CPU-only, no extrapolation.
alpha_shape      Alpha-shape triangulation (Open3D). Good for closing concavities;
                 sensitive to the ``alpha`` scale.
screened_poisson PoissonRecon via pymeshlab (finer control of depth/samples).
                 requires: pymeshlab.

Additional (dense-scene based)
------------------------------
openmvs          ReconstructMesh on the OpenMVS dense scene (Delaunay + graph-cut).
                 Call ``openmvs_reconstruct_mesh(scene_dense_mvs, ...)``.
                 requires: openmvs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..capabilities import binary_path
from ..registry import Registry

MESH = Registry("mesh")


def _ensure_normals(pcd):
    if not pcd.has_normals():
        import open3d as o3d
        pcd = type(pcd)(pcd)
        pcd.estimate_normals()
        try:
            pcd.orient_normals_consistent_tangent_plane(30)
        except Exception:
            pass
    return pcd


@MESH.register("poisson")
def _poisson(pcd, depth: int = 9, density_quantile: float = 0.03, **_):
    """Screened Poisson surface reconstruction (Open3D)."""
    import open3d as o3d
    pcd = _ensure_normals(pcd)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth)
    densities = np.asarray(densities)
    if density_quantile > 0 and densities.size:
        mesh.remove_vertices_by_mask(densities < np.quantile(densities, density_quantile))
    mesh.compute_vertex_normals()
    return mesh


@MESH.register("ball_pivoting")
def _ball_pivoting(pcd, radius_multipliers=(1.5, 2.0, 3.0, 4.0), **_):
    """Ball-pivoting triangulation (Open3D)."""
    import open3d as o3d
    pcd = _ensure_normals(pcd)
    dists = np.asarray(pcd.compute_nearest_neighbor_distance())
    dists = dists[dists > 0]
    if dists.size == 0:
        raise ValueError("Cannot estimate ball radius from this cloud.")
    base = float(np.median(dists))
    radii = o3d.utility.DoubleVector([base * m for m in radius_multipliers])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)
    mesh.compute_vertex_normals()
    return mesh


@MESH.register("alpha_shape")
def _alpha_shape(pcd, alpha: float | None = None, **_):
    """Alpha-shape triangulation (Open3D). Auto-picks alpha from spacing if None."""
    import open3d as o3d
    if alpha is None:
        dists = np.asarray(pcd.compute_nearest_neighbor_distance())
        dists = dists[dists > 0]
        alpha = float(np.median(dists) * 5.0) if dists.size else 1.0
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    mesh.compute_vertex_normals()
    return mesh


@MESH.register("screened_poisson", requires=("pymeshlab",))
def _screened_poisson(pcd, depth: int = 9, samples_per_node: float = 1.5, **_):
    """Screened Poisson via pymeshlab (PoissonRecon)."""
    import pymeshlab  # type: ignore
    import open3d as o3d
    pcd = _ensure_normals(pcd)
    ms = pymeshlab.MeshSet()
    m = pymeshlab.Mesh(vertex_matrix=np.asarray(pcd.points),
                       v_normals_matrix=np.asarray(pcd.normals))
    ms.add_mesh(m)
    ms.generate_surface_reconstruction_screened_poisson(
        depth=depth, samplespernode=samples_per_node)
    out = ms.current_mesh()
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(out.vertex_matrix()),
        o3d.utility.Vector3iVector(out.face_matrix()))
    mesh.compute_vertex_normals()
    return mesh


def openmvs_reconstruct_mesh(scene_dense_mvs, output_ply, decimate: float = 1.0,
                             texture: bool = False, **_) -> Path:
    """OpenMVS ReconstructMesh (+ optional TextureMesh) on a dense .mvs scene."""
    import os
    from ..capabilities import require
    from ..proc import run
    require("openmvs")
    bin_dir = Path(binary_path("openmvs")).parent
    ext = ".exe" if os.name == "nt" else ""
    scene = Path(scene_dense_mvs)
    mesh_mvs = scene.with_name("scene_dense_mesh.mvs")
    run([str(bin_dir / f"ReconstructMesh{ext}"), "-i", str(scene),
         "-o", str(mesh_mvs), "--decimate", str(decimate)])
    if texture:
        run([str(bin_dir / f"TextureMesh{ext}"), "-i", str(mesh_mvs),
             "-o", str(mesh_mvs.with_name("scene_dense_mesh_textured.mvs"))])
    produced = scene.with_name("scene_dense_mesh.ply")
    output_ply = Path(output_ply)
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    if produced.exists():
        produced.replace(output_ply)
    return output_ply


METHODS = MESH.methods() + ["openmvs"]


def run(method: str, pcd, **kwargs):
    """Mesh a point cloud with a point-cloud-based method (not 'openmvs')."""
    if method == "openmvs":
        raise ValueError("Use openmvs_reconstruct_mesh(scene_dense_mvs, ...) for OpenMVS.")
    return MESH.run(method, pcd, **kwargs)
