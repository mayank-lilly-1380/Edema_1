"""Surface mesh extraction from an Edema3D point cloud."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from ..io_utils import write_json


def poisson_mesh(
    cloud_path: str | Path,
    output_path: str | Path,
    *,
    depth: int = 8,
    density_percentile: float = 4.0,
    target_triangles: int = 150_000,
) -> tuple[o3d.geometry.TriangleMesh, dict]:
    """Screened Poisson mesh with density trimming and largest-component cleanup."""
    pcd = o3d.io.read_point_cloud(str(cloud_path))
    if not pcd.has_normals():
        raise ValueError("Cloud must have normals; run clean_point_cloud first.")

    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    density = np.asarray(density)
    cutoff = float(np.percentile(density, density_percentile))
    mesh.remove_vertices_by_mask(density < cutoff)
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()

    labels, counts, areas = mesh.cluster_connected_triangles()
    if len(counts):
        keep = int(np.argmax(areas))
        mesh.remove_triangles_by_mask(np.asarray(labels) != keep)
        mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) > target_triangles:
        mesh = mesh.simplify_quadric_decimation(target_triangles)
    mesh = mesh.filter_smooth_taubin(number_of_iterations=3)
    mesh.compute_vertex_normals()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)
    report = {
        "source_cloud": str(cloud_path),
        "mesh": str(output_path),
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.triangles)),
        "density_cutoff": cutoff,
        "depth": depth,
        "density_percentile": density_percentile,
        "target_triangles": target_triangles,
    }
    write_json(output_path.with_suffix(".json"), report)
    return mesh, report
