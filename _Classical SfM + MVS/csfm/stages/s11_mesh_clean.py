"""Stage 11 - Mesh cleanup (composable).

Post-process the raw mesh: drop junk geometry, keep the foot component, smooth,
simplify, and (optionally) fill holes. Composable like Stage 9.

Operations
----------
remove_degenerate     Drop degenerate/duplicate triangles & unreferenced verts.
keep_largest_component Keep the largest connected triangle cluster (the foot).
smooth_taubin         Taubin smoothing (volume-preserving, anti-shrink).
smooth_laplacian      Simple Laplacian smoothing (shrinks; use sparingly).
decimate              Quadric decimation to a target triangle count.
fill_holes            Fill holes up to a size (Open3D tensor mesh / pymeshlab).
"""

from __future__ import annotations

from ..registry import Registry

MESH_OPS = Registry("mesh_ops")


@MESH_OPS.register("remove_degenerate")
def _remove_degenerate(mesh, **_):
    """Remove degenerate/duplicate triangles and unreferenced vertices."""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


@MESH_OPS.register("keep_largest_component")
def _largest_component(mesh, **_):
    """Keep the largest connected component by triangle count."""
    import numpy as np
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    counts = np.asarray(counts)
    if counts.size == 0:
        return mesh
    biggest = int(np.argmax(counts))
    mesh.remove_triangles_by_mask(labels != biggest)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


@MESH_OPS.register("smooth_taubin")
def _taubin(mesh, iterations: int = 10, **_):
    """Taubin smoothing (volume preserving)."""
    out = mesh.filter_smooth_taubin(number_of_iterations=iterations)
    out.compute_vertex_normals()
    return out


@MESH_OPS.register("smooth_laplacian")
def _laplacian(mesh, iterations: int = 5, **_):
    """Laplacian smoothing (note: shrinks the surface)."""
    out = mesh.filter_smooth_laplacian(number_of_iterations=iterations)
    out.compute_vertex_normals()
    return out


@MESH_OPS.register("decimate")
def _decimate(mesh, target_triangles: int = 200_000, **_):
    """Quadric decimation to a target triangle count."""
    out = mesh.simplify_quadric_decimation(int(target_triangles))
    out.compute_vertex_normals()
    return out


@MESH_OPS.register("fill_holes")
def _fill_holes(mesh, hole_size: float = 10.0, **_):
    """Fill holes up to ``hole_size`` (Open3D tensor mesh)."""
    import open3d as o3d
    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    filled = tmesh.fill_holes(hole_size=hole_size)
    out = filled.to_legacy()
    out.compute_vertex_normals()
    return out


def summary(mesh) -> dict:
    return {"vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles),
            "watertight": bool(mesh.is_watertight())}


METHODS = MESH_OPS.methods()


def clean(mesh, ops: list, params: dict | None = None):
    """Apply an ordered list of mesh cleanup ops. ``params`` maps op -> kwargs."""
    params = params or {}
    out = mesh
    for op in ops:
        out = MESH_OPS.run(op, out, **params.get(op, {}))
    return out


def run(op: str, mesh, **kwargs):
    return MESH_OPS.run(op, mesh, **kwargs)
