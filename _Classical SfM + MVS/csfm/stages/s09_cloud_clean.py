"""Stage 9 - Point-cloud cleanup (composable).

Dense MVS clouds contain the floor/table, stray outliers, and noise. These
operations are *composable*: pick an ordered list and ``clean(...)`` applies them
in sequence. For the foot-on-a-table case, the dominant plane (floor) can be the
large majority of points - ``remove_dominant_plane`` then ``keep_largest_cluster``
is the workhorse combination.

Operations
----------
voxel_downsample      Uniform downsample to a voxel grid (speed + even density).
statistical_outlier   Drop points far from their k-NN mean distance.
radius_outlier        Drop points with too few neighbours within a radius.
remove_dominant_plane RANSAC-fit the largest plane (floor/table) and remove it.
keep_largest_cluster  DBSCAN cluster; keep the biggest blob (the foot).
estimate_normals      (Re)compute oriented normals - needed before Poisson/BPA.
crop_bbox             Keep points inside an axis-aligned bounding box.
"""

from __future__ import annotations

import numpy as np

from ..registry import Registry

CLOUD_OPS = Registry("cloud_ops")


@CLOUD_OPS.register("voxel_downsample")
def _voxel(pcd, voxel_size: float = 1.0, **_):
    """Downsample onto a voxel grid."""
    return pcd.voxel_down_sample(voxel_size=voxel_size)


@CLOUD_OPS.register("statistical_outlier")
def _statistical(pcd, nb_neighbors: int = 30, std_ratio: float = 1.5, **_):
    """Statistical outlier removal (distance-to-neighbours)."""
    cleaned, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors,
                                                std_ratio=std_ratio)
    return cleaned


@CLOUD_OPS.register("radius_outlier")
def _radius(pcd, nb_points: int = 16, radius: float = 2.0, **_):
    """Radius outlier removal (min neighbours within radius)."""
    cleaned, _ = pcd.remove_radius_outlier(nb_points=nb_points, radius=radius)
    return cleaned


@CLOUD_OPS.register("remove_dominant_plane")
def _remove_plane(pcd, distance_threshold: float = 1.0, ransac_n: int = 3,
                  num_iterations: int = 1000, max_planes: int = 1,
                  min_plane_fraction: float = 0.15, **_):
    """Iteratively RANSAC-remove dominant planes (floor/table).

    Removes up to ``max_planes`` planes, stopping early if a fitted plane covers
    less than ``min_plane_fraction`` of the remaining points (so we don't carve
    into the foot once the big flat surfaces are gone).
    """
    out = pcd
    for _ in range(max_planes):
        if len(out.points) < ransac_n:
            break
        _, inliers = out.segment_plane(distance_threshold=distance_threshold,
                                       ransac_n=ransac_n, num_iterations=num_iterations)
        if len(inliers) < min_plane_fraction * len(out.points):
            break
        out = out.select_by_index(inliers, invert=True)
    return out


@CLOUD_OPS.register("keep_largest_cluster")
def _largest_cluster(pcd, eps: float = 1.2, min_points: int = 20, **_):
    """DBSCAN cluster and keep the largest connected blob."""
    if len(pcd.points) < min_points:
        return pcd
    labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=min_points,
                                            print_progress=False))
    if labels.size == 0 or labels.max() < 0:
        return pcd
    counts = np.bincount(labels[labels >= 0])
    keep = np.where(labels == int(np.argmax(counts)))[0]
    return pcd.select_by_index(keep)


@CLOUD_OPS.register("estimate_normals")
def _normals(pcd, radius: float = 2.0, max_nn: int = 30, orient_k: int = 30, **_):
    """Estimate and consistently orient normals."""
    import open3d as o3d
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    try:
        pcd.orient_normals_consistent_tangent_plane(orient_k)
    except Exception:
        pcd.orient_normals_to_align_with_direction()
    return pcd


@CLOUD_OPS.register("crop_bbox")
def _crop_bbox(pcd, min_bound, max_bound, **_):
    """Keep points inside an axis-aligned bounding box."""
    import open3d as o3d
    box = o3d.geometry.AxisAlignedBoundingBox(np.asarray(min_bound, float),
                                              np.asarray(max_bound, float))
    return pcd.crop(box)


def summary(pcd) -> dict:
    pts = np.asarray(pcd.points)
    if pts.size == 0:
        return {"points": 0}
    extent = pts.max(0) - pts.min(0)
    return {"points": int(pts.shape[0]),
            "extent": extent.tolist(),
            "bbox_diagonal": float(np.linalg.norm(extent))}


METHODS = CLOUD_OPS.methods()


def clean(pcd, ops: list, params: dict | None = None):
    """Apply an ordered list of cleanup ops. ``params`` maps op-name -> kwargs.

    Example::
        clean(pcd, ["statistical_outlier", "remove_dominant_plane",
                    "keep_largest_cluster"],
              params={"remove_dominant_plane": {"distance_threshold": 1.5}})
    """
    params = params or {}
    out = pcd
    for op in ops:
        out = CLOUD_OPS.run(op, out, **params.get(op, {}))
    return out


def run(op: str, pcd, **kwargs):
    """Apply a single cleanup op."""
    return CLOUD_OPS.run(op, pcd, **kwargs)
