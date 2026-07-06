"""Point-cloud cleanup for foot-surface reconstruction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from ..io_utils import write_json


def summary(pcd: o3d.geometry.PointCloud) -> dict:
    points = np.asarray(pcd.points)
    if not len(points):
        return {"points": 0}
    bounds = pcd.get_axis_aligned_bounding_box()
    return {
        "points": int(len(points)),
        "extent": bounds.get_extent().tolist(),
        "center": bounds.get_center().tolist(),
    }


def clean_point_cloud(
    input_path: str | Path,
    output_path: str | Path,
    *,
    voxel_size: float = 0.01,
    nb_neighbors: int = 24,
    std_ratio: float = 1.5,
    cluster_eps: float = 0.05,
    cluster_min_points: int = 30,
    keep_largest_cluster: bool = True,
) -> tuple[o3d.geometry.PointCloud, dict]:
    """Downsample, denoise, keep the dominant object and estimate normals."""
    pcd = o3d.io.read_point_cloud(str(input_path))
    report = {
        "raw": summary(pcd),
        "parameters": {
            "voxel_size": voxel_size,
            "nb_neighbors": nb_neighbors,
            "std_ratio": std_ratio,
            "cluster_eps": cluster_eps,
            "cluster_min_points": cluster_min_points,
            "keep_largest_cluster": keep_largest_cluster,
        },
    }
    pcd = pcd.voxel_down_sample(voxel_size)
    report["voxel"] = summary(pcd)
    if len(pcd.points):
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    report["statistical_outlier"] = summary(pcd)
    if keep_largest_cluster and len(pcd.points):
        labels = np.asarray(pcd.cluster_dbscan(eps=cluster_eps, min_points=cluster_min_points, print_progress=False))
        valid = labels[labels >= 0]
        if len(valid):
            largest = int(np.bincount(valid).argmax())
            pcd = pcd.select_by_index(np.flatnonzero(labels == largest))
            report["largest_cluster_label"] = largest
            report["clusters"] = int(valid.max() + 1)
    report["cluster"] = summary(pcd)
    if len(pcd.points):
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 4, max_nn=40))
        pcd.orient_normals_consistent_tangent_plane(min(30, len(pcd.points)))
    report["normals"] = summary(pcd)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_path), pcd)
    write_json(output_path.with_suffix(".json"), report)
    return pcd, report
