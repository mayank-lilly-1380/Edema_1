"""Notebook-native interactive viewers for MASt3R artifacts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import trimesh


def point_cloud_figure(path: str | Path, max_points: int = 80_000) -> go.Figure:
    """Return a responsive Plotly 3D view of a PLY point cloud."""
    cloud = trimesh.load(path)
    points = np.asarray(cloud.vertices)
    colors = np.asarray(cloud.colors)[:, :3] if len(cloud.colors) else np.full((len(points), 3), 180)
    rng = np.random.default_rng(0)
    indices = rng.choice(len(points), min(max_points, len(points)), replace=False)
    rgb = [f"rgb({r},{g},{b})" for r, g, b in colors[indices].astype(np.uint8)]
    fig = go.Figure(go.Scatter3d(
        x=points[indices, 0], y=points[indices, 1], z=points[indices, 2],
        mode="markers", marker={"size": 1.2, "color": rgb, "opacity": .82}, name="MASt3R points",
    ))
    fig.update_layout(title=f"MASt3R point cloud — {len(points):,} points (showing {len(indices):,})",
                      scene={"aspectmode": "data", "xaxis_title": "X", "yaxis_title": "Y", "zaxis_title": "Z"},
                      height=720, margin={"l": 0, "r": 0, "t": 45, "b": 0})
    return fig


def camera_path_figure(poses_path: str | Path) -> go.Figure:
    """Return the estimated camera-centre orbit as a rotatable 3D plot."""
    data = np.load(poses_path)
    centres = data["camera_to_world"][:, :3, 3]
    labels = [Path(path).name for path in data["image_paths"]]
    fig = go.Figure(go.Scatter3d(
        x=centres[:, 0], y=centres[:, 1], z=centres[:, 2], mode="lines+markers+text",
        text=[str(index) for index in range(len(centres))], textposition="top center",
        hovertext=labels, hovertemplate="view %{text}: %{hovertext}<extra></extra>",
        marker={"size": 5}, line={"width": 4}, name="camera centres",
    ))
    fig.update_layout(title="Estimated camera path", scene={"aspectmode": "data"}, height=600,
                      margin={"l": 0, "r": 0, "t": 45, "b": 0})
    return fig


def _mesh_trace(path: str | Path, max_triangles: int = 100_000, **kwargs) -> tuple[go.Mesh3d, trimesh.Trimesh]:
    """Load a mesh and return a Mesh3d trace + the trimesh object.
    Automatically uses vertex colors when the mesh has them."""
    mesh = trimesh.load(str(path), force="mesh")
    faces = np.asarray(mesh.faces)
    if len(faces) > max_triangles:
        faces = faces[np.random.default_rng(0).choice(len(faces), max_triangles, replace=False)]
    vertices = np.asarray(mesh.vertices)

    # Detect vertex colors (open3d writes them; trimesh reads as RGBA 0-255)
    vc = None
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc_arr = np.asarray(mesh.visual.vertex_colors)
        if vc_arr.ndim == 2 and vc_arr.shape[0] == len(vertices) and vc_arr.shape[1] >= 3:
            vc = vc_arr[:, :3].astype(np.uint8)

    if vc is not None:
        vertexcolor = [f"rgb({r},{g},{b})" for r, g, b in vc]
        trace = go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            vertexcolor=vertexcolor, flatshading=False, **kwargs,
        )
    else:
        trace = go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color="#c58a50", flatshading=False,
            lighting={"ambient": .35, "diffuse": .75, "specular": .15}, **kwargs,
        )
    return trace, mesh


def mesh_figure(path: str | Path, max_triangles: int = 100_000, title: str | None = None) -> go.Figure:
    """Return a rotatable shaded mesh view. Shows vertex colors when present."""
    trace, mesh = _mesh_trace(path, max_triangles)
    has_colors = "vertexcolor" in trace
    auto_title = (
        f"Mesh — {len(mesh.faces):,} triangles (vertex colors baked)"
        if has_colors else
        f"Poisson surface mesh — {len(mesh.faces):,} triangles"
    )
    fig = go.Figure(trace)
    fig.update_layout(
        title=title or auto_title,
        scene={"aspectmode": "data", "xaxis_title": "X", "yaxis_title": "Y", "zaxis_title": "Z"},
        height=720, margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    return fig


def mesh_diff_figure(
    path_before: str | Path,
    path_after: str | Path,
    title: str | None = None,
) -> go.Figure:
    """Displacement heatmap on the smoothed mesh.

    Each vertex is colored by how far it moved from the original position.
    Plasma scale: dark-purple = unchanged, yellow = most changed.
    Falls back to mesh_compare_figure when vertex counts differ (e.g. after fill_holes).
    """
    before = trimesh.load(str(path_before), force="mesh")
    after  = trimesh.load(str(path_after),  force="mesh")
    va = np.asarray(after.vertices)
    fa = np.asarray(after.faces)

    if len(before.vertices) != len(va):
        return mesh_compare_figure(path_before, path_after, "Before", "After (topology changed)")

    disp = np.linalg.norm(np.asarray(before.vertices) - va, axis=1)  # (V,)
    p99  = float(np.percentile(disp, 99)) or 1e-9

    trace = go.Mesh3d(
        x=va[:, 0], y=va[:, 1], z=va[:, 2],
        i=fa[:, 0], j=fa[:, 1], k=fa[:, 2],
        intensity=disp,
        cmin=0.0, cmax=p99,
        colorscale="plasma",
        intensitymode="vertex",
        showscale=True,
        colorbar={"title": "Displacement", "thickness": 14, "len": 0.6},
        flatshading=False,
    )
    auto_title = f"Smoothing displacement heatmap — p99 movement: {p99:.5f} units (yellow = most changed)"
    fig = go.Figure(trace)
    fig.update_layout(
        title=title or auto_title,
        scene={"aspectmode": "data"},
        height=720, margin={"l": 0, "r": 0, "t": 50, "b": 0},
    )
    return fig


def mesh_compare_figure(
    path_before: str | Path,
    path_after: str | Path,
    label_before: str = "Before",
    label_after: str = "After",
    max_triangles: int = 60_000,
) -> go.Figure:
    """Side-by-side comparison of two meshes in one interactive figure.

    Both panels share the same color scale so differences are visible.
    Useful for inspecting smoothing and hole-filling results.
    """
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=[label_before, label_after],
        horizontal_spacing=0.02,
    )

    for col, (path, label) in enumerate([(path_before, label_before), (path_after, label_after)], start=1):
        trace, mesh = _mesh_trace(path, max_triangles, showscale=False)
        fig.add_trace(trace, row=1, col=col)

    scene_cfg = {"aspectmode": "data", "xaxis_title": "X", "yaxis_title": "Y", "zaxis_title": "Z"}
    fig.update_layout(
        height=620,
        margin={"l": 0, "r": 0, "t": 60, "b": 0},
        showlegend=False,
        scene=scene_cfg,
        scene2=scene_cfg,
    )
    return fig
