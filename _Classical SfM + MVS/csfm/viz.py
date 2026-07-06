"""Lightweight matplotlib display helpers for the notebook."""

from __future__ import annotations

import numpy as np

from .io_utils import bgr_to_rgb


def show_image(image_bgr: np.ndarray, title: str | None = None, figsize=(8, 6)) -> None:
    import matplotlib.pyplot as plt
    plt.figure(figsize=figsize)
    plt.imshow(bgr_to_rgb(image_bgr))
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


def show_grid(images_bgr, titles=None, cols: int = 4, figsize=(14, 8)) -> None:
    import matplotlib.pyplot as plt
    n = len(images_bgr)
    if n == 0:
        return
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(bgr_to_rgb(images_bgr[i]))
            if titles is not None and i < len(titles):
                ax.set_title(titles[i], fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_point_cloud(pcd, point_size: float = 2.0, title: str | None = None) -> None:
    """Static matplotlib scatter (works headless / in notebooks without a GL window)."""
    import matplotlib.pyplot as plt
    pts = np.asarray(pcd.points)
    if pts.size == 0:
        print("Empty point cloud.")
        return
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=point_size,
               c=colors if colors is not None else None)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    if title:
        ax.set_title(title)
    _set_equal_aspect(ax, pts)
    plt.tight_layout()
    plt.show()


def _set_equal_aspect(ax, pts: np.ndarray) -> None:
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = float((maxs - mins).max()) / 2.0 or 1.0
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
