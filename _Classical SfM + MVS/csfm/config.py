"""Per-run directory layout.

Following the ``photo_basic`` convention, every input gets its own run folder so
stale clouds/meshes from one capture never mix with another::

    data/runs/<run_name>/
        frames/          extracted + selected frames (Stage 1-2)
        masks/           segmentation masks          (Stage 3)
        features/        cached keypoints/descriptors (Stage 4)
        matches/         cached matches              (Stage 5)
        colmap/          SfM workspace (database.db, sparse/, dense/)
        outputs/
            point_clouds/   sparse.ply, dense_fused.ply, cleaned.ply
            meshes/         mesh_raw.ply, mesh_clean.ply
        reports/         per-stage diagnostics, plots, measurement json
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class RunPaths:
    """Resolved paths for a single reconstruction run."""

    root: Path
    name: str

    @property
    def run_dir(self) -> Path:
        return self.root / "data" / "runs" / self.name

    @property
    def frames(self) -> Path:
        return self.run_dir / "frames"

    @property
    def masks(self) -> Path:
        return self.run_dir / "masks"

    @property
    def features(self) -> Path:
        return self.run_dir / "features"

    @property
    def matches(self) -> Path:
        return self.run_dir / "matches"

    @property
    def colmap(self) -> Path:
        return self.run_dir / "colmap"

    @property
    def sparse(self) -> Path:
        return self.colmap / "sparse"

    @property
    def dense(self) -> Path:
        return self.colmap / "dense"

    @property
    def point_clouds(self) -> Path:
        return self.run_dir / "outputs" / "point_clouds"

    @property
    def meshes(self) -> Path:
        return self.run_dir / "outputs" / "meshes"

    @property
    def reports(self) -> Path:
        return self.run_dir / "reports"

    def make_all(self) -> "RunPaths":
        for p in (
            self.frames, self.masks, self.features, self.matches, self.colmap,
            self.sparse, self.dense, self.point_clouds, self.meshes, self.reports,
        ):
            ensure_dir(p)
        return self


def run_paths(run_name: str, root: str | Path | None = None) -> RunPaths:
    """Build a RunPaths. ``root`` defaults to the project root (parent of csfm/)."""
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    return RunPaths(root=Path(root), name=run_name).make_all()
