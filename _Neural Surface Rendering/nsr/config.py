"""Per-run paths for the learned reconstruction branch."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class RunPaths:
    root: Path
    name: str

    @property
    def run_dir(self) -> Path: return self.root / "data" / "runs" / self.name
    @property
    def frames(self) -> Path: return self.run_dir / "frames"
    @property
    def selected_frames(self) -> Path: return self.run_dir / "selected_frames"
    @property
    def model_frames(self) -> Path: return self.run_dir / "model_frames"
    @property
    def masks(self) -> Path: return self.run_dir / "masks"
    @property
    def masked_frames(self) -> Path: return self.run_dir / "masked_frames"
    @property
    def recon(self) -> Path: return self.run_dir / "recon"
    @property
    def neural(self) -> Path: return self.run_dir / "neural"
    @property
    def outputs(self) -> Path: return self.run_dir / "outputs"
    @property
    def point_clouds(self) -> Path: return self.outputs / "point_clouds"
    @property
    def meshes(self) -> Path: return self.outputs / "meshes"
    @property
    def reports(self) -> Path: return self.run_dir / "reports"

    def make_all(self) -> "RunPaths":
        for path in (self.frames, self.selected_frames, self.model_frames, self.masks, self.masked_frames, self.recon, self.neural, self.point_clouds, self.meshes, self.reports):
            ensure_dir(path)
        return self


def run_paths(run_name: str, root: str | Path | None = None) -> RunPaths:
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    return RunPaths(root, run_name).make_all()
