"""Per-run paths for Gaussian splatting experiments."""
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
    def run_dir(self) -> Path:
        return self.root / "data" / "runs" / self.name

    @property
    def frames(self) -> Path:
        return self.run_dir / "frames"

    @property
    def nerfstudio_data(self) -> Path:
        return self.run_dir / "nerfstudio_data"

    @property
    def train(self) -> Path:
        return self.run_dir / "train"

    @property
    def exports(self) -> Path:
        return self.run_dir / "exports"

    @property
    def reports(self) -> Path:
        return self.run_dir / "reports"

    @property
    def manifest(self) -> Path:
        return self.run_dir / "run_manifest.json"

    def make_all(self) -> "RunPaths":
        for path in (self.frames, self.nerfstudio_data, self.train, self.exports, self.reports):
            ensure_dir(path)
        return self


def run_paths(run_name: str, root: str | Path | None = None) -> RunPaths:
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    return RunPaths(root, run_name).make_all()
