"""Per-run paths for Edema3D experiments."""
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
    def vggt(self) -> Path:
        return self.run_dir / "vggt"

    @property
    def point_clouds(self) -> Path:
        return self.run_dir / "outputs" / "point_clouds"

    @property
    def meshes(self) -> Path:
        return self.run_dir / "outputs" / "meshes"

    @property
    def neus_data(self) -> Path:
        return self.run_dir / "neus" / "nerfstudio_data"

    @property
    def neus_train(self) -> Path:
        return self.run_dir / "neus" / "train"

    @property
    def neus_exports(self) -> Path:
        return self.run_dir / "neus" / "exports"

    @property
    def reports(self) -> Path:
        return self.run_dir / "reports"

    @property
    def manifest(self) -> Path:
        return self.run_dir / "run_manifest.json"

    def make_all(self) -> "RunPaths":
        for path in (
            self.frames,
            self.vggt,
            self.point_clouds,
            self.meshes,
            self.neus_data,
            self.neus_train,
            self.neus_exports,
            self.reports,
        ):
            ensure_dir(path)
        return self


def run_paths(run_name: str, root: str | Path | None = None) -> RunPaths:
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    return RunPaths(root, run_name).make_all()
