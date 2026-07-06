"""Merged stages 4+5: pose-free learned reconstruction adapters."""
from __future__ import annotations

from pathlib import Path

from ..io_utils import image_files, write_json
from ..proc import run_template
from ..registry import Registry

METHODS = Registry("pose-free reconstruction")


def _run(name: str, *, image_dir: str | Path, output_dir: str | Path, command: str, **extra) -> dict:
    image_dir, output_dir = Path(image_dir), Path(output_dir)
    frames = image_files(image_dir)
    if len(frames) < 2: raise ValueError("Pose-free reconstruction needs at least two input images.")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "run_manifest.json"
    args = run_template(command, image_dir=image_dir, output_dir=output_dir, manifest=manifest, extra=extra)
    artifacts = sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file() and path != manifest)
    record = {"stage": "s45_posefree", "method": name, "input_frames": len(frames), "image_dir": str(image_dir), "output_dir": str(output_dir), "command": args, "artifacts": artifacts}
    write_json(manifest, record)
    return record


@METHODS.register("dust3r", requires=("torch", "dust3r"))
def _dust3r(**kwargs): return _run("dust3r", **kwargs)


@METHODS.register("mast3r", requires=("torch", "mast3r"))
def _mast3r(**kwargs): return _run("mast3r", **kwargs)


@METHODS.register("vggt", requires=("torch", "vggt"))
def _vggt(**kwargs): return _run("vggt", **kwargs)


def run(method: str, **kwargs) -> dict:
    return METHODS.run(method, **kwargs)
