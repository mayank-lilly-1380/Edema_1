"""Optional Stage 5: neural surface refinement adapters (NeRF / NeuS)."""
from __future__ import annotations

from pathlib import Path

from ..io_utils import write_json
from ..proc import run_template
from ..registry import Registry

METHODS = Registry("neural surface")


def _run(name: str, *, recon_dir: str | Path, output_dir: str | Path, command: str, **extra) -> dict:
    recon_dir, output_dir = Path(recon_dir), Path(output_dir)
    if not recon_dir.exists() or not any(recon_dir.iterdir()):
        raise ValueError(f"No pose-free reconstruction artifacts found in {recon_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "run_manifest.json"
    args = run_template(command, image_dir=recon_dir, output_dir=output_dir, manifest=manifest, extra={"recon_dir": str(recon_dir), **extra})
    artifacts = sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file() and path != manifest)
    record = {"stage": "s05_neural_surface", "method": name, "recon_dir": str(recon_dir), "output_dir": str(output_dir), "command": args, "artifacts": artifacts}
    write_json(manifest, record)
    return record


@METHODS.register("nerf", requires=("nerfstudio",))
def _nerf(**kwargs): return _run("nerf", **kwargs)


@METHODS.register("neus", requires=("torch", "neus"))
def _neus(**kwargs): return _run("neus", **kwargs)


def run(method: str, **kwargs) -> dict:
    return METHODS.run(method, **kwargs)
