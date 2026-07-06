"""NeuS high-fidelity path helpers using VGGT poses."""
from __future__ import annotations

import json
from pathlib import Path

from ..proc import require_executable, run


def train_neus(
    data_dir: Path,
    output_dir: Path,
    *,
    experiment_name: str,
    method: str = "neus-facto",
    max_num_iterations: int = 30000,
    viewer: bool = False,
    require_cuda: bool = True,
) -> Path:
    require_executable("ns-train")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Training needs PyTorch installed in the active environment.") from exc
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("NeuS training is expected to run in a CUDA environment.")
    output_dir.mkdir(parents=True, exist_ok=True)
    args = [
        "ns-train",
        method,
        "--data",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--experiment-name",
        experiment_name,
        "--max-num-iterations",
        str(max_num_iterations),
        "--vis",
        "viewer" if viewer else "tensorboard",
    ]
    run(args, record_to=output_dir.parent.parent / "reports" / "neus_train_command.json")
    return newest_config(output_dir)


def newest_config(train_root: Path) -> Path:
    configs = sorted(train_root.rglob("config.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not configs:
        raise RuntimeError(f"No Nerfstudio config.yml found under {train_root}.")
    return configs[0]


def export_neus_mesh(config_path: Path, output_dir: Path, *, method: str = "marching-cubes") -> Path:
    if method not in {"marching-cubes", "tsdf", "poisson"}:
        raise ValueError("method must be one of: marching-cubes, tsdf, poisson")
    require_executable("ns-export")
    output_dir.mkdir(parents=True, exist_ok=True)
    args = [
        "ns-export",
        method,
        "--load-config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]
    run(args, record_to=output_dir.parent.parent / "reports" / "neus_export_command.json")
    meshes = sorted(
        [p for p in output_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".ply", ".obj", ".glb"}],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not meshes:
        raise RuntimeError(f"No exported mesh found in {output_dir}.")
    (output_dir.parent.parent / "reports" / "neus_export.json").write_text(
        json.dumps({"config": str(config_path), "method": method, "mesh": str(meshes[0])}, indent=2) + "\n",
        encoding="utf-8",
    )
    return meshes[0]
