"""Prepare Nerfstudio data with COLMAP poses and sparse points."""
from __future__ import annotations

from pathlib import Path

from ..proc import require_executable, run


def prepare_nerfstudio_data(
    frames_dir: Path,
    output_dir: Path,
    *,
    camera_type: str = "perspective",
    matching_method: str = "sequential",
    sfm_tool: str = "colmap",
    skip_image_processing: bool = False,
    gpu: bool = False,
) -> None:
    require_executable("ns-process-data")
    args = [
        "ns-process-data",
        "images",
        "--data",
        str(frames_dir),
        "--output-dir",
        str(output_dir),
        "--camera-type",
        camera_type,
        "--matching-method",
        matching_method,
        "--sfm-tool",
        sfm_tool,
        "--gpu" if gpu else "--no-gpu",
    ]
    if skip_image_processing:
        args.append("--skip-image-processing")
    run(args, record_to=output_dir.parent / "reports" / "prepare_command.json")
