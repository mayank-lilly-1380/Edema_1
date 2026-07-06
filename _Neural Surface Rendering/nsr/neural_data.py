"""Export MASt3R poses/images into a Nerfstudio-style posed-image dataset."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def export_nerfstudio_dataset(recon_dir: str | Path, output_dir: str | Path) -> Path:
    """Export the MASt3R-selected views and approximate intrinsics to transforms.json.

    MASt3R's focal values are in its 512-pixel inference coordinate system;
    they are scaled back to each source image's longest side. Treat this as a
    practical initialization, not calibrated ground truth.
    """
    recon_dir, output_dir = Path(recon_dir), Path(output_dir)
    result = json.loads((recon_dir / "mast3r_result.json").read_text())
    poses = np.load(recon_dir / "mast3r_poses.npz")
    source_paths = [Path(path) for path in poses["image_paths"]]
    images_dir = output_dir / "images"; images_dir.mkdir(parents=True, exist_ok=True)
    for old in images_dir.iterdir():
        if old.is_file(): old.unlink()
    frames = []
    for index, (source, c2w, focal) in enumerate(zip(source_paths, poses["camera_to_world"], poses["focals"])):
        image = cv2.imread(str(source))
        if image is None: raise ValueError(f"Cannot read posed MASt3R image {source}")
        height, width = image.shape[:2]
        target = images_dir / f"frame_{index:04d}{source.suffix.lower()}"
        shutil.copy2(source, target)
        scale = max(width, height) / 512.0
        frames.append({"file_path": f"images/{target.name}", "fl_x": float(focal * scale), "fl_y": float(focal * scale),
                       "cx": width / 2, "cy": height / 2, "w": width, "h": height, "transform_matrix": c2w.tolist()})
    transforms = {"camera_model": "OPENCV", "applied_transform": np.eye(4).tolist(), "frames": frames,
                  "mast3r_result": str(recon_dir / "mast3r_result.json"),
                  "note": "Intrinsics are MASt3R-derived approximate values; validate before metric use."}
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "transforms.json"; path.write_text(json.dumps(transforms, indent=2) + "\n")
    return path
