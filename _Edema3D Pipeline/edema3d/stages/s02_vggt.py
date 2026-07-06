"""VGGT pose-free reconstruction adapter."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from ..io_utils import image_files, write_json


def find_vggt_root(project_root: Path) -> Path:
    candidates = [
        Path(os.environ["VGGT_ROOT"]).expanduser() if "VGGT_ROOT" in os.environ else None,
        project_root / "third_party" / "vggt",
        project_root.parent / "_Neural Surface Rendering" / "third_party" / "vggt",
    ]
    for candidate in candidates:
        if candidate and (candidate / "vggt").exists():
            return candidate.resolve()
    raise RuntimeError(
        "VGGT source was not found. Set VGGT_ROOT or place the VGGT repo at third_party/vggt."
    )


def select_images(image_dir: Path, max_images: int) -> list[Path]:
    images = image_files(image_dir)
    if len(images) < 2:
        raise ValueError(f"Need at least two images in {image_dir}; found {len(images)}.")
    if len(images) <= max_images:
        return images
    indices = [round(i * (len(images) - 1) / (max_images - 1)) for i in range(max_images)]
    return [images[i] for i in indices]


def choose_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_vggt(
    images_dir: Path,
    output_dir: Path,
    *,
    project_root: Path,
    max_images: int = 8,
    device: str = "auto",
    min_confidence_pct: float = 25.0,
) -> dict:
    """Run VGGT and export a point cloud, camera poses and diagnostics."""
    vggt_root = find_vggt_root(project_root)
    sys.path.insert(0, str(vggt_root))

    import matplotlib.pyplot as plt
    import torch
    import trimesh
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    selected = select_images(images_dir, max_images)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(device)

    model = VGGT.from_pretrained("facebook/VGGT-1B")
    model.eval()
    compute_dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    if device == "cuda" and compute_dtype == torch.float32:
        compute_dtype = torch.float16
    if device in {"mps", "cpu"}:
        compute_dtype = torch.float32
    model = model.to(device=device, dtype=compute_dtype)

    image_tensor = load_and_preprocess_images([str(p) for p in selected]).to(device=device, dtype=compute_dtype)
    with torch.no_grad():
        if device == "cuda":
            with torch.cuda.amp.autocast(dtype=compute_dtype):
                predictions = model(image_tensor)
        else:
            predictions = model(image_tensor)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], image_tensor.shape[-2:])
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    np_preds: dict[str, np.ndarray] = {}
    for key, val in predictions.items():
        if isinstance(val, torch.Tensor):
            np_preds[key] = val.float().cpu().numpy().squeeze(0)

    world_points = np_preds["world_points"]
    conf_maps = np_preds["world_points_conf"]
    images_np = np_preds["images"]
    extrinsics = np_preds["extrinsic"]
    intrinsics = np_preds["intrinsic"]
    images_hwc = np.transpose(images_np, (0, 2, 3, 1))

    diagnostics_dir = output_dir / "per_view_diagnostics"
    diagnostics_dir.mkdir(exist_ok=True)
    conf_threshold = float(np.percentile(conf_maps, min_confidence_pct))
    per_view = []
    for idx, conf in enumerate(conf_maps):
        image_path = diagnostics_dir / f"confidence_{idx:02d}.png"
        plt.imsave(image_path, conf, cmap="magma", vmin=np.percentile(conf, 1), vmax=np.percentile(conf, 99))
        per_view.append(
            {
                "index": idx,
                "confidence_median": float(np.median(conf)),
                "confidence_p10": float(np.percentile(conf, 10)),
                "confidence_p90": float(np.percentile(conf, 90)),
                "fraction_above_threshold": float(np.mean(conf > conf_threshold)),
                "confidence_map": str(image_path),
            }
        )
    write_json(diagnostics_dir / "per_view_metrics.json", {"views": per_view})

    mask = conf_maps > conf_threshold
    pts = world_points[mask]
    cols = images_hwc[mask]
    valid = np.isfinite(pts).all(axis=1)
    pts, cols = pts[valid], cols[valid]

    cloud = trimesh.points.PointCloud(pts, colors=(np.clip(cols, 0, 1) * 255).astype(np.uint8))
    cloud_path = output_dir / "vggt_pointcloud.ply"
    cloud.export(cloud_path)

    cam_to_world = np.zeros((len(extrinsics), 4, 4))
    for i, ext in enumerate(extrinsics):
        rotation, translation = ext[:3, :3], ext[:3, 3]
        cam_to_world[i, :3, :3] = rotation.T
        cam_to_world[i, :3, 3] = -rotation.T @ translation
        cam_to_world[i, 3, 3] = 1.0

    scene = trimesh.Scene()
    scene.add_geometry(cloud)
    for c2w in cam_to_world:
        marker = trimesh.creation.icosphere(radius=0.015)
        marker.apply_transform(c2w)
        marker.visual.vertex_colors = [255, 80, 80, 200]
        scene.add_geometry(marker)
    scene_path = output_dir / "vggt_scene.glb"
    scene.export(scene_path)

    _, _, height, width = image_tensor.shape
    inputs_dir = output_dir / "vggt_inputs"
    inputs_dir.mkdir(exist_ok=True)
    for idx, image in enumerate(images_hwc):
        plt.imsave(inputs_dir / f"frame_{idx:03d}.png", np.clip(image, 0, 1))

    poses_path = output_dir / "vggt_poses.npz"
    np.savez_compressed(
        poses_path,
        image_paths=np.array([str(p) for p in selected]),
        processed_image_paths=np.array([str(inputs_dir / f"frame_{idx:03d}.png") for idx in range(len(selected))]),
        camera_to_world=cam_to_world,
        intrinsics=intrinsics,
        image_hw=np.array([height, width]),
    )

    public_cloud = output_dir.parent / "outputs" / "point_clouds" / cloud_path.name
    public_scene = output_dir.parent / "outputs" / "meshes" / scene_path.name
    public_cloud.parent.mkdir(parents=True, exist_ok=True)
    public_scene.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cloud_path, public_cloud)
    shutil.copy2(scene_path, public_scene)

    report = {
        "method": "vggt",
        "device": device,
        "dtype": str(compute_dtype),
        "input_images": [str(p) for p in selected],
        "point_count": int(len(pts)),
        "min_confidence_pct": min_confidence_pct,
        "confidence_threshold": conf_threshold,
        "point_cloud": str(cloud_path),
        "scene_glb": str(scene_path),
        "public_point_cloud": str(public_cloud),
        "public_scene": str(public_scene),
        "poses": str(poses_path),
        "processed_inputs": str(inputs_dir),
        "per_view_diagnostics": str(diagnostics_dir),
    }
    write_json(output_dir / "vggt_result.json", report)
    return report


def vggt_to_nerfstudio_dataset(poses_npz: Path, output_dir: Path, *, use_processed_images: bool = True) -> Path:
    """Convert VGGT camera poses to a Nerfstudio transforms.json dataset."""
    data = np.load(poses_npz)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)

    source_key = "processed_image_paths" if use_processed_images and "processed_image_paths" in data else "image_paths"
    image_paths = [Path(p) for p in data[source_key].tolist()]
    c2w = data["camera_to_world"]
    intrinsics = data["intrinsics"]
    height, width = [int(v) for v in data["image_hw"]]

    frames = []
    for idx, image_path in enumerate(image_paths):
        suffix = image_path.suffix.lower() or ".png"
        target = images_dir / f"frame_{idx:03d}{suffix}"
        shutil.copy2(image_path, target)
        K = intrinsics[idx]
        frames.append(
            {
                "file_path": f"images/{target.name}",
                "fl_x": float(K[0, 0]),
                "fl_y": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
                "w": width,
                "h": height,
                "transform_matrix": c2w[idx].tolist(),
            }
        )

    first = frames[0]
    transforms = {
        "camera_model": "OPENCV",
        "fl_x": first["fl_x"],
        "fl_y": first["fl_y"],
        "cx": first["cx"],
        "cy": first["cy"],
        "w": width,
        "h": height,
        "frames": frames,
    }
    path = output_dir / "transforms.json"
    path.write_text(json.dumps(transforms, indent=2) + "\n", encoding="utf-8")
    return path
