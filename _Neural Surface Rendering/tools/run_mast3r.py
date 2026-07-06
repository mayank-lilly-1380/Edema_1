#!/usr/bin/env python3
"""Run MASt3R sparse global alignment and export portable reconstruction files.

This is a thin local runner around the official MASt3R implementation checked
out in ``third_party/mast3r``. It is designed for the pipeline adapter rather
than for MASt3R's Gradio demo.  On Apple Silicon it uses MPS when available.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MAST3R_ROOT = ROOT / "third_party" / "mast3r"
for package_root in (MAST3R_ROOT, MAST3R_ROOT / "dust3r"):
    sys.path.insert(0, str(package_root))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-images", type=int, default=12,
                        help="Evenly sample at most this many views (default: 12; keeps M2 memory practical).")
    parser.add_argument("--image-size", type=int, choices=(224, 512), default=512)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--coarse-iters", type=int, default=60)
    parser.add_argument("--fine-iters", type=int, default=60)
    parser.add_argument("--min-confidence", type=float, default=1.5,
                        help="Discard dense points below this MASt3R confidence threshold.")
    return parser.parse_args()


def choose_device(requested: str) -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def select_images(image_dir: Path, max_images: int) -> list[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".webp"}
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in suffixes)
    if len(images) < 2:
        raise ValueError(f"Need at least two images in {image_dir}; found {len(images)}.")
    if len(images) <= max_images:
        return images
    indices = [round(i * (len(images) - 1) / (max_images - 1)) for i in range(max_images)]
    return [images[i] for i in indices]


def main() -> None:
    args = parse_args()
    if not MAST3R_ROOT.exists():
        raise FileNotFoundError(f"MASt3R source missing: {MAST3R_ROOT}")

    import numpy as np
    import torch
    import trimesh
    from mast3r.demo import get_reconstructed_scene
    from mast3r.model import AsymmetricMASt3R
    from dust3r.utils.device import to_numpy

    device = choose_device(args.device)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable in this PyTorch build.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    images = select_images(args.images, args.max_images)
    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output / "cache"
    cache_dir.mkdir(exist_ok=True)
    print(f"MASt3R: {len(images)} views on {device}; output: {args.output}")

    model_name = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
    model = AsymmetricMASt3R.from_pretrained(model_name).to(device).eval()
    state, glb_path = get_reconstructed_scene(
        str(args.output), None, model, None, device, True, args.image_size, None,
        [str(path) for path in images], "refine+depth", 0.07, args.coarse_iters,
        0.01, args.fine_iters, 1.5, 0.0, True, False, True, False, 0.2,
        "swin", min(5, len(images) - 1), True, 0, 0.0, False,
    )

    scene = state.sparse_ga
    points_per_view, _, confidences = to_numpy(scene.get_dense_pts3d(clean_depth=True))
    rgb_per_view = to_numpy(scene.imgs)
    masks = [confidence > args.min_confidence for confidence in confidences]
    # Preserve the model's per-view confidence maps. These are the most useful
    # intermediate artifact when diagnosing a bad cloud: diffuse low confidence
    # means weak geometry/background; sharp high-confidence regions are reliable.
    import matplotlib.pyplot as plt
    diagnostics_dir = args.output / "per_view_diagnostics"
    diagnostics_dir.mkdir(exist_ok=True)
    per_view = []
    for index, confidence in enumerate(confidences):
        conf = np.asarray(confidence)
        image_path = diagnostics_dir / f"confidence_{index:02d}.png"
        plt.imsave(image_path, conf, cmap="magma", vmin=np.percentile(conf, 1), vmax=np.percentile(conf, 99))
        per_view.append({
            "index": index,
            "confidence_median": float(np.median(conf)),
            "confidence_p10": float(np.percentile(conf, 10)),
            "confidence_p90": float(np.percentile(conf, 90)),
            "fraction_above_threshold": float(np.mean(conf > args.min_confidence)),
            "confidence_map": str(image_path),
        })
    (diagnostics_dir / "per_view_metrics.json").write_text(json.dumps(per_view, indent=2) + "\n")
    points = np.concatenate([
        points.reshape(-1, 3)[mask.reshape(-1)]
        for points, mask in zip(points_per_view, masks)
    ])
    colors = np.concatenate([
        rgb.reshape(-1, 3)[mask.reshape(-1)]
        for rgb, mask in zip(rgb_per_view, masks)
    ])
    valid = np.isfinite(points).all(axis=1)
    points, colors = points[valid], colors[valid]
    cloud = trimesh.points.PointCloud(points, colors=(np.clip(colors, 0, 1) * 255).astype(np.uint8))
    cloud_path = args.output / "mast3r_pointcloud.ply"
    cloud.export(cloud_path)

    scene_path = args.output / "mast3r_scene.glb"
    if Path(glb_path) != scene_path:
        shutil.move(glb_path, scene_path)

    # Keep final artifacts in the same public layout as the classical branch;
    # ``recon/`` remains the model's working directory with cache/diagnostics.
    run_dir = args.output.parent
    point_clouds_dir = run_dir / "outputs" / "point_clouds"
    meshes_dir = run_dir / "outputs" / "meshes"
    point_clouds_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir.mkdir(parents=True, exist_ok=True)
    public_cloud_path = point_clouds_dir / cloud_path.name
    public_scene_path = meshes_dir / scene_path.name
    shutil.copy2(cloud_path, public_cloud_path)
    shutil.copy2(scene_path, public_scene_path)
    export_validation = {
        "point_cloud_copy_bytes": public_cloud_path.stat().st_size,
        "scene_copy_bytes": public_scene_path.stat().st_size,
        "point_cloud_copy_matches": public_cloud_path.stat().st_size == cloud_path.stat().st_size,
        "scene_copy_matches": public_scene_path.stat().st_size == scene_path.stat().st_size,
    }
    if not all(value for key, value in export_validation.items() if key.endswith("matches")):
        raise RuntimeError(f"Public export copy validation failed: {export_validation}")

    poses_path = args.output / "mast3r_poses.npz"
    np.savez_compressed(
        poses_path,
        image_paths=np.array([str(path) for path in images]),
        camera_to_world=to_numpy(scene.get_im_poses()),
        focals=to_numpy(scene.get_focals()),
    )
    report = {
        "method": "mast3r",
        "device": device,
        "input_images": [str(path) for path in images],
        "point_count": int(len(points)),
        "min_confidence": args.min_confidence,
        "point_cloud": str(cloud_path),
        "scene_glb": str(scene_path),
        "public_point_cloud": str(public_cloud_path),
        "public_scene": str(public_scene_path),
        "poses": str(poses_path),
        "per_view_diagnostics": str(diagnostics_dir),
        "export_validation": export_validation,
    }
    (args.output / "mast3r_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
