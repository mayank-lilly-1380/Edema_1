#!/usr/bin/env python3
"""Run VGGT feed-forward reconstruction and export portable reconstruction files.

VGGT (Visual Geometry Grounded Transformer) is a single-pass model: it ingests
all images simultaneously and returns dense 3D world-points plus camera poses in
one forward pass — no bundle adjustment.

Memory note: MPS does not implement flash attention, so the global attention
materialises the full (S×P) × (S×P) matrix where S=frames, P=1369 patches.
At float32 this is ~1.93 GB per frame². To stay within ~16 GB unified memory:
  * Run in bfloat16 on MPS (halves allocation)
  * Default MAX_IMAGES is 8  →  8²×1369²×2 ≈ 3.8 GB (safe)
  * 12 frames → ~8.6 GB (borderline); 16 frames → ~15 GB (likely OOM)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VGGT_ROOT = ROOT / "third_party" / "vggt"
sys.path.insert(0, str(VGGT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-images", type=int, default=4,
                        help="Evenly sample at most this many views (default: 4). "
                             "MPS runs float32 (bfloat16 breaks DPT ConvTranspose2d); "
                             "at float32: 4 frames ≈ 1.9 GB attn (safe), 6 ≈ 4.3 GB (borderline).")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--min-confidence-pct", type=float, default=20.0,
                        help="Filter world-points below this percentile of confidence (default: 20).")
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
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in suffixes)
    if len(images) < 2:
        raise ValueError(f"Need at least two images in {image_dir}; found {len(images)}.")
    if len(images) <= max_images:
        return images
    indices = [round(i * (len(images) - 1) / (max_images - 1)) for i in range(max_images)]
    return [images[i] for i in indices]


def main() -> None:
    args = parse_args()
    if not VGGT_ROOT.exists():
        raise FileNotFoundError(f"VGGT source missing: {VGGT_ROOT}")

    import numpy as np
    import torch
    import trimesh
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    import matplotlib.pyplot as plt

    device = choose_device(args.device)
    print(f"VGGT: device={device}")

    images = select_images(args.images, args.max_images)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"VGGT: {len(images)} views; output: {args.output}")

    print("Loading VGGT-1B from HuggingFace hub …")
    model = VGGT.from_pretrained("facebook/VGGT-1B")
    model.eval()

    # MPS note: bfloat16 is nominally supported but some MPS ops (F.interpolate
    # inside the DPT decoder) silently upcast to float32, causing a dtype mismatch
    # when the subsequent ConvTranspose2d still expects bfloat16.  Run float32 on
    # MPS instead; keep frames low (≤4) so the attention matrix stays under ~2 GB.
    if device == "cuda":
        compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        compute_dtype = torch.float32  # MPS and CPU: float32 only

    model = model.to(device=device, dtype=compute_dtype)
    print(f"  dtype: {compute_dtype}")

    print("Preprocessing images …")
    image_tensor = load_and_preprocess_images([str(p) for p in images]).to(device=device, dtype=compute_dtype)
    print(f"  image tensor: {image_tensor.shape} {image_tensor.dtype}")

    print("Running inference …")
    with torch.no_grad():
        if device == "cuda":
            with torch.cuda.amp.autocast(dtype=compute_dtype):
                predictions = model(image_tensor)
        else:
            predictions = model(image_tensor)

    print("Decoding camera poses …")
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], image_tensor.shape[-2:]
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    # Move everything to CPU numpy, squeeze the batch dimension (B=1)
    np_preds: dict[str, np.ndarray] = {}
    for key, val in predictions.items():
        if isinstance(val, torch.Tensor):
            np_preds[key] = val.float().cpu().numpy().squeeze(0)

    # world_points: (S, H, W, 3), world_points_conf: (S, H, W)
    world_points = np_preds["world_points"]     # (S, H, W, 3)
    conf_maps    = np_preds["world_points_conf"] # (S, H, W)
    images_np    = np_preds["images"]            # (S, 3, H, W)
    extrinsics   = np_preds["extrinsic"]         # (S, 3, 4)  world→cam
    intrinsics   = np_preds["intrinsic"]         # (S, 3, 3)

    print("Saving per-view confidence maps …")
    diagnostics_dir = args.output / "per_view_diagnostics"
    diagnostics_dir.mkdir(exist_ok=True)
    conf_threshold = float(np.percentile(conf_maps, args.min_confidence_pct))
    per_view = []
    for idx, conf in enumerate(conf_maps):
        image_path = diagnostics_dir / f"confidence_{idx:02d}.png"
        plt.imsave(image_path, conf, cmap="magma",
                   vmin=np.percentile(conf, 1), vmax=np.percentile(conf, 99))
        per_view.append({
            "index": idx,
            "confidence_median": float(np.median(conf)),
            "confidence_p10": float(np.percentile(conf, 10)),
            "confidence_p90": float(np.percentile(conf, 90)),
            "fraction_above_threshold": float(np.mean(conf > conf_threshold)),
            "confidence_map": str(image_path),
        })
    (diagnostics_dir / "per_view_metrics.json").write_text(json.dumps(per_view, indent=2) + "\n")
    print(f"  confidence threshold (p{args.min_confidence_pct:.0f}): {conf_threshold:.3f}")

    print("Building point cloud …")
    # images_np is (S, 3, H, W) in [0,1]; rearrange to (S, H, W, 3) for color lookup
    images_hwc = np.transpose(images_np, (0, 2, 3, 1))  # (S, H, W, 3)
    mask = conf_maps > conf_threshold
    pts   = world_points[mask]  # (N, 3)
    cols  = images_hwc[mask]    # (N, 3)
    valid = np.isfinite(pts).all(axis=1)
    pts, cols = pts[valid], cols[valid]
    print(f"  {len(pts):,} valid points after confidence filter")

    cloud = trimesh.points.PointCloud(pts, colors=(np.clip(cols, 0, 1) * 255).astype(np.uint8))
    cloud_path = args.output / "vggt_pointcloud.ply"
    cloud.export(cloud_path)

    print("Building GLB scene (point cloud + camera markers) …")
    # Convert world→cam extrinsics to cam→world for visualisation
    cam_to_world = np.zeros((len(extrinsics), 4, 4))
    for i, ext in enumerate(extrinsics):
        R, t = ext[:3, :3], ext[:3, 3]
        cam_to_world[i, :3, :3] = R.T
        cam_to_world[i, :3, 3]  = -R.T @ t
        cam_to_world[i, 3, 3]   = 1.0
    scene = trimesh.Scene()
    scene.add_geometry(cloud)
    for c2w in cam_to_world:
        marker = trimesh.creation.icosphere(radius=0.015)
        marker.apply_transform(c2w)
        marker.visual.vertex_colors = [255, 80, 80, 200]
        scene.add_geometry(marker)
    scene_path = args.output / "vggt_scene.glb"
    scene.export(scene_path)

    print("Saving camera poses …")
    focals = intrinsics[:, 0, 0]  # fx as focal proxy
    _, _, H_proc, W_proc = image_tensor.shape   # processed resolution (e.g. 518×518)

    # Save preprocessed input images so texture baking can use exact camera-space images
    inputs_dir = args.output / "vggt_inputs"
    inputs_dir.mkdir(exist_ok=True)
    import matplotlib.pyplot as _plt
    for _i, _img in enumerate(images_hwc):
        _plt.imsave(inputs_dir / f"frame_{_i:02d}.png", np.clip(_img, 0, 1))

    poses_path = args.output / "vggt_poses.npz"
    np.savez_compressed(
        poses_path,
        image_paths=np.array([str(p) for p in images]),
        camera_to_world=cam_to_world,
        focals=focals,
        intrinsics=intrinsics,        # full (N, 3, 3) K matrices in processed-image pixels
        image_hw=np.array([H_proc, W_proc]),  # resolution the K matrices refer to
    )

    print("Copying public artifacts …")
    run_dir = args.output.parent
    point_clouds_dir = run_dir / "outputs" / "point_clouds"
    meshes_dir       = run_dir / "outputs" / "meshes"
    point_clouds_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir.mkdir(parents=True, exist_ok=True)
    public_cloud_path = point_clouds_dir / cloud_path.name
    public_scene_path = meshes_dir / scene_path.name
    shutil.copy2(cloud_path, public_cloud_path)
    shutil.copy2(scene_path, public_scene_path)

    export_validation = {
        "point_cloud_copy_bytes":   public_cloud_path.stat().st_size,
        "scene_copy_bytes":         public_scene_path.stat().st_size,
        "point_cloud_copy_matches": public_cloud_path.stat().st_size == cloud_path.stat().st_size,
        "scene_copy_matches":       public_scene_path.stat().st_size == scene_path.stat().st_size,
    }
    if not all(v for k, v in export_validation.items() if k.endswith("matches")):
        raise RuntimeError(f"Public export copy validation failed: {export_validation}")

    report = {
        "method": "vggt",
        "device": device,
        "input_images": [str(p) for p in images],
        "point_count": int(len(pts)),
        "min_confidence_pct": args.min_confidence_pct,
        "confidence_threshold": float(conf_threshold),
        "point_cloud": str(cloud_path),
        "scene_glb": str(scene_path),
        "public_point_cloud": str(public_cloud_path),
        "public_scene": str(public_scene_path),
        "poses": str(poses_path),
        "per_view_diagnostics": str(diagnostics_dir),
        "export_validation": export_validation,
    }
    (args.output / "vggt_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
