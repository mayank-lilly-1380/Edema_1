"""Stage 8 - Dense reconstruction (Multi-View Stereo).

Turn the sparse SfM model + posed images into a dense point cloud.

Methods
-------
colmap   COLMAP MVS: image_undistorter -> patch_match_stereo -> stereo_fusion.
         Patch-match stereo per image, then fuse depth maps. ``geom_consistency``
         filters depths by cross-view agreement (recommended). GPU strongly
         preferred (patch-match is slow / may need a CUDA build). requires: colmap.
openmvs  OpenMVS pipeline: COLMAP model -> InterfaceCOLMAP -> DensifyPointCloud.
         Often denser/cleaner than COLMAP fusion and CPU-capable. Continues into
         ReconstructMesh/TextureMesh in Stage 10. requires: colmap, openmvs.

Both write a fused dense ``.ply`` point cloud.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..capabilities import binary_path
from ..proc import run, run_colmap
from ..registry import Registry

MVS = Registry("mvs")


def _colmap_has_cuda(colmap: str) -> bool:
    """Whether this COLMAP binary was compiled with CUDA dense-stereo support."""
    result = subprocess.run([colmap, "-h"], text=True, capture_output=True, check=False)
    return "without CUDA" not in (result.stdout + result.stderr)


@MVS.register("colmap", requires=("colmap",))
def _colmap(image_dir, sparse_model, workspace, output_ply,
            max_image_size: int = 1600, geom_consistency: bool = True, **_) -> Path:
    """COLMAP patch-match stereo + fusion."""
    colmap = binary_path("colmap")
    if not _colmap_has_cuda(colmap):
        raise RuntimeError(
            "COLMAP dense MVS requires a CUDA-enabled COLMAP build. "
            "Run this method on the CUDA desktop, or use method='sparse_fallback' "
            "on this office machine for a coarse sparse-cloud preview."
        )
    workspace, output_ply = Path(workspace), Path(output_ply)
    workspace.mkdir(parents=True, exist_ok=True)
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    if output_ply.exists() and output_ply.stat().st_size > 0:
        return output_ply

    run_colmap([colmap, "image_undistorter",
                "--image_path", str(image_dir), "--input_path", str(sparse_model),
                "--output_path", str(workspace), "--output_type", "COLMAP",
                "--max_image_size", str(max_image_size)])
    run_colmap([colmap, "patch_match_stereo",
                "--workspace_path", str(workspace), "--workspace_format", "COLMAP",
                "--PatchMatchStereo.geom_consistency",
                "true" if geom_consistency else "false",
                "--PatchMatchStereo.max_image_size", str(max_image_size)])
    run_colmap([colmap, "stereo_fusion",
                "--workspace_path", str(workspace), "--workspace_format", "COLMAP",
                "--input_type", "geometric" if geom_consistency else "photometric",
                "--output_path", str(output_ply)])
    return output_ply


@MVS.register("sparse_fallback", requires=("colmap",))
def _sparse_fallback(image_dir, sparse_model, workspace, output_ply, **_) -> Path:
    """Export the SfM cloud when CUDA MVS is unavailable (coarse preview only).

    This intentionally does not claim to be dense reconstruction: it simply
    lets the cleanup and meshing stages be exercised on the sparse SfM points.
    Use ``colmap`` on a CUDA machine for a production-quality dense cloud.
    """
    del image_dir, workspace
    colmap = binary_path("colmap")
    output_ply = Path(output_ply)
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    if not output_ply.exists() or output_ply.stat().st_size == 0:
        run_colmap([colmap, "model_converter", "--input_path", str(sparse_model),
                    "--output_path", str(output_ply), "--output_type", "PLY"])
    return output_ply


@MVS.register("openmvs", requires=("colmap", "openmvs"))
def _openmvs(image_dir, sparse_model, workspace, output_ply,
             max_image_size: int = 1600, resolution_level: int = 1, **_) -> Path:
    """OpenMVS DensifyPointCloud (after exporting an undistorted COLMAP model)."""
    import os
    colmap = binary_path("colmap")
    workspace = Path(workspace)
    dense = workspace / "openmvs"
    dense.mkdir(parents=True, exist_ok=True)

    # 1) undistort into a COLMAP dense workspace
    run_colmap([colmap, "image_undistorter",
                "--image_path", str(image_dir), "--input_path", str(sparse_model),
                "--output_path", str(workspace), "--output_type", "COLMAP",
                "--max_image_size", str(max_image_size)])

    # 2) locate OpenMVS binaries (DensifyPointCloud sits next to InterfaceCOLMAP)
    densify = binary_path("openmvs")
    bin_dir = Path(densify).parent
    interface = bin_dir / ("InterfaceCOLMAP" + (".exe" if os.name == "nt" else ""))

    scene = dense / "scene.mvs"
    run([str(interface), "-i", str(workspace), "-o", str(scene),
         "--image-folder", str(workspace / "images")])
    run([str(densify), "-i", str(scene), "-o", str(dense / "scene_dense.mvs"),
         "--resolution-level", str(resolution_level)])

    produced = dense / "scene_dense.ply"
    output_ply = Path(output_ply)
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    if produced.exists():
        produced.replace(output_ply)
    return output_ply


METHODS = MVS.methods()


def run_mvs(method: str, image_dir, sparse_model, workspace, output_ply, **kwargs) -> Path:
    """Run dense MVS; returns the path to the fused dense point cloud (.ply)."""
    return MVS.run(method, image_dir, sparse_model, workspace, output_ply, **kwargs)
