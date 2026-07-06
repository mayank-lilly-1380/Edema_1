"""Stage 7 - Sparse reconstruction (Structure from Motion).

Recover camera intrinsics + poses and a sparse 3D point cloud from the images.
Each method writes a COLMAP-format sparse model (``cameras/images/points3D``) so
Stage 8 (MVS) can consume any of them uniformly.

Methods
-------
colmap_cli  COLMAP incremental mapper via the ``colmap`` binary: feature_extractor
            -> matcher -> mapper. The classical, battle-tested default.
            requires: colmap.
pycolmap    Same incremental SfM through the pycolmap Python API (no subprocess;
            easier to script / introspect). requires: pycolmap.
glomap      GLOMAP global SfM (uses COLMAP's database for features/matches, then
            solves all poses globally). Much faster on large unordered sets and
            often more robust to drift. requires: colmap (features) + glomap.

Matching for colmap_cli/glomap is selected via ``match_method``:
    'exhaustive' | 'sequential' | 'spatial' | 'vocab_tree'  (COLMAP matchers).

``import_features`` lets you push custom Stage-4 deep features into the COLMAP
database before matching (advanced; lets SuperPoint/DISK drive COLMAP SfM).
"""

from __future__ import annotations

from pathlib import Path

from ..capabilities import binary_path
from ..proc import run_colmap
from ..registry import Registry

SFM = Registry("sfm")

_COLMAP_MATCHERS = {
    "exhaustive": "exhaustive_matcher",
    "sequential": "sequential_matcher",
    "spatial": "spatial_matcher",
    "vocab_tree": "vocab_tree_matcher",
}


def _extract_and_match(colmap, database, image_dir, camera_model, single_camera,
                       match_method, use_gpu):
    run_colmap([colmap, "feature_extractor",
                "--database_path", database, "--image_path", image_dir,
                "--ImageReader.camera_model", camera_model,
                "--ImageReader.single_camera", "1" if single_camera else "0",
                "--SiftExtraction.use_gpu", "1" if use_gpu else "0"])
    matcher = _COLMAP_MATCHERS.get(match_method, "exhaustive_matcher")
    run_colmap([colmap, matcher, "--database_path", database,
                "--SiftMatching.use_gpu", "1" if use_gpu else "0"])


@SFM.register("colmap_cli", requires=("colmap",))
def _colmap_cli(image_dir, workspace, camera_model: str = "SIMPLE_RADIAL",
                single_camera: bool = True, match_method: str = "exhaustive",
                use_gpu: bool = True, min_model_size: int = 3, **_) -> Path:
    """COLMAP incremental SfM via the colmap binary."""
    colmap = binary_path("colmap")
    workspace = Path(workspace)
    sparse = workspace / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    database = workspace / "database.db"
    _extract_and_match(colmap, str(database), str(image_dir), camera_model,
                       single_camera, match_method, use_gpu)
    run_colmap([colmap, "mapper",
                "--database_path", str(database), "--image_path", str(image_dir),
                "--output_path", str(sparse),
                "--Mapper.min_model_size", str(min_model_size)])
    return _best_model(sparse)


@SFM.register("glomap", requires=("colmap", "glomap"))
def _glomap(image_dir, workspace, camera_model: str = "SIMPLE_RADIAL",
            single_camera: bool = True, match_method: str = "exhaustive",
            use_gpu: bool = True, **_) -> Path:
    """GLOMAP global SfM (COLMAP database for features/matches)."""
    colmap = binary_path("colmap")
    glomap = binary_path("glomap")
    workspace = Path(workspace)
    sparse = workspace / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    database = workspace / "database.db"
    _extract_and_match(colmap, str(database), str(image_dir), camera_model,
                       single_camera, match_method, use_gpu)
    from ..proc import run
    run([glomap, "mapper", "--database_path", str(database),
         "--image_path", str(image_dir), "--output_path", str(sparse)])
    return _best_model(sparse)


@SFM.register("pycolmap", requires=("pycolmap",))
def _pycolmap(image_dir, workspace, camera_model: str = "SIMPLE_RADIAL",
              single_camera: bool = True, match_method: str = "exhaustive", **_) -> Path:
    """COLMAP incremental SfM through the pycolmap Python API."""
    import pycolmap  # type: ignore
    workspace = Path(workspace)
    sparse = workspace / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    database = workspace / "database.db"
    image_dir = Path(image_dir)

    opts = pycolmap.SiftExtractionOptions()
    pycolmap.extract_features(database, image_dir, camera_model=camera_model,
                              sift_options=opts)
    if match_method == "sequential":
        pycolmap.match_sequential(database)
    elif match_method == "spatial":
        pycolmap.match_spatial(database)
    else:
        pycolmap.match_exhaustive(database)
    maps = pycolmap.incremental_mapping(database, image_dir, sparse)
    if not maps:
        raise RuntimeError("pycolmap produced no reconstruction.")
    best = max(maps.values(), key=lambda r: r.num_points3D())
    out = sparse / "0"
    out.mkdir(parents=True, exist_ok=True)
    best.write(out)
    return out


def import_features(database_path, feature_sets, image_names) -> None:
    """Push custom Stage-4 features into a COLMAP database (advanced path).

    Lets learned features (SuperPoint/DISK/ALIKED) drive COLMAP/GLOMAP SfM.
    Requires pycolmap for database access.
    """
    import pycolmap  # type: ignore
    db = pycolmap.Database(str(database_path))
    for name, fs in zip(image_names, feature_sets):
        image_id = db.image_id_from_name(name)
        db.write_keypoints(image_id, fs.keypoints_xy)
        db.write_descriptors(image_id, fs.descriptors)
    db.close()


def _best_model(sparse_dir: Path) -> Path:
    """COLMAP/GLOMAP write models into sparse/0, sparse/1, ... Pick the largest."""
    sparse_dir = Path(sparse_dir)
    models = [p for p in sparse_dir.iterdir() if p.is_dir()] if sparse_dir.is_dir() else []
    if not models:
        raise RuntimeError(f"No sparse model produced in {sparse_dir}")

    def size(model: Path) -> int:
        f = model / "points3D.bin"
        return f.stat().st_size if f.exists() else 0

    return max(models, key=size)


def model_to_ply(model_dir, output_ply) -> Path:
    """Export a sparse model's points to PLY via the colmap binary."""
    colmap = binary_path("colmap")
    if colmap is None:
        raise RuntimeError("colmap binary needed to export model to PLY.")
    output_ply = Path(output_ply)
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    run_colmap([colmap, "model_converter", "--input_path", str(model_dir),
                "--output_path", str(output_ply), "--output_type", "PLY"])
    return output_ply


METHODS = SFM.methods()


def run(method: str, image_dir, workspace, **kwargs) -> Path:
    """Run SfM; returns the path to the chosen sparse model directory."""
    return SFM.run(method, image_dir, workspace, **kwargs)
