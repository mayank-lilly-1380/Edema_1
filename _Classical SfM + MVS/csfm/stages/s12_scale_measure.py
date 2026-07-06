"""Stage 12 - Metric scale & measurement.

SfM/MVS reconstructions are only defined up to an unknown scale. This stage (a)
recovers the metric scale factor and (b) measures the foot.

Scale methods
-------------
manual             You supply the scale factor directly (units -> mm).
reference_distance Two reconstructed 3D points whose real distance you know
                   (e.g. ends of a ruler you picked in the cloud). Self-contained,
                   no marker needed.
aruco              Detect an ArUco marker of known side length in >= 2 images;
                   solvePnP gives each camera's position in the marker's metric
                   frame. Compare the metric camera baseline to the same cameras'
                   baseline in the reconstruction -> scale. Needs intrinsics K and
                   the reconstruction camera centres for those images.
charuco            Same idea with a ChArUco board (more robust corner detection).

After scaling, ``measure_foot`` reports length/width/height from a PCA-oriented
bounding box (length = longest axis), plus the raw axis-aligned extents.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from ..registry import Registry

SCALE = Registry("scale")


# --------------------------- marker detection ------------------------------
def _aruco_dict(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def detect_aruco_pose(image_bgr, K, dist_coeffs, marker_length_mm: float,
                      dictionary: str = "DICT_5X5_50"):
    """Return the camera centre (mm) in the marker frame, or None if not seen."""
    K = np.asarray(K, np.float64)
    dist = np.asarray(dist_coeffs, np.float64) if dist_coeffs is not None else np.zeros(5)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.aruco.ArucoDetector(_aruco_dict(dictionary), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None
    # Marker corner layout in its own metric frame (z=0 plane).
    h = marker_length_mm / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
    centres = []
    for c in corners:
        ok, rvec, tvec = cv2.solvePnP(obj, c[0].astype(np.float64), K, dist)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            centres.append((-R.T @ tvec).ravel())  # camera centre in marker frame
    return np.mean(centres, axis=0) if centres else None


def detect_charuco_pose(image_bgr, K, dist_coeffs, squares_x: int, squares_y: int,
                        square_length_mm: float, marker_length_mm: float,
                        dictionary: str = "DICT_5X5_100"):
    """Camera centre (mm) in a ChArUco board frame, or None if not detected."""
    K = np.asarray(K, np.float64)
    dist = np.asarray(dist_coeffs, np.float64) if dist_coeffs is not None else np.zeros(5)
    board = cv2.aruco.CharucoBoard((squares_x, squares_y), square_length_mm,
                                   marker_length_mm, _aruco_dict(dictionary))
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.aruco.CharucoDetector(board)
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    if ch_ids is None or len(ch_ids) < 4:
        return None
    obj_pts, img_pts = board.matchImagePoints(ch_corners, ch_ids)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return (-R.T @ tvec).ravel()


def _scale_from_baselines(metric_centres: dict, recon_centres: dict) -> float:
    """Median ratio of metric vs reconstruction camera-to-camera distances."""
    common = sorted(set(metric_centres) & set(recon_centres))
    if len(common) < 2:
        raise ValueError("Need the marker detected in >= 2 images that are also "
                         "registered in the reconstruction.")
    ratios = []
    for a, b in itertools.combinations(common, 2):
        m = np.linalg.norm(np.asarray(metric_centres[a]) - np.asarray(metric_centres[b]))
        r = np.linalg.norm(np.asarray(recon_centres[a]) - np.asarray(recon_centres[b]))
        if r > 1e-9:
            ratios.append(m / r)
    if not ratios:
        raise ValueError("Degenerate camera baselines; cannot estimate scale.")
    return float(np.median(ratios))


# ------------------------------ scale methods ------------------------------
@SCALE.register("manual")
def _manual(scale: float, **_) -> float:
    """Use a supplied scale factor (reconstruction units -> mm)."""
    return float(scale)


@SCALE.register("reference_distance")
def _reference_distance(point_a, point_b, known_distance_mm: float, **_) -> float:
    """Scale from two reconstructed points with a known real-world distance."""
    measured = float(np.linalg.norm(np.asarray(point_a) - np.asarray(point_b)))
    if measured <= 0:
        raise ValueError("Picked points coincide; pick two distinct points.")
    return known_distance_mm / measured


@SCALE.register("aruco")
def _aruco(images_by_name: dict, K, marker_length_mm: float, recon_centres: dict,
           dist_coeffs=None, dictionary: str = "DICT_5X5_50", **_) -> float:
    """Scale from an ArUco marker seen in >= 2 reconstructed images."""
    metric = {}
    for name, img in images_by_name.items():
        c = detect_aruco_pose(img, K, dist_coeffs, marker_length_mm, dictionary)
        if c is not None:
            metric[name] = c
    return _scale_from_baselines(metric, recon_centres)


@SCALE.register("charuco")
def _charuco(images_by_name: dict, K, recon_centres: dict, squares_x: int, squares_y: int,
             square_length_mm: float, marker_length_mm: float, dist_coeffs=None,
             dictionary: str = "DICT_5X5_100", **_) -> float:
    """Scale from a ChArUco board seen in >= 2 reconstructed images."""
    metric = {}
    for name, img in images_by_name.items():
        c = detect_charuco_pose(img, K, dist_coeffs, squares_x, squares_y,
                                square_length_mm, marker_length_mm, dictionary)
        if c is not None:
            metric[name] = c
    return _scale_from_baselines(metric, recon_centres)


def apply_scale(geometry, scale: float):
    """Scale an Open3D point cloud or mesh about its own centroid-free origin."""
    return geometry.scale(scale, center=(0.0, 0.0, 0.0))


# ------------------------------ measurement --------------------------------
def measure_foot(points: np.ndarray) -> dict:
    """PCA-oriented foot measurements (assumes ``points`` already in mm).

    length = extent along the 1st principal axis (heel->toe),
    width  = 2nd axis, height = 3rd axis. Also returns axis-aligned extents.
    """
    pts = np.asarray(points, np.float64)
    if pts.shape[0] < 3:
        raise ValueError("Need >= 3 points to measure.")
    centered = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vh.T
    pca_extent = projected.max(axis=0) - projected.min(axis=0)
    aa_extent = pts.max(axis=0) - pts.min(axis=0)
    return {
        "length_mm": float(pca_extent[0]),
        "width_mm": float(pca_extent[1]),
        "height_mm": float(pca_extent[2]),
        "axis_aligned_extent_mm": aa_extent.tolist(),
        "principal_axes": vh.tolist(),
    }


METHODS = SCALE.methods()


def run(method: str, **kwargs) -> float:
    """Estimate the metric scale factor with the chosen method."""
    return SCALE.run(method, **kwargs)
