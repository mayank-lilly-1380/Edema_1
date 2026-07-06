"""Stage 6 - Two-view geometry (verification & diagnostics).

Robustly fit a two-view model to a pair's matches, returning inliers. This both
(a) teaches the geometry behind SfM and (b) lets you sanity-check a pair before
trusting it. COLMAP/GLOMAP redo this internally during SfM, so this stage is
diagnostic for the classical path - but the inlier ratio is a great pair-quality
signal and the essential-matrix path recovers relative pose for two-view demos.

Methods
-------
fundamental  Fundamental matrix via RANSAC (uncalibrated). Needs >= 8 matches.
essential    Essential matrix via RANSAC (needs camera intrinsics K). Also
             recovers relative rotation/translation via cheirality check.
homography   Homography via RANSAC. High inlier ratio => the pair is dominated by
             a plane (degenerate for SfM / pure rotation) - a useful warning.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..registry import Registry
from .s05_match import PairMatch

TWOVIEW = Registry("twoview")


@dataclass
class TwoViewResult:
    method: str
    matrix: np.ndarray | None       # F (3x3), E (3x3), or H (3x3)
    inliers: np.ndarray             # (M,) bool over the input matches
    R: np.ndarray | None = None     # relative rotation (essential only)
    t: np.ndarray | None = None     # relative translation (essential only)

    @property
    def num_inliers(self) -> int:
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self) -> float:
        return float(self.inliers.mean()) if self.inliers.size else 0.0


@TWOVIEW.register("fundamental")
def _fundamental(pm: PairMatch, ransac_px: float = 1.5, conf: float = 0.999, **_):
    """Fundamental matrix (uncalibrated) via RANSAC."""
    if pm.num < 8:
        return TwoViewResult("fundamental", None, np.zeros(pm.num, bool))
    F, mask = cv2.findFundamentalMat(pm.pts_i, pm.pts_j, cv2.FM_RANSAC, ransac_px, conf)
    inliers = (mask.ravel().astype(bool) if mask is not None else np.zeros(pm.num, bool))
    return TwoViewResult("fundamental", F, inliers)


@TWOVIEW.register("essential")
def _essential(pm: PairMatch, K: np.ndarray, ransac_px: float = 1.0,
               conf: float = 0.999, recover_pose: bool = True, **_):
    """Essential matrix via RANSAC (calibrated); optionally recover R, t."""
    if pm.num < 5:
        return TwoViewResult("essential", None, np.zeros(pm.num, bool))
    K = np.asarray(K, np.float64)
    E, mask = cv2.findEssentialMat(pm.pts_i, pm.pts_j, K, cv2.RANSAC, conf, ransac_px)
    inliers = (mask.ravel().astype(bool) if mask is not None else np.zeros(pm.num, bool))
    R = t = None
    if recover_pose and E is not None and inliers.any():
        _, R, t, _ = cv2.recoverPose(E, pm.pts_i, pm.pts_j, K, mask=mask)
    return TwoViewResult("essential", E, inliers, R, t)


@TWOVIEW.register("homography")
def _homography(pm: PairMatch, ransac_px: float = 3.0, conf: float = 0.999, **_):
    """Homography via RANSAC (planar / pure-rotation degeneracy check)."""
    if pm.num < 4:
        return TwoViewResult("homography", None, np.zeros(pm.num, bool))
    H, mask = cv2.findHomography(pm.pts_i, pm.pts_j, cv2.RANSAC, ransac_px, confidence=conf)
    inliers = (mask.ravel().astype(bool) if mask is not None else np.zeros(pm.num, bool))
    return TwoViewResult("homography", H, inliers)


def intrinsics_from_image(width: int, height: int, focal_px: float | None = None):
    """A reasonable pinhole K when EXIF is unknown: f ~= 1.2 * max(w, h)."""
    f = focal_px if focal_px is not None else 1.2 * max(width, height)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


METHODS = TWOVIEW.methods()


def run(method: str, pm: PairMatch, **kwargs) -> TwoViewResult:
    """Fit the chosen two-view model and return inliers."""
    return TWOVIEW.run(method, pm, **kwargs)
