"""Stage 4 - Feature detection & description.

Detect keypoints and compute descriptors per image. Two families:

Classical (OpenCV, CPU, no weights)
    sift    Scale-invariant, float128 descriptors. Strong general default.
    orb     Binary (Hamming), very fast, rotation-aware. Good for speed.
    akaze   Nonlinear scale space, binary MLDB descriptors. Robust on texture.
    brisk   Binary, fast, scale+rotation invariant.

Deep (learned, need torch; via the lightglue extractors)
    superpoint  CNN keypoints+descriptors. Excellent under viewpoint/illum change.
    disk        Dense keypoints, very high recall. requires: torch, lightglue.
    aliked      Lightweight, accurate; pairs well with LightGlue matcher.

All methods return a :class:`FeatureSet` with a common shape so downstream
matching (Stage 5) can treat them uniformly.

NOTE on SfM: when Stage 7 runs COLMAP/GLOMAP, those tools extract their own SIFT
features internally. This stage is for (a) the teaching/diagnostic path and the
custom-matcher path, and (b) importing custom features into a COLMAP database
(see ``s07_sfm.import_features``). Classical SIFT here mirrors COLMAP's default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..registry import Registry

FEATURES = Registry("features")


@dataclass
class FeatureSet:
    keypoints_xy: np.ndarray          # (N, 2) float32, pixel coords (x, y)
    descriptors: np.ndarray           # (N, D) float32 or uint8 (binary)
    scores: np.ndarray                # (N,) detector response / confidence
    image_size: tuple[int, int]       # (width, height)
    method: str
    binary: bool = False              # True for ORB/AKAZE/BRISK (Hamming distance)
    extra: dict = field(default_factory=dict)  # raw deep tensors for LightGlue, etc.

    @property
    def num(self) -> int:
        return int(self.keypoints_xy.shape[0])

    def cv_keypoints(self) -> list:
        return [cv2.KeyPoint(float(x), float(y), 5.0) for x, y in self.keypoints_xy]


def _gray(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def _from_cv(kps, desc, image_bgr, method, binary) -> FeatureSet:
    h, w = image_bgr.shape[:2]
    if not kps:
        d = 0 if desc is None else desc.shape[1]
        return FeatureSet(np.empty((0, 2), np.float32),
                          np.empty((0, d), np.uint8 if binary else np.float32),
                          np.empty((0,), np.float32), (w, h), method, binary)
    xy = np.array([kp.pt for kp in kps], np.float32)
    scores = np.array([kp.response for kp in kps], np.float32)
    return FeatureSet(xy, desc, scores, (w, h), method, binary)


# --------------------------- classical -------------------------------------
@FEATURES.register("sift")
def _sift(image_bgr, max_features: int = 4000, **_) -> FeatureSet:
    """OpenCV SIFT (float descriptors, L2 distance)."""
    sift = cv2.SIFT_create(nfeatures=max_features)
    kps, desc = sift.detectAndCompute(_gray(image_bgr), None)
    return _from_cv(kps, desc, image_bgr, "sift", binary=False)


@FEATURES.register("orb")
def _orb(image_bgr, max_features: int = 4000, **_) -> FeatureSet:
    """OpenCV ORB (binary descriptors, Hamming distance)."""
    orb = cv2.ORB_create(nfeatures=max_features)
    kps, desc = orb.detectAndCompute(_gray(image_bgr), None)
    return _from_cv(kps, desc, image_bgr, "orb", binary=True)


@FEATURES.register("akaze")
def _akaze(image_bgr, threshold: float = 0.001, **_) -> FeatureSet:
    """OpenCV AKAZE (binary MLDB descriptors, Hamming distance)."""
    akaze = cv2.AKAZE_create(threshold=threshold)
    kps, desc = akaze.detectAndCompute(_gray(image_bgr), None)
    return _from_cv(kps, desc, image_bgr, "akaze", binary=True)


@FEATURES.register("brisk")
def _brisk(image_bgr, threshold: int = 30, **_) -> FeatureSet:
    """OpenCV BRISK (binary descriptors, Hamming distance)."""
    brisk = cv2.BRISK_create(thresh=threshold)
    kps, desc = brisk.detectAndCompute(_gray(image_bgr), None)
    return _from_cv(kps, desc, image_bgr, "brisk", binary=True)


# ----------------------------- deep ----------------------------------------
def _deep_extract(extractor_name, image_bgr, max_features, method) -> FeatureSet:
    import torch  # type: ignore
    from lightglue import ALIKED, DISK, SuperPoint  # type: ignore

    classes = {"superpoint": SuperPoint, "disk": DISK, "aliked": ALIKED}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = classes[extractor_name](max_num_keypoints=max_features).eval().to(device)

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        feats = extractor.extract(tensor)  # dict of (1, ...) tensors
    kpts = feats["keypoints"][0].cpu().numpy().astype(np.float32)
    desc = feats["descriptors"][0].cpu().numpy().astype(np.float32)
    scores = feats.get("keypoint_scores", [None])[0]
    scores = (scores.cpu().numpy().astype(np.float32)
              if scores is not None else np.ones(len(kpts), np.float32))
    h, w = image_bgr.shape[:2]
    # keep raw tensors so Stage 5 LightGlue can consume them directly
    extra = {"lightglue_feats": {k: v.cpu() for k, v in feats.items()}}
    return FeatureSet(kpts, desc, scores, (w, h), method, binary=False, extra=extra)


@FEATURES.register("superpoint", requires=("torch", "lightglue"))
def _superpoint(image_bgr, max_features: int = 2048, **_) -> FeatureSet:
    """SuperPoint CNN detector+descriptor (via lightglue)."""
    return _deep_extract("superpoint", image_bgr, max_features, "superpoint")


@FEATURES.register("disk", requires=("torch", "lightglue"))
def _disk(image_bgr, max_features: int = 2048, **_) -> FeatureSet:
    """DISK dense learned features (via lightglue)."""
    return _deep_extract("disk", image_bgr, max_features, "disk")


@FEATURES.register("aliked", requires=("torch", "lightglue"))
def _aliked(image_bgr, max_features: int = 2048, **_) -> FeatureSet:
    """ALIKED lightweight learned features (via lightglue)."""
    return _deep_extract("aliked", image_bgr, max_features, "aliked")


def draw(image_bgr, fs: FeatureSet, max_draw: int = 500) -> np.ndarray:
    kps = fs.cv_keypoints()
    if fs.num > max_draw:
        order = np.argsort(-fs.scores)[:max_draw]
        kps = [kps[i] for i in order]
    return cv2.drawKeypoints(image_bgr, kps, None,
                             flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


METHODS = FEATURES.methods()


def run(method: str, image_bgr, **kwargs) -> FeatureSet:
    """Detect+describe features in ``image_bgr`` with the chosen method."""
    return FEATURES.run(method, image_bgr, **kwargs)
