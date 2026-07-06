"""Stage 5 - Feature matching.

Two orthogonal choices:

A) Matcher (how two images' descriptors are matched)
    bf_ratio   Brute-force kNN + Lowe ratio test. Exact, simple, good default.
    flann      FLANN approximate kNN + ratio test. Faster for large SIFT sets.
    mnn        Mutual nearest neighbour (cross-check). Strict, fewer/cleaner.
    lightglue  Learned matcher over deep features (SuperPoint/DISK/ALIKED).
               Best accuracy under hard viewpoint/illumination change.
               requires: torch, lightglue. (Use with deep features from Stage 4.)

B) Pair strategy (which image pairs to attempt)
    exhaustive  All N*(N-1)/2 pairs. Most robust; O(N^2). Best < ~150 images.
    sequential  Each frame vs. its temporal neighbours (window). Ideal for video.
    retrieval   Match only the top-k most similar pairs by global descriptor
                (here: colour/gradient histogram cosine). Scales to many images.

``match_pair`` returns matched index pairs + matched coordinates; ``match_set``
runs the chosen matcher over the pairs chosen by the strategy.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from ..registry import Registry
from .s04_features import FeatureSet

MATCHERS = Registry("matcher")
PAIR_STRATEGIES = Registry("pair_strategy")


@dataclass
class PairMatch:
    i: int
    j: int
    idx_i: np.ndarray   # (M,) indices into features[i]
    idx_j: np.ndarray   # (M,) indices into features[j]
    pts_i: np.ndarray   # (M, 2)
    pts_j: np.ndarray   # (M, 2)

    @property
    def num(self) -> int:
        return int(self.idx_i.shape[0])


def _norm_for(fs: FeatureSet) -> int:
    return cv2.NORM_HAMMING if fs.binary else cv2.NORM_L2


def _pack(fa, fb, ia, ib) -> PairMatch:
    return PairMatch(0, 0, np.asarray(ia), np.asarray(ib),
                     fa.keypoints_xy[ia], fb.keypoints_xy[ib])


# ------------------------------ matchers -----------------------------------
@MATCHERS.register("bf_ratio")
def _bf_ratio(fa: FeatureSet, fb: FeatureSet, ratio: float = 0.75, **_) -> PairMatch:
    """Brute-force kNN + Lowe ratio test."""
    if fa.num == 0 or fb.num == 0:
        return _pack(fa, fb, [], [])
    bf = cv2.BFMatcher(_norm_for(fa), crossCheck=False)
    knn = bf.knnMatch(fa.descriptors, fb.descriptors, k=2)
    ia, ib = [], []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            ia.append(pair[0].queryIdx); ib.append(pair[0].trainIdx)
    return _pack(fa, fb, ia, ib)


@MATCHERS.register("flann")
def _flann(fa: FeatureSet, fb: FeatureSet, ratio: float = 0.75, **_) -> PairMatch:
    """FLANN approximate kNN + ratio test (KD-tree for float, LSH for binary)."""
    if fa.num == 0 or fb.num == 0:
        return _pack(fa, fb, [], [])
    if fa.binary:
        index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
        da, db = fa.descriptors, fb.descriptors
    else:
        index_params = dict(algorithm=1, trees=5)
        da, db = fa.descriptors.astype(np.float32), fb.descriptors.astype(np.float32)
    flann = cv2.FlannBasedMatcher(index_params, dict(checks=50))
    knn = flann.knnMatch(da, db, k=2)
    ia, ib = [], []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            ia.append(pair[0].queryIdx); ib.append(pair[0].trainIdx)
    return _pack(fa, fb, ia, ib)


@MATCHERS.register("mnn")
def _mnn(fa: FeatureSet, fb: FeatureSet, **_) -> PairMatch:
    """Mutual nearest neighbour via brute-force cross-check."""
    if fa.num == 0 or fb.num == 0:
        return _pack(fa, fb, [], [])
    bf = cv2.BFMatcher(_norm_for(fa), crossCheck=True)
    matches = bf.match(fa.descriptors, fb.descriptors)
    ia = [m.queryIdx for m in matches]
    ib = [m.trainIdx for m in matches]
    return _pack(fa, fb, ia, ib)


@MATCHERS.register("lightglue", requires=("torch", "lightglue"))
def _lightglue(fa: FeatureSet, fb: FeatureSet, features: str = "superpoint", **_) -> PairMatch:
    """LightGlue learned matcher over deep features (needs Stage-4 deep extra)."""
    import torch  # type: ignore
    from lightglue import LightGlue  # type: ignore

    if "lightglue_feats" not in fa.extra or "lightglue_feats" not in fb.extra:
        raise ValueError(
            "lightglue matcher needs deep features. Run Stage 4 with method "
            "'superpoint'/'disk'/'aliked' so raw tensors are stored in FeatureSet.extra.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matcher = LightGlue(features=features).eval().to(device)
    fi = {k: v.to(device) for k, v in fa.extra["lightglue_feats"].items()}
    fj = {k: v.to(device) for k, v in fb.extra["lightglue_feats"].items()}
    with torch.no_grad():
        out = matcher({"image0": fi, "image1": fj})
    m = out["matches0"][0].cpu().numpy()  # index in fb for each kp in fa, or -1
    ia = np.where(m > -1)[0]
    ib = m[ia]
    return _pack(fa, fb, ia, ib)


# --------------------------- pair strategies -------------------------------
@PAIR_STRATEGIES.register("exhaustive")
def _exhaustive(n: int, **_) -> list[tuple[int, int]]:
    """All unordered pairs."""
    return list(itertools.combinations(range(n), 2))


@PAIR_STRATEGIES.register("sequential")
def _sequential(n: int, window: int = 5, loop: bool = False, **_) -> list[tuple[int, int]]:
    """Each frame vs. its next ``window`` neighbours (video order)."""
    pairs = [(i, j) for i in range(n) for j in range(i + 1, min(i + 1 + window, n))]
    if loop:
        pairs += [(i, (i + n - 1) % n) for i in range(n)]  # wrap-around for orbits
    return sorted(set(pairs))


@PAIR_STRATEGIES.register("retrieval")
def _retrieval(n: int, global_descriptors: np.ndarray, top_k: int = 10, **_):
    """Top-k pairs by cosine similarity of global image descriptors."""
    g = global_descriptors / (np.linalg.norm(global_descriptors, axis=1, keepdims=True) + 1e-9)
    sim = g @ g.T
    np.fill_diagonal(sim, -np.inf)
    pairs = set()
    for i in range(n):
        for j in np.argsort(-sim[i])[:top_k]:
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def global_descriptor(image_bgr: np.ndarray, bins: int = 8) -> np.ndarray:
    """Cheap global image descriptor (joint RGB histogram) for retrieval."""
    hist = cv2.calcHist([image_bgr], [0, 1, 2], None, [bins] * 3, [0, 256] * 3)
    return cv2.normalize(hist, hist).flatten()


# ------------------------------ drivers ------------------------------------
def match_pair(matcher: str, fa: FeatureSet, fb: FeatureSet, **kwargs) -> PairMatch:
    return MATCHERS.run(matcher, fa, fb, **kwargs)


def select_pairs(strategy: str, n: int, **kwargs) -> list[tuple[int, int]]:
    return PAIR_STRATEGIES.run(strategy, n, **kwargs)


def match_set(matcher: str, feature_sets: list[FeatureSet],
              strategy: str = "sequential", strategy_kwargs: dict | None = None,
              **matcher_kwargs) -> list[PairMatch]:
    """Match all pairs chosen by ``strategy`` using ``matcher``."""
    pairs = select_pairs(strategy, len(feature_sets), **(strategy_kwargs or {}))
    results = []
    for i, j in pairs:
        pm = match_pair(matcher, feature_sets[i], feature_sets[j], **matcher_kwargs)
        pm.i, pm.j = i, j
        results.append(pm)
    return results


def draw_pair(img_a, fa: FeatureSet, img_b, fb: FeatureSet, pm: PairMatch,
              inliers=None, max_draw: int = 80) -> np.ndarray:
    ka, kb = fa.cv_keypoints(), fb.cv_keypoints()
    matches = [cv2.DMatch(int(a), int(b), 0.0) for a, b in zip(pm.idx_i, pm.idx_j)]
    if inliers is not None:
        matches = [m for m, keep in zip(matches, inliers) if keep]
    matches = matches[:max_draw]
    return cv2.drawMatches(img_a, ka, img_b, kb, matches, None,
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


MATCHER_METHODS = MATCHERS.methods()
STRATEGY_METHODS = PAIR_STRATEGIES.methods()
