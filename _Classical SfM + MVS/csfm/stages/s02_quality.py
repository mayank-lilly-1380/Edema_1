"""Stage 2 - Frame quality filtering.

Score each extracted frame for sharpness / exposure / redundancy, then flag a
``keep`` subset. Blurry, badly-exposed, or near-duplicate frames hurt SfM, so
removing them improves both speed and pose accuracy.

Sharpness scoring methods
-------------------------
laplacian   Variance of the Laplacian (classic, fast). Higher = sharper.
tenengrad   Mean squared Sobel gradient magnitude. More robust to noise.
fft         High-frequency energy ratio from the 2D FFT. Resolution-independent.
combined    Rank-normalised average of the three above.

``select`` then applies thresholds on sharpness + brightness + frame-to-frame
difference (to drop near-duplicates).
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from ..io_utils import read_bgr
from ..registry import Registry

SHARPNESS = Registry("sharpness")


def _gray(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


@SHARPNESS.register("laplacian")
def _laplacian(image_bgr: np.ndarray) -> float:
    """Variance of the Laplacian."""
    return float(cv2.Laplacian(_gray(image_bgr), cv2.CV_64F).var())


@SHARPNESS.register("tenengrad")
def _tenengrad(image_bgr: np.ndarray) -> float:
    """Mean squared Sobel gradient magnitude."""
    g = _gray(image_bgr)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


@SHARPNESS.register("fft")
def _fft(image_bgr: np.ndarray, hp_fraction: float = 0.25) -> float:
    """Fraction of spectral energy in high frequencies (resolution-independent)."""
    g = _gray(image_bgr).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(g))
    mag = np.abs(f)
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    ry, rx = int(h * hp_fraction / 2), int(w * hp_fraction / 2)
    total = float(mag.sum()) + 1e-9
    low = float(mag[cy - ry:cy + ry, cx - rx:cx + rx].sum())
    return (total - low) / total * 1000.0  # scaled for readability


@SHARPNESS.register("combined")
def _combined(image_bgr: np.ndarray) -> float:
    """Average of the three sharpness scores (each computed independently)."""
    return (_laplacian(image_bgr) + _tenengrad(image_bgr) + _fft(image_bgr)) / 3.0


METHODS = SHARPNESS.methods()


def score_frames(frame_table: pd.DataFrame, method: str = "laplacian") -> pd.DataFrame:
    """Add ``sharpness`` (chosen method), ``mean_brightness`` and ``dup_delta``
    columns to a frame table that has a ``path`` column."""
    out = frame_table.copy()
    sharp, bright, dup = [], [], []
    prev_small = None
    for path in out["path"]:
        img = read_bgr(path)
        sharp.append(SHARPNESS.run(method, img))
        gray = _gray(img)
        bright.append(float(gray.mean()))
        small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        dup.append(float(np.mean(cv2.absdiff(small, prev_small)))
                   if prev_small is not None else np.nan)
        prev_small = small
    out["sharpness"] = sharp
    out["mean_brightness"] = bright
    out["dup_delta"] = dup
    return out


def select(frame_table: pd.DataFrame, min_sharpness: float | None = None,
           min_dup_delta: float = 3.0, brightness_range=(25.0, 235.0),
           sharpness_percentile: float = 25.0) -> pd.DataFrame:
    """Flag frames that are sharp, well-exposed and not near-duplicates.

    If ``min_sharpness`` is None, it is set to the ``sharpness_percentile`` of the
    observed scores (adaptive, since absolute sharpness varies by camera/scene).
    """
    if frame_table.empty or "sharpness" not in frame_table:
        raise ValueError("Call score_frames(...) before select(...).")
    out = frame_table.copy()
    if min_sharpness is None:
        min_sharpness = float(np.percentile(out["sharpness"], sharpness_percentile))
    lo, hi = brightness_range
    dup = out["dup_delta"].fillna(min_dup_delta + 1.0)
    out["keep"] = (
        (out["sharpness"] >= min_sharpness)
        & (dup >= min_dup_delta)
        & (out["mean_brightness"].between(lo, hi))
    )
    out.attrs["min_sharpness"] = min_sharpness
    return out


def run(method: str, image_bgr) -> float:
    """Score a single image with the chosen sharpness method."""
    return SHARPNESS.run(method, image_bgr)
