"""Foreground preparation for learned reconstruction.

GrabCut is a local, prompt-box baseline. It is deliberately inspectable: always
review the mask contact sheet before using its composites as model input.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..io_utils import image_files


def grabcut_masks(image_dir: str | Path, mask_dir: str | Path, *, box: tuple[float, float, float, float], iterations: int = 5, max_side: int = 1024) -> Path:
    """Create one foreground mask per image from a normalized rectangle prompt."""
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1): raise ValueError("box must be normalized left, top, right, bottom")
    mask_dir = Path(mask_dir); mask_dir.mkdir(parents=True, exist_ok=True)
    for old in mask_dir.glob("*.png"): old.unlink()
    for index, path in enumerate(image_files(image_dir)):
        image = cv2.imread(str(path)); h, w = image.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        small = cv2.resize(image, (round(w * scale), round(h * scale))) if scale < 1 else image
        sh, sw = small.shape[:2]
        rect = (round(left*sw), round(top*sh), round((right-left)*sw), round((bottom-top)*sh))
        labels = np.zeros((sh, sw), np.uint8); bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, labels, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
        mask = np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if scale < 1: mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(mask_dir / f"frame_{index:06d}.png"), mask)
    return mask_dir


def composite(image_dir: str | Path, mask_dir: str | Path, output_dir: str | Path, *, background: int = 127) -> Path:
    """Apply masks over a neutral background, preserving foreground RGB pixels."""
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    for old in image_files(output_dir): old.unlink()
    images, masks = image_files(image_dir), sorted(Path(mask_dir).glob("*.png"))
    if len(images) != len(masks): raise ValueError("Image/mask counts differ")
    for index, (image_path, mask_path) in enumerate(zip(images, masks)):
        image, mask = cv2.imread(str(image_path)), cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        out = np.full_like(image, background); out[mask > 0] = image[mask > 0]
        cv2.imwrite(str(output_dir / f"frame_{index:06d}.jpg"), out)
    return output_dir
