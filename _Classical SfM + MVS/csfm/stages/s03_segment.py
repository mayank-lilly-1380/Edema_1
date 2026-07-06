"""Stage 3 - Segmentation / masking.

Produce a binary mask of the foot (foreground) per frame so the background and
floor do not dominate the reconstruction. Masks can be fed to COLMAP
(``--ImageReader.mask_path``) or used to null out background pixels.

Methods
-------
none        No masking (mask = all ones). Use when the scene is already clean.
threshold   White/near-uniform background removal + largest connected component.
            Fast OpenCV baseline; great for tabletop captures on a light surface.
grabcut     OpenCV GrabCut initialised from a centre rectangle. Iterative
            graph-cut, better edges than threshold, still no ML weights.
rembg       U^2-Net background removal (rembg). General-purpose, robust to busy
            backgrounds. requires: rembg.
sam         Segment Anything (point/box-prompted). Highest quality, heaviest.
            requires: torch, segment_anything (+ a checkpoint).
"""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import Registry

SEGMENT = Registry("segment")


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


@SEGMENT.register("none")
def _none(image_bgr: np.ndarray, **_) -> np.ndarray:
    """All-foreground mask (no segmentation)."""
    h, w = image_bgr.shape[:2]
    return np.full((h, w), 255, np.uint8)


@SEGMENT.register("threshold")
def _threshold(image_bgr: np.ndarray, white_thresh: int = 245, **_) -> np.ndarray:
    """Remove a light/near-white background, keep the largest blob."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    non_white = (np.any(rgb < white_thresh, axis=2).astype(np.uint8)) * 255
    kernel = np.ones((5, 5), np.uint8)
    non_white = cv2.morphologyEx(non_white, cv2.MORPH_OPEN, kernel)
    non_white = cv2.morphologyEx(non_white, cv2.MORPH_CLOSE, kernel)
    if int((non_white > 0).sum()) < 100:
        return non_white
    return _largest_component(non_white)


@SEGMENT.register("grabcut")
def _grabcut(image_bgr: np.ndarray, margin: float = 0.1, iters: int = 5, **_) -> np.ndarray:
    """GrabCut seeded from a centred rectangle (object roughly centre-frame)."""
    h, w = image_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * margin), int(h * margin),
            int(w * (1 - 2 * margin)), int(h * (1 - 2 * margin)))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return _largest_component(fg)


@SEGMENT.register("rembg", requires=("rembg",))
def _rembg(image_bgr: np.ndarray, **_) -> np.ndarray:
    """U^2-Net background removal via the rembg package."""
    from rembg import remove  # type: ignore
    rgba = remove(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    alpha = np.asarray(rgba)[:, :, 3]
    return _largest_component((alpha > 127).astype(np.uint8) * 255)


@SEGMENT.register("sam", requires=("torch", "segment_anything"))
def _sam(image_bgr: np.ndarray, checkpoint: str, model_type: str = "vit_b",
         point=None, box=None, **_) -> np.ndarray:
    """Segment Anything, prompted with a centre point (default) or a box.

    Pass ``checkpoint=/path/to/sam_vit_b.pth``. ``point`` is (x, y); ``box`` is
    (x0, y0, x1, y1). Without either, prompts with the image centre.
    """
    import torch  # type: ignore
    from segment_anything import SamPredictor, sam_model_registry  # type: ignore

    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to("cuda" if torch.cuda.is_available() else "cpu")
    predictor = SamPredictor(sam)
    predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    h, w = image_bgr.shape[:2]
    if box is not None:
        masks, scores, _ = predictor.predict(box=np.array(box), multimask_output=False)
    else:
        pt = np.array([point if point is not None else [w // 2, h // 2]])
        masks, scores, _ = predictor.predict(
            point_coords=pt, point_labels=np.array([1]), multimask_output=True)
        masks = masks[np.argmax(scores)][None]
    return (masks[0].astype(np.uint8)) * 255


def apply_mask(image_bgr: np.ndarray, mask: np.ndarray, background: int = 0) -> np.ndarray:
    """Null out background pixels (keep masked foreground)."""
    out = image_bgr.copy()
    out[mask == 0] = background
    return out


METHODS = SEGMENT.methods()


def run(method: str, image_bgr, **kwargs) -> np.ndarray:
    """Return a uint8 {0,255} foreground mask for ``image_bgr``."""
    return SEGMENT.run(method, image_bgr, **kwargs)
