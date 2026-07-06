"""Stage 2: lightweight image quality scoring and selection."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import shutil
from pathlib import Path

from ..io_utils import read_bgr

METHODS = ["laplacian", "tenengrad", "combined"]


def _sharpness(gray: np.ndarray, method: str) -> float:
    if method == "laplacian": return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if method == "tenengrad":
        x, y = cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        return float(np.mean(x * x + y * y))
    if method == "combined": return (_sharpness(gray, "laplacian") + _sharpness(gray, "tenengrad")) / 2
    raise KeyError(f"Unknown quality method '{method}'. Choose {METHODS}")


def score_frames(frames: pd.DataFrame, method: str = "laplacian") -> pd.DataFrame:
    rows = []
    for row in frames.itertuples():
        bgr = read_bgr(row.path); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        rows.append({**row._asdict(), "sharpness": _sharpness(gray, method), "brightness": float(gray.mean())})
    return pd.DataFrame(rows)


def select(scored: pd.DataFrame, sharpness_percentile: float = 25, brightness_range: tuple[float, float] = (25, 235)) -> pd.DataFrame:
    result = scored.copy()
    cutoff = float(np.percentile(result.sharpness, sharpness_percentile))
    lo, hi = brightness_range
    result["keep"] = (result.sharpness >= cutoff) & result.brightness.between(lo, hi)
    result.attrs["min_sharpness"] = cutoff
    return result


def materialize_selection(selected: pd.DataFrame, output_dir: str | Path) -> pd.DataFrame:
    """Copy the rows marked ``keep`` into a clean directory for model input."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.iterdir():
        if path.is_file(): path.unlink()
    rows = []
    for new_index, row in enumerate(selected[selected.keep].itertuples()):
        source = Path(row.path)
        target = output_dir / f"frame_{new_index:06d}{source.suffix.lower()}"
        shutil.copy2(source, target)
        rows.append({"index": new_index, "path": str(target), "source_path": str(source)})
    if not rows:
        raise ValueError("Quality selection kept no frames; relax the thresholds.")
    return pd.DataFrame(rows)
