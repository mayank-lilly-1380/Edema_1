"""Stage 1: ingest a photo directory or extract evenly-spaced video frames."""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import pandas as pd

from ..io_utils import image_files
from ..registry import Registry

METHODS = Registry("frame extraction")


def _clean_images(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in image_files(output_dir): path.unlink()


@METHODS.register("image_dir")
def _image_dir(*, image_dir: str | Path, output_dir: str | Path, copy: bool = True) -> pd.DataFrame:
    output_dir = Path(output_dir); _clean_images(output_dir)
    sources = image_files(image_dir)
    if not sources: raise ValueError(f"No images found in {image_dir}")
    rows = []
    for index, source in enumerate(sources):
        target = output_dir / f"frame_{index:06d}{source.suffix.lower()}"
        if copy: shutil.copy2(source, target)
        else: target.symlink_to(source.resolve())
        rows.append({"index": index, "path": str(target)})
    return pd.DataFrame(rows)


@METHODS.register("opencv_every_n")
def _opencv_every_n(*, video_path: str | Path, output_dir: str | Path, every_n_frames: int = 12, max_frames: int = 300) -> pd.DataFrame:
    if every_n_frames < 1: raise ValueError("every_n_frames must be >= 1")
    output_dir = Path(output_dir); _clean_images(output_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise ValueError(f"Cannot open video: {video_path}")
    rows, frame_index, saved = [], 0, 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok: break
        if frame_index % every_n_frames == 0:
            target = output_dir / f"frame_{frame_index:06d}.jpg"
            cv2.imwrite(str(target), frame)
            rows.append({"index": frame_index, "path": str(target)})
            saved += 1
        frame_index += 1
    cap.release()
    if not rows: raise ValueError("No frames were extracted.")
    return pd.DataFrame(rows)


def run(method: str, **kwargs) -> pd.DataFrame:
    return METHODS.run(method, **kwargs)
