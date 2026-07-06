"""Stage 1 - Frame extraction.

Turn an input video (or an existing image folder) into a set of candidate frames
on disk. Options differ mainly in *which* frames they keep.

Methods
-------
ffmpeg          Fixed frame-rate extraction via the ffmpeg binary (robust decode,
                handles many codecs). requires: ffmpeg.
opencv_every_n  Decode with OpenCV and keep every Nth frame. No external binary.
blur_adaptive   Decode with OpenCV; within each window of frames keep only the
                sharpest one (Laplacian variance). Best for handheld video where
                sharpness varies a lot frame to frame.
image_dir       Pass-through: copy/link an existing folder of photos. Use this
                when you captured stills instead of video.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..capabilities import binary_path
from ..config import ensure_dir
from ..registry import Registry

FRAMES = Registry("frames")


def _laplacian_var(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@FRAMES.register("ffmpeg", requires=("ffmpeg",))
def _ffmpeg(video_path, output_dir, fps: float = 3.0, jpeg_quality: int = 2, **_):
    """Extract at a fixed frame rate using the ffmpeg binary."""
    output_dir = ensure_dir(output_dir)
    exe = binary_path("ffmpeg")
    out_pattern = str(Path(output_dir) / "frame_%06d.jpg")
    subprocess.run(
        [exe, "-y", "-i", str(video_path), "-vf", f"fps={fps}",
         "-qscale:v", str(jpeg_quality), out_pattern],
        check=True, capture_output=True, text=True,
    )
    paths = sorted(Path(output_dir).glob("frame_*.jpg"))
    return pd.DataFrame({"index": range(len(paths)),
                         "path": [str(p) for p in paths]})


@FRAMES.register("opencv_every_n")
def _opencv_every_n(video_path, output_dir, every_n_frames: int = 15,
                    max_frames: int | None = 300, jpeg_quality: int = 95, **_):
    """Keep every Nth frame, decoding with OpenCV (no external binary)."""
    output_dir = ensure_dir(output_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, frame_idx, written = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % every_n_frames == 0:
            out = Path(output_dir) / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            rows.append({"index": frame_idx, "time_s": frame_idx / fps,
                         "path": str(out), "blur_laplacian_var": _laplacian_var(frame)})
            written += 1
            if max_frames is not None and written >= max_frames:
                break
        frame_idx += 1
    cap.release()
    return pd.DataFrame(rows)


@FRAMES.register("blur_adaptive")
def _blur_adaptive(video_path, output_dir, window: int = 15,
                   max_frames: int | None = 300, jpeg_quality: int = 95, **_):
    """Keep the single sharpest frame inside each non-overlapping window."""
    output_dir = ensure_dir(output_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, frame_idx, written = [], 0, 0
    best = None  # (score, idx, frame)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        score = _laplacian_var(frame)
        if best is None or score > best[0]:
            best = (score, frame_idx, frame.copy())
        if (frame_idx + 1) % window == 0 and best is not None:
            out = Path(output_dir) / f"frame_{best[1]:06d}.jpg"
            cv2.imwrite(str(out), best[2], [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            rows.append({"index": best[1], "time_s": best[1] / fps,
                         "path": str(out), "blur_laplacian_var": best[0]})
            written += 1
            best = None
            if max_frames is not None and written >= max_frames:
                break
        frame_idx += 1
    cap.release()
    return pd.DataFrame(rows)


@FRAMES.register("image_dir")
def _image_dir(image_dir, output_dir, copy: bool = True, **_):
    """Use an existing folder of stills. Copies (or symlinks) them into the run."""
    from ..io_utils import list_images
    output_dir = ensure_dir(output_dir)
    srcs = list_images(image_dir)
    if not srcs:
        raise FileNotFoundError(f"No images found in {image_dir}")
    rows = []
    for i, src in enumerate(srcs):
        dst = Path(output_dir) / f"frame_{i:06d}{src.suffix.lower()}"
        if copy:
            shutil.copy2(src, dst)
        else:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src.resolve())
        rows.append({"index": i, "path": str(dst), "source": str(src)})
    return pd.DataFrame(rows)


METHODS = FRAMES.methods()


def run(method: str, *args, **kwargs):
    """Dispatch to a frame-extraction method. ``video_path``/``image_dir`` and
    ``output_dir`` are passed positionally or by keyword depending on the method."""
    return FRAMES.run(method, *args, **kwargs)
