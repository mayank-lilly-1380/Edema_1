"""Ingest a photo directory or extract frames from a phone video."""
from __future__ import annotations

import shutil
from pathlib import Path

from ..io_utils import IMAGE_EXTS, VIDEO_EXTS, image_files, write_json
from ..proc import require_executable, run


def ingest(
    input_path: Path,
    frames_dir: Path,
    *,
    fps: float = 1.0,
    overwrite: bool = False,
    backend: str = "auto",
) -> list[Path]:
    input_path = input_path.expanduser().resolve()
    frames_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for frame in image_files(frames_dir):
            frame.unlink()

    if input_path.is_dir():
        copied: list[Path] = []
        for idx, src in enumerate(sorted(input_path.iterdir())):
            if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
                continue
            dst = frames_dir / f"frame_{idx:05d}{src.suffix.lower()}"
            shutil.copy2(src, dst)
            copied.append(dst)
        if not copied:
            raise RuntimeError(f"No image files found in {input_path}.")
        write_json(frames_dir.parent / "reports" / "frames.json", {"source": str(input_path), "count": len(copied)})
        return copied

    if input_path.is_file() and input_path.suffix.lower() in VIDEO_EXTS:
        if backend not in {"auto", "ffmpeg", "opencv"}:
            raise ValueError("backend must be one of: auto, ffmpeg, opencv")
        if backend in {"auto", "ffmpeg"}:
            try:
                require_executable("ffmpeg")
            except RuntimeError:
                if backend == "ffmpeg":
                    raise
            else:
                pattern = frames_dir / "frame_%05d.jpg"
                run(
                    [
                        "ffmpeg",
                        "-y" if overwrite else "-n",
                        "-i",
                        str(input_path),
                        "-vf",
                        f"fps={fps}",
                        "-q:v",
                        "2",
                        str(pattern),
                    ],
                    record_to=frames_dir.parent / "reports" / "ffmpeg_frames_command.json",
                )
                frames = image_files(frames_dir)
                if not frames:
                    raise RuntimeError("ffmpeg completed but no frames were produced.")
                write_json(
                    frames_dir.parent / "reports" / "frames.json",
                    {"source": str(input_path), "fps": fps, "backend": "ffmpeg", "count": len(frames)},
                )
                return frames

        frames = _extract_with_opencv(input_path, frames_dir, fps=fps)
        write_json(
            frames_dir.parent / "reports" / "frames.json",
            {"source": str(input_path), "fps": fps, "backend": "opencv", "count": len(frames)},
        )
        return frames

    raise RuntimeError(f"Input must be an image directory or video file: {input_path}")


def _extract_with_opencv(video_path: Path, frames_dir: Path, *, fps: float) -> list[Path]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Video input needs either ffmpeg on PATH or opencv-python installed.") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    step = max(int(round(source_fps / fps)), 1)
    written: list[Path] = []
    frame_idx = 0
    out_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            out = frames_dir / f"frame_{out_idx:05d}.jpg"
            if not cv2.imwrite(str(out), frame):
                raise RuntimeError(f"OpenCV could not write frame: {out}")
            written.append(out)
            out_idx += 1
        frame_idx += 1
    cap.release()

    if not written:
        raise RuntimeError("OpenCV completed but no frames were produced.")
    return written
