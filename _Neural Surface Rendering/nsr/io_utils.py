"""File and image helpers."""
from __future__ import annotations

import json
from pathlib import Path

import cv2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def image_files(directory: str | Path) -> list[Path]:
    return sorted(path for path in Path(directory).iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def write_json(path: str | Path, value: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


def read_bgr(path: str | Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image
