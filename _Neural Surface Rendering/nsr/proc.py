"""Recorded subprocess execution for external model runners."""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path


def run_template(command: str, *, image_dir: Path, output_dir: Path, manifest: Path, extra: dict | None = None) -> list[str]:
    # The public command contract is shell-like for notebook readability, so
    # quote substitutions before shlex splits it. This matters for project/run
    # paths such as ``ALL BRANCHES/ Neural Surface Rendering``.
    values = {
        "image_dir": shlex.quote(str(image_dir)),
        "output_dir": shlex.quote(str(output_dir)),
        "manifest": shlex.quote(str(manifest)),
        **{key: shlex.quote(str(value)) for key, value in (extra or {}).items()},
    }
    try:
        rendered = command.format(**values)
    except KeyError as exc:
        raise ValueError(f"Unknown command placeholder {exc}. Allowed: image_dir, output_dir, manifest and supplied extra values.") from exc
    args = shlex.split(rendered)
    if not args:
        raise ValueError("Runner command is empty.")
    subprocess.run(args, check=True)
    return args
