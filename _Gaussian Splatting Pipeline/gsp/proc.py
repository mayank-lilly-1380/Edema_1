"""Subprocess helpers with command recording."""
from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def require_executable(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"Missing executable '{name}'. Install the required tool, then rerun this stage."
        )
    return path


def run(args: list[str], *, cwd: Path | None = None, record_to: Path | None = None) -> None:
    if not args:
        raise ValueError("Command is empty.")
    subprocess.run(args, cwd=cwd, check=True)
    if record_to is not None:
        record_to.parent.mkdir(parents=True, exist_ok=True)
        record_to.write_text(
            json.dumps(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "cwd": str(cwd) if cwd else None,
                    "command": args,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
