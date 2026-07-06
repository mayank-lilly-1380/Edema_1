"""Subprocess helpers for external reconstruction binaries (COLMAP/GLOMAP/OpenMVS).

Adapted from the photo_basic ``colmap_utils`` runner: captures output, raises a
readable error on failure, and resolves Qt plugin paths so COLMAP's GUI-linked
binaries run headless.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def colmap_env(executable: str | Path | None = None) -> dict[str, str]:
    """Environment with QT_QPA_PLATFORM_PLUGIN_PATH set so COLMAP runs headless."""
    env = os.environ.copy()
    if env.get("QT_QPA_PLATFORM_PLUGIN_PATH"):
        return env
    candidates: list[Path] = []
    if executable is not None:
        prefix = Path(executable).resolve().parent.parent
        candidates += [prefix / "plugins" / "platforms",
                       prefix / "lib" / "qt6" / "plugins" / "platforms",
                       prefix / "lib" / "qt" / "plugins" / "platforms"]
    py = Path(sys.prefix).resolve()
    candidates += [py / "plugins" / "platforms", py / "lib" / "qt6" / "plugins" / "platforms"]
    names = ["libqcocoa.dylib", "qwindows.dll", "libqxcb.so"]
    for cand in candidates:
        if cand.is_dir() and any((cand / n).exists() for n in names):
            env["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(cand)
            env.setdefault("QT_PLUGIN_PATH", str(cand.parent))
            break
    return env


def run(command: list[str], env: dict[str, str] | None = None,
        cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    """Run a command, raising RuntimeError with stdout/stderr on non-zero exit."""
    command = [str(c) for c in command]
    done = subprocess.run(command, env=env, cwd=cwd, text=True, capture_output=True)
    if done.returncode != 0:
        parts = [f"Command failed (exit {done.returncode}):", " ".join(command)]
        if done.stdout:
            parts += ["", "stdout:", done.stdout.strip()[-4000:]]
        if done.stderr:
            parts += ["", "stderr:", done.stderr.strip()[-4000:]]
        raise RuntimeError("\n".join(parts))
    return done


def run_colmap(command: list[str]) -> subprocess.CompletedProcess:
    return run(command, env=colmap_env(command[0]))
