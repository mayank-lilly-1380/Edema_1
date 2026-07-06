"""Capability detection for optional tools and Python packages.

Many pipeline options depend on external binaries (COLMAP, GLOMAP, OpenMVS,
ffmpeg) or heavy Python packages (torch, kornia, pycolmap, rembg, ...). Rather
than importing them at module import time and crashing, every stage method that
needs one declares it via ``requires=(...)`` on the registry, and we check
availability here. A missing dependency raises a clear, actionable error with an
install hint instead of an obscure ImportError or FileNotFoundError.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path


class MissingDependencyError(RuntimeError):
    """Raised when a stage method needs a tool/package that is not installed."""


# ---------------------------------------------------------------------------
# Install hints shown when a capability is missing.
# ---------------------------------------------------------------------------
INSTALL_HINTS: dict[str, str] = {
    # binaries
    "colmap": "Install COLMAP: `brew install colmap` (macOS) / `apt install colmap` "
    "(Linux) / download a CUDA build (Windows). Or set COLMAP_PATH=/path/to/colmap.",
    "glomap": "Install GLOMAP: `brew install glomap` or build from "
    "https://github.com/colmap/glomap . Or set GLOMAP_PATH=/path/to/glomap.",
    "openmvs": "Install OpenMVS (DensifyPointCloud / ReconstructMesh / TextureMesh) "
    "from https://github.com/cdcseacave/openMVS . Add its bin dir to PATH or set OPENMVS_BIN.",
    "ffmpeg": "Install ffmpeg: `brew install ffmpeg` (macOS) / `apt install ffmpeg` (Linux).",
    # python packages
    "torch": "pip install torch torchvision  (needed for deep features/matchers).",
    "kornia": "pip install kornia  (DISK / ALIKED / LightGlue feature back-ends).",
    "lightglue": "pip install lightglue  (or `pip install "
    "git+https://github.com/cvg/LightGlue`).",
    "pycolmap": "pip install pycolmap  (Python bindings for COLMAP SfM/MVS).",
    "rembg": "pip install rembg onnxruntime  (U^2-Net background removal).",
    "segment_anything": "pip install segment-anything and download a SAM checkpoint, "
    "or `pip install ultralytics` for SAM2.",
    "trimesh": "pip install trimesh  (mesh IO / repair helpers).",
    "pymeshlab": "pip install pymeshlab  (screened Poisson, decimation, hole filling).",
}

# Map a binary capability name -> the env var that can override its location.
_BINARY_ENV: dict[str, str] = {
    "colmap": "COLMAP_PATH",
    "glomap": "GLOMAP_PATH",
    "ffmpeg": "FFMPEG_PATH",
}


def _runnable_here(path: Path) -> bool:
    """A Windows .exe / .bat resolved on macOS/Linux is *found* but not runnable."""
    if path.suffix.lower() in {".exe", ".bat", ".cmd"} and sys.platform != "win32":
        return False
    return True


@lru_cache(maxsize=None)
def binary_path(name: str) -> str | None:
    """Resolve an external binary, honouring an override env var, then PATH,
    then a project-local ``tools/<name>/bin`` directory. Returns None if not
    found *and runnable on this OS* (a bundled Windows .exe on macOS is ignored).
    """
    env_var = _BINARY_ENV.get(name)
    if env_var and os.environ.get(env_var):
        candidate = Path(os.environ[env_var])
        if candidate.exists() and _runnable_here(candidate):
            return str(candidate)

    # OpenMVS ships several binaries; treat OPENMVS_BIN as a directory.
    if name == "openmvs":
        bin_dir = os.environ.get("OPENMVS_BIN")
        if bin_dir and (Path(bin_dir) / "DensifyPointCloud").exists():
            return str(Path(bin_dir) / "DensifyPointCloud")
        found = shutil.which("DensifyPointCloud")
        return found

    found = shutil.which(name)
    if found and _runnable_here(Path(found)):
        return found

    # Conda installs command-line tools beside the interpreter, but a Jupyter
    # server launched outside that environment may not inherit its ``bin``
    # directory in PATH.  Looking beside ``sys.executable`` keeps notebooks
    # using their selected kernel self-contained.
    python_env_exe = Path(sys.executable).resolve().parent / name
    if python_env_exe.exists() and _runnable_here(python_env_exe):
        return str(python_env_exe)

    # Project-local tools/<name>/bin/<name>(.exe)
    project_root = Path(__file__).resolve().parent.parent
    for exe in (name, f"{name}.exe", f"{name.upper()}.bat"):
        candidate = project_root / "tools" / name / "bin" / exe
        if candidate.exists() and _runnable_here(candidate):
            return str(candidate)
    return None


@lru_cache(maxsize=None)
def python_module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


# Which capability names are external binaries vs. python modules.
_BINARIES = {"colmap", "glomap", "openmvs", "ffmpeg"}


def have(capability: str) -> bool:
    """True if a capability (binary or python module) is available on this machine."""
    if capability in _BINARIES:
        return binary_path(capability) is not None
    return python_module_available(capability)


def require(*capabilities: str) -> None:
    """Raise MissingDependencyError listing every missing capability + hint."""
    missing = [c for c in capabilities if not have(c)]
    if not missing:
        return
    lines = [f"Missing required dependenc{'y' if len(missing) == 1 else 'ies'}: "
             f"{', '.join(missing)}"]
    for cap in missing:
        lines.append(f"  - {cap}: {INSTALL_HINTS.get(cap, 'no install hint available.')}")
    raise MissingDependencyError("\n".join(lines))


def report() -> dict[str, bool]:
    """Snapshot of every known capability -> available? Handy as a notebook cell."""
    names = _BINARIES | set(INSTALL_HINTS)
    return {name: have(name) for name in sorted(names)}
