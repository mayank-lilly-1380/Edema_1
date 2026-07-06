"""Optional learned-model dependency detection with actionable install hints."""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path


class MissingDependencyError(RuntimeError):
    pass


INSTALL_HINTS = {
    "torch": "Install PyTorch for your CUDA/MPS platform: https://pytorch.org/get-started/locally/",
    "dust3r": "Clone/install NAVER DUSt3R: https://github.com/naver/dust3r",
    "mast3r": "Clone/install NAVER MASt3R: https://github.com/naver/mast3r",
    "vggt": "Clone/install Facebook Research VGGT: https://github.com/facebookresearch/vggt",
    "nerfstudio": "Install Nerfstudio: `pip install nerfstudio` (see https://docs.nerf.studio/).",
    "neus": "Install a NeuS implementation and pass its training/export command to the adapter.",
}


@lru_cache(maxsize=None)
def have(capability: str) -> bool:
    project_root = Path(__file__).resolve().parent.parent
    local_repos = {
        "dust3r": project_root / "third_party" / "mast3r" / "dust3r" / "dust3r",
        "mast3r": project_root / "third_party" / "mast3r" / "mast3r",
    }
    if capability in local_repos and local_repos[capability].is_dir():
        return True
    module = {"neus": "neus"}.get(capability, capability)
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def require(*capabilities: str) -> None:
    missing = [name for name in capabilities if not have(name)]
    if missing:
        hints = "\n".join(f"  - {name}: {INSTALL_HINTS[name]}" for name in missing)
        raise MissingDependencyError(f"Missing required dependencies: {', '.join(missing)}\n{hints}")


def report() -> dict[str, bool]:
    return {name: have(name) for name in sorted(INSTALL_HINTS)}


def refresh() -> None:
    """Forget cached checks after packages or local model repos are installed."""
    have.cache_clear()
