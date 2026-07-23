"""Keep every runtime cache inside the project directory."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_DIR / ".cache"


def configure_project_cache() -> Path:
    """Force libraries used by the app to write caches under ``.cache``."""

    paths = {
        "UV_CACHE_DIR": CACHE_DIR / "uv" / "cache",
        "UV_PYTHON_INSTALL_DIR": CACHE_DIR / "uv" / "python",
        "PIP_CACHE_DIR": CACHE_DIR / "pip",
        "HF_HOME": CACHE_DIR / "huggingface",
        "HF_HUB_CACHE": CACHE_DIR / "huggingface" / "hub",
        "HUGGINGFACE_HUB_CACHE": CACHE_DIR / "huggingface" / "hub",
        "HF_XET_CACHE": CACHE_DIR / "huggingface" / "xet",
        "HF_MODULES_CACHE": CACHE_DIR / "huggingface" / "modules",
        "HUGGINGFACE_ASSETS_CACHE": CACHE_DIR / "huggingface" / "assets",
        "TORCH_HOME": CACHE_DIR / "torch",
        "TORCH_EXTENSIONS_DIR": CACHE_DIR / "torch" / "extensions",
        "TRITON_CACHE_DIR": CACHE_DIR / "triton",
        "CUDA_CACHE_PATH": CACHE_DIR / "nvidia" / "ComputeCache",
        "GRADIO_TEMP_DIR": CACHE_DIR / "gradio",
        "MPLCONFIGDIR": CACHE_DIR / "matplotlib",
        "NUMBA_CACHE_DIR": CACHE_DIR / "numba",
        "TEMP": CACHE_DIR / "tmp",
        "TMP": CACHE_DIR / "tmp",
        "TMPDIR": CACHE_DIR / "tmp",
        "XDG_CACHE_HOME": CACHE_DIR,
    }
    for name, path in paths.items():
        os.environ[name] = str(path)
        path.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR

