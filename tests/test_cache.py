from pathlib import Path
import os

from locate_chat.cache import CACHE_DIR, PROJECT_DIR, configure_project_cache


def test_all_configured_cache_paths_are_inside_project(monkeypatch):
    variables = [
        "UV_CACHE_DIR",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_XET_CACHE",
        "HF_MODULES_CACHE",
        "TORCH_HOME",
        "CUDA_CACHE_PATH",
        "GRADIO_TEMP_DIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "XDG_CACHE_HOME",
    ]
    for variable in variables:
        monkeypatch.setenv(variable, "C:\\should-not-be-used")

    assert configure_project_cache() == CACHE_DIR
    for variable in variables:
        value = Path(os.environ[variable]).resolve()
        assert value == PROJECT_DIR or PROJECT_DIR in value.parents

