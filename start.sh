#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
export UV_CACHE_DIR="$PROJECT_DIR/.cache/uv/cache"
export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.cache/uv/python"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HUGGINGFACE_ASSETS_CACHE="$HF_HOME/assets"
export TORCH_HOME="$PROJECT_DIR/.cache/torch"
export TORCH_EXTENSIONS_DIR="$TORCH_HOME/extensions"
export TRITON_CACHE_DIR="$PROJECT_DIR/.cache/triton"
export CUDA_CACHE_PATH="$PROJECT_DIR/.cache/nvidia/ComputeCache"
export GRADIO_TEMP_DIR="$PROJECT_DIR/.cache/gradio"
export PIP_CACHE_DIR="$PROJECT_DIR/.cache/pip"
export TMPDIR="$PROJECT_DIR/.cache/tmp"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache"

mkdir -p "$TMPDIR"

if [[ ! -x "$PYTHON" ]]; then
  echo "The virtual environment is missing. Run: bash setup.sh" >&2
  exit 1
fi

cd "$PROJECT_DIR"
if [[ $# -eq 0 ]]; then
  exec "$PYTHON" app.py
else
  IMAGE_PATH="$1"
  shift
  exec "$PYTHON" app.py --image "$IMAGE_PATH" "$@"
fi
