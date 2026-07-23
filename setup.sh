#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"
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

if ! command -v uv >/dev/null 2>&1; then
  echo "uv was not found. Install it from https://docs.astral.sh/uv/ and retry." >&2
  exit 1
fi

mkdir -p "$TMPDIR"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Creating .venv with Python 3.11 ..."
  uv venv --python 3.11 "$VENV_DIR"
fi

echo "Installing dependencies ..."
uv pip install --python "$VENV_PYTHON" \
  torch==2.13.0+cu130 torchvision==0.28.0+cu130 \
  --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "$VENV_PYTHON" -r "$PROJECT_DIR/requirements.txt"

"$VENV_PYTHON" -c "import torch, transformers, gradio; print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()} | Transformers {transformers.__version__} | Gradio {gradio.__version__}')"
echo "Ready. Run: bash start.sh [optional-image-path]"
