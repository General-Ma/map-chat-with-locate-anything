[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ProjectDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$CacheDir = Join-Path $ProjectDir ".cache"
$env:UV_CACHE_DIR = Join-Path $CacheDir "uv\cache"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $CacheDir "uv\python"
$env:HF_HOME = Join-Path $CacheDir "huggingface"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:HUGGINGFACE_HUB_CACHE = $env:HF_HUB_CACHE
$env:HF_XET_CACHE = Join-Path $env:HF_HOME "xet"
$env:HF_MODULES_CACHE = Join-Path $env:HF_HOME "modules"
$env:HUGGINGFACE_ASSETS_CACHE = Join-Path $env:HF_HOME "assets"
$env:TORCH_HOME = Join-Path $CacheDir "torch"
$env:TORCH_EXTENSIONS_DIR = Join-Path $env:TORCH_HOME "extensions"
$env:TRITON_CACHE_DIR = Join-Path $CacheDir "triton"
$env:CUDA_CACHE_PATH = Join-Path $CacheDir "nvidia\ComputeCache"
$env:GRADIO_TEMP_DIR = Join-Path $CacheDir "gradio"
$env:PIP_CACHE_DIR = Join-Path $CacheDir "pip"
$env:TEMP = Join-Path $CacheDir "tmp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:XDG_CACHE_HOME = $CacheDir
$Uv = Get-Command uv -ErrorAction SilentlyContinue

if (-not $Uv) {
    throw "uv was not found. Install it from https://docs.astral.sh/uv/ and retry."
}

New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating .venv with Python 3.11 ..." -ForegroundColor Cyan
    & $Uv.Source venv --python 3.11 $VenvDir
}

Write-Host "Installing dependencies ..." -ForegroundColor Cyan
& $Uv.Source pip install --python $VenvPython torch==2.13.0+cu130 torchvision==0.28.0+cu130 --index-url https://download.pytorch.org/whl/cu130
& $Uv.Source pip install --python $VenvPython -r (Join-Path $ProjectDir "requirements.txt")

Write-Host "Checking the environment ..." -ForegroundColor Cyan
& $VenvPython -c "import torch, transformers, gradio; print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()} | Transformers {transformers.__version__} | Gradio {gradio.__version__}')"

Write-Host ""
Write-Host "Ready. Run .\start.bat, optionally followed by an image path." -ForegroundColor Green
