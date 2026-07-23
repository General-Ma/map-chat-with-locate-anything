@echo off
setlocal
cd /d "%~dp0"

set "UV_CACHE_DIR=%CD%\.cache\uv\cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\.cache\uv\python"
set "HF_HOME=%CD%\.cache\huggingface"
set "HF_HUB_CACHE=%HF_HOME%\hub"
set "HUGGINGFACE_HUB_CACHE=%HF_HUB_CACHE%"
set "HF_XET_CACHE=%HF_HOME%\xet"
set "HF_MODULES_CACHE=%HF_HOME%\modules"
set "HUGGINGFACE_ASSETS_CACHE=%HF_HOME%\assets"
set "TORCH_HOME=%CD%\.cache\torch"
set "TORCH_EXTENSIONS_DIR=%TORCH_HOME%\extensions"
set "TRITON_CACHE_DIR=%CD%\.cache\triton"
set "CUDA_CACHE_PATH=%CD%\.cache\nvidia\ComputeCache"
set "GRADIO_TEMP_DIR=%CD%\.cache\gradio"
set "PIP_CACHE_DIR=%CD%\.cache\pip"
set "TEMP=%CD%\.cache\tmp"
set "TMP=%TEMP%"
set "TMPDIR=%TEMP%"
set "XDG_CACHE_HOME=%CD%\.cache"

if not exist "%TEMP%" mkdir "%TEMP%"

if not exist ".venv\Scripts\python.exe" (
  echo The virtual environment is missing. Run setup.ps1 first:
  echo   powershell -ExecutionPolicy Bypass -File .\setup.ps1
  exit /b 1
)

if "%~1"=="" (
  ".venv\Scripts\python.exe" app.py
) else (
  ".venv\Scripts\python.exe" app.py --image "%~1" %2 %3 %4 %5 %6 %7 %8 %9
)
