# LocateAnything Image Chat

Chat with NVIDIA LocateAnything about one image and see returned boxes or points
drawn over it.

## Run

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1   # first time only
.\start.bat "D:\images\survey-area.png"
```

Linux:

```bash
bash setup.sh                                           # first time only
bash start.sh /path/to/survey-area.png
```

Leave off the image path to start with an upload screen. The app opens at
<http://127.0.0.1:7860>. A folder path selects its first image/PDF; a PDF uses
its first page.

## What it does

- Keeps the selected image and conversation available for follow-up questions.
- Answers general visual questions.
- Draws LocateAnything bounding boxes and points on the image.
- Runs locally with CUDA when available and falls back to CPU.
- Downloads and caches `nvidia/LocateAnything-3B` on the first question.

Useful prompts:

- `Describe the visible land cover.`
- `Locate all buildings.`
- `Locate every vehicle.`
- `Point to the largest man-made structure.`

## Requirements

- [`uv`](https://docs.astral.sh/uv/)
- All generated data stays here: dependencies in `.venv` and model/tool caches
  in `.cache`. The model weights are stored under `.cache/huggingface`.
- An NVIDIA GPU is strongly recommended. The default 768 px setting is intended
  to fit 12 GB cards; lower it if GPU memory runs out.
- Windows or Linux. Linux is the model's officially supported platform; Windows
  uses the same PyTorch CUDA/SDPA path and can use WSL2 as a fallback.

The model is primarily for grounding/detection and is licensed by NVIDIA for
non-commercial research use. It cannot recover map coordinates that are not
visible in the image.

## Options

Run `python app.py --help` inside the virtual environment. Common options are:

```text
--image IMAGE
--device auto|cuda|cpu
--host 127.0.0.1
--port 7860
--model nvidia/LocateAnything-3B
```

Optional environment variables: `HF_TOKEN`, `LOCATEANYTHING_MODEL`, and
`LOCATEANYTHING_DEVICE`.

Run tests with:

```text
Windows: .venv\Scripts\python -m pytest
Linux:   .venv/bin/python -m pytest
```
