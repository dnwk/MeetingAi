# MeetingAi

MeetingAi is a Windows tray application that automatically records microphone and speaker audio when meeting apps are active, transcribes speech locally, and generates local AI summaries.

## Current implementation status

This repository contains the first implementation baseline:

- Tray app with Start/Stop/Enable/Disable controls.
- Lightweight settings UI from tray menu.
- Config persistence with JSON file.
- Trigger monitor based on Windows Core Audio capture sessions (microphone usage).
- Dual audio capture (mic plus speaker loopback) using `soundcard`.
- Local transcription via `faster-whisper` or `Parakeet-TDT`.
- Local summarization via an `Ollama` server.

## Quick start

1. Create and activate a Python virtual environment.
2. Install dependencies:

```powershell
pip install -r requirements.txt
pip install -e .
```

Ollama summary backend setup:

1. Install Ollama and start the service.
2. Pull your model, for example:

```powershell
ollama pull llama3.2:3b
```

3. Run the app:

```powershell
python -m meetingai.main
```

Bundled ffmpeg (optional):

- If ffmpeg binaries are present in `bin/` (for example `bin/ffmpeg.exe`), MeetingAi auto-adds that folder to `PATH` at startup.
- It also checks `ffmpeg/bin/` and `ffmpeg/` as fallback bundled locations.

## Optimal runtime requirements

MeetingAi can run in CPU-only mode, but best transcription performance is achieved when GPU acceleration is available.

Core requirements:

- Windows 10 or 11 (64-bit)
- Python virtual environment with project dependencies installed
- ffmpeg available (system install or bundled in project)
- For summaries: Ollama service running locally

GPU requirements for best transcription speed:

- NVIDIA GPU with a recent driver (`nvidia-smi` must work)
- CUDA Toolkit 12.x installed
- cuDNN 8 runtime installed (required DLL: `cudnn_ops_infer64_8.dll`)
- Microsoft Visual C++ Redistributable 2015-2022 (x64)

Important compatibility note:

- The DLL error `Could not locate cudnn_ops_infer64_8.dll` means CUDA was requested but cuDNN 8 runtime DLLs were not found in process library paths.
- cuDNN 9 does not provide `cudnn_ops_infer64_8.dll`; if that DLL is required, install cuDNN 8 matching your CUDA major version.

Recommended environment variable:

- Keep `MEETINGAI_WHISPER_DEVICE=auto` so faster-whisper uses CUDA when available and falls back safely to CPU only when CUDA runtime is unavailable.

## Verify GPU prerequisites

Run these checks in the same terminal and Python environment used to launch MeetingAi:

```powershell
python -c "import sys; print(sys.executable)"
nvidia-smi
where cudnn_ops_infer64_8.dll
python -c "import torch; print(torch.cuda.is_available())"
python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cuda', compute_type='float16'); print('faster-whisper CUDA OK')"
```

Expected outcomes:

- `nvidia-smi` prints GPU and driver info
- `where cudnn_ops_infer64_8.dll` returns at least one path
- `torch.cuda.is_available()` prints `True`
- the faster-whisper probe prints `faster-whisper CUDA OK`

If the cuDNN DLL is missing:

1. Install cuDNN 8 for your CUDA version.
2. Add the cuDNN `bin` directory to `PATH` (or copy cuDNN files into your CUDA Toolkit folders).
3. Ensure CUDA Toolkit `bin` is also on `PATH`.
4. Restart terminal, then rerun the checks above.

Example for current PowerShell session:

```powershell
$env:Path = "C:\path\to\cudnn\bin;" + $env:Path
$env:Path = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin;" + $env:Path
```

## Install transcription backends

MeetingAi supports two local transcription backends. You can install one or both.

Whisper setup (local-only):

1. Install Whisper dependencies (already included in base requirements):

```powershell
pip install -r requirements.txt
```

2. Pre-download a Whisper model to local cache (one-time setup):

```powershell
python -c "from faster_whisper import WhisperModel; WhisperModel('small', local_files_only=False)"
```

3. Open tray `Settings` and set:
	- `Transcription engine` = `faster_whisper`
	- `Transcription model` to a locally available model

Parakeet-TDT setup (optional):

1. Install NeMo ASR dependency:

```powershell
pip install -r requirements-parakeet.txt
pip install -e .
```

Optional CUDA check and torch switch helper:

```powershell
meetingai-enable-cuda --cuda-tag cu124
```

Dry run example:

```powershell
meetingai-enable-cuda --cuda-tag cu124 --dry-run
```

2. Pre-download model during setup (so first run is faster):

```powershell
meetingai-download-parakeet --model nvidia/parakeet-tdt-0.6b-v2
```

Optional custom cache location:

```powershell
meetingai-download-parakeet --model nvidia/parakeet-tdt-0.6b-v2 --cache-dir D:\model-cache\nemo
```

3. Open tray `Settings` and set:
	- `Transcription engine` = `parakeet_tdt`
	- `Transcription model` = `nvidia/parakeet-tdt-0.6b-v2` (or another available Parakeet model)

## Configuration file

The app writes config to:

- `%APPDATA%/MeetingAi/config.json`

Update the following keys to enable AI features:

- `transcription.model_name`
- `transcription.live_caption_engine` (optional override for live captions; if empty, uses `transcription.engine`)
- `transcription.live_caption_model_name` (optional override for live captions; if empty, uses `transcription.model_name`)
- `transcription.engine` (`faster_whisper` or `parakeet_tdt`)
- `summary.enabled` (`true` to generate summaries, `false` to skip)
- `summary.engine` (`ollama`)
- `summary.ollama_endpoint` (for `ollama`, default `http://localhost:11434`)
- `summary.ollama_model` (for `ollama`, for example `llama3.2:3b`)
- `trigger.mode` (`selected_apps`, `any_mic`, or `manual_only`)
- `trigger.selected_apps` (used when `selected_apps` mode is active)
- `naming.template`

## Notes

- This is a baseline implementation for iterative hardening.
- Auto-triggering requires `pycaw` and `comtypes` from `requirements.txt`.
