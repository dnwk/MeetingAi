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

## Setup guide

This section combines required and optional setup into one flow.

### 1) Required components

- Windows 10 or 11 (64-bit)
- Python virtual environment
- Base dependencies from this repository
- ffmpeg available either on `PATH` or bundled with the project
- A local Whisper model cache (required because app transcription runs in local-only mode)

Install base dependencies:

```powershell
pip install -r requirements.txt
pip install -e .
```

Prepare ffmpeg (choose one):

- Install ffmpeg system-wide and ensure `ffmpeg` is on `PATH`.
- Place `ffmpeg.exe` in `bin/`.
- Place ffmpeg binaries in `ffmpeg/bin/`.

Pre-download a local Whisper model (one-time):

```powershell
python -c "from faster_whisper import WhisperModel; WhisperModel('small', local_files_only=False)"
```

### 2) Optional components

Ollama summaries (optional):

```powershell
ollama pull llama3.2:3b
```

Parakeet-TDT backend (optional):

```powershell
pip install -r requirements-parakeet.txt
pip install -e .
meetingai-download-parakeet --model nvidia/parakeet-tdt-0.6b-v2
```

Optional custom Parakeet cache location:

```powershell
meetingai-download-parakeet --model nvidia/parakeet-tdt-0.6b-v2 --cache-dir D:\model-cache\nemo
```

### 3) Optional GPU acceleration (recommended)

MeetingAi can run CPU-only, but GPU improves transcription speed significantly.

Install these components:

- NVIDIA GPU driver (verify with `nvidia-smi`)
- CUDA Toolkit 12.x
- cuDNN 8 runtime
- Microsoft Visual C++ Redistributable 2015-2022 (x64)

Keep this environment variable behavior:

- `MEETINGAI_WHISPER_DEVICE=auto` so faster-whisper uses CUDA when available and falls back to CPU only if CUDA runtime is unavailable.

Optional helper for torch CUDA wheel alignment:

```powershell
meetingai-enable-cuda --cuda-tag cu124
```

Dry run example:

```powershell
meetingai-enable-cuda --cuda-tag cu124 --dry-run
```

### 4) Verify GPU prerequisites

Run checks in the same terminal and Python environment you use to launch MeetingAi:

```powershell
python -c "import sys; print(sys.executable)"
nvidia-smi
where cudnn_ops_infer64_8.dll
python -c "import torch; print(torch.cuda.is_available())"
python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cuda', compute_type='float16'); print('faster-whisper CUDA OK')"
```

Expected results:

- `nvidia-smi` shows GPU and driver details
- `where cudnn_ops_infer64_8.dll` returns at least one path
- `torch.cuda.is_available()` returns `True`
- probe prints `faster-whisper CUDA OK`

If you see `Could not locate cudnn_ops_infer64_8.dll`:

1. Install cuDNN 8 (not cuDNN 9) for your CUDA version.
2. Add cuDNN `bin` to `PATH` (or copy cuDNN files into CUDA Toolkit folders).
3. Ensure CUDA Toolkit `bin` is on `PATH`.
4. Restart terminal and rerun verification commands.

Example for current PowerShell session:

```powershell
$env:Path = "C:\path\to\cudnn\bin;" + $env:Path
$env:Path = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin;" + $env:Path
```

### 5) Run the app

```powershell
python -m meetingai.main
```

Tray settings to configure:

- For Whisper: set `Transcription engine` to `faster_whisper`
- For Parakeet: set `Transcription engine` to `parakeet_tdt`
- Pick a model that is already available locally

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
