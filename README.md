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
