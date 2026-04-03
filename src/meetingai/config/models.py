from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class TriggerConfig:
    mode: str = "selected_apps"
    selected_apps: list[str] = field(default_factory=lambda: ["teams.exe", "zoom.exe", "chrome.exe", "msedge.exe"])
    selected_mic_devices: list[str] = field(default_factory=list)
    start_debounce_seconds: float = 5.0
    stop_grace_seconds: float = 20.0


@dataclass
class RecordingConfig:
    output_dir: str = str((Path.home() / "Documents" / "MeetingAi").resolve())
    sample_rate: int = 16000
    channels: int = 1
    min_duration_seconds: int = 10
    capture_mic: bool = True
    capture_speaker: bool = True
    mic_gain: float = 1.8
    speaker_gain: float = 1.0
    mic_device_hints: list[str] = field(default_factory=list)
    speaker_device_hints: list[str] = field(default_factory=list)
    debug_separate_tracks_lr: bool = False
    delete_audio_after_transcription: bool = False


@dataclass
class TranscriptionConfig:
    enabled: bool = True
    live_captions_enabled: bool = False
    engine: str = "faster_whisper"
    live_caption_engine: str = ""
    model_name: str = "small"
    live_caption_model_name: str = ""
    local_model_path: str = ""
    local_files_only: bool = True
    language: str = "auto"
    compute_type: str = "int8"


@dataclass
class SummaryConfig:
    enabled: bool = True
    engine: str = "ollama"
    ollama_endpoint: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    context_window: int = 4096
    max_tokens: int = 384
    temperature: float = 0.2


@dataclass
class NamingConfig:
    template: str = "{app_name}_{year}{month}{day}_{hour}{minute}{second}"


@dataclass
class AppConfig:
    monitoring_enabled: bool = True
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    naming: NamingConfig = field(default_factory=NamingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "AppConfig":
        def _filtered(section: dict[str, Any], cls: type[Any]) -> dict[str, Any]:
            allowed = {f.name for f in fields(cls)}
            return {k: v for k, v in section.items() if k in allowed}

        return AppConfig(
            monitoring_enabled=data.get("monitoring_enabled", True),
            trigger=TriggerConfig(**_filtered(data.get("trigger", {}), TriggerConfig)),
            recording=RecordingConfig(**_filtered(data.get("recording", {}), RecordingConfig)),
            transcription=TranscriptionConfig(**_filtered(data.get("transcription", {}), TranscriptionConfig)),
            summary=SummaryConfig(**_filtered(data.get("summary", {}), SummaryConfig)),
            naming=NamingConfig(**_filtered(data.get("naming", {}), NamingConfig)),
        )
