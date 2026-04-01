import json
import os
from pathlib import Path

from meetingai.config.models import AppConfig


class ConfigService:
    def __init__(self, config_path: Path | None = None) -> None:
        if config_path is not None:
            self._config_path = config_path
        else:
            appdata = os.getenv("APPDATA", str(Path.home()))
            self._config_path = Path(appdata) / "MeetingAi" / "config.json"

        self._config_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._config_path

    def load(self) -> AppConfig:
        if not self._config_path.exists():
            config = AppConfig()
            self.save(config)
            return config

        # Use utf-8-sig so configs written by PowerShell (UTF-8 BOM) still parse.
        with self._config_path.open("r", encoding="utf-8-sig") as fp:
            data = json.load(fp)

        config = AppConfig.from_dict(data)

        migrated = False
        model_name = (config.transcription.model_name or "").strip()
        lower = model_name.lower()
        prefix = "systran/faster-whisper-"
        if lower.startswith(prefix):
            config.transcription.model_name = model_name[len(prefix) :]
            migrated = True

        if migrated:
            self.save(config)

        return config

    def save(self, config: AppConfig) -> None:
        with self._config_path.open("w", encoding="utf-8") as fp:
            json.dump(config.to_dict(), fp, indent=2)
