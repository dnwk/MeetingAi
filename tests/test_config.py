from pathlib import Path

from meetingai.config.service import ConfigService


def test_config_service_creates_default_file(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    service = ConfigService(cfg_path)

    loaded = service.load()

    assert cfg_path.exists()
    assert loaded.transcription.engine == "faster_whisper"
    assert loaded.summary.engine == "ollama"
