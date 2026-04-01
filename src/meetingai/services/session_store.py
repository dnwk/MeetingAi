import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class SessionRecord:
    app_name: str
    started_at: str
    ended_at: str
    audio_file: str
    transcript_file: str = ""
    summary_file: str = ""


class SessionStore:
    def __init__(self) -> None:
        appdata = os.getenv("APPDATA", str(Path.home()))
        self._path = Path(appdata) / "MeetingAi" / "sessions.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: SessionRecord) -> None:
        with self._path.open("a", encoding="utf-8") as fp:
            payload = asdict(record)
            payload["recorded_at"] = datetime.now().isoformat(timespec="seconds")
            fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
