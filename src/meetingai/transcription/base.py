from abc import ABC, abstractmethod
from pathlib import Path


class TranscriptionEngine(ABC):
    @abstractmethod
    def transcribe(self, audio_file: Path) -> str:
        raise NotImplementedError
