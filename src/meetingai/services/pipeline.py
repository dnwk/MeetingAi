import logging
from datetime import datetime
from pathlib import Path

from meetingai.config.models import AppConfig
from meetingai.services.naming import render_filename
from meetingai.services.session_store import SessionRecord, SessionStore
from meetingai.summary.base import SummaryEngine
from meetingai.summary.ollama_runtime import ensure_ollama_running
from meetingai.transcription.faster_whisper_engine import FasterWhisperEngine
from meetingai.transcription.base import TranscriptionEngine

logger = logging.getLogger(__name__)


class ProcessingPipeline:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._session_store = SessionStore()

    def build_audio_path(self, app_name: str) -> Path:
        output_dir = Path(self._config.recording.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        base = render_filename(self._config.naming.template, app_name)
        return output_dir / f"{base}.wav"

    def process_session(
        self,
        app_name: str,
        started_at: datetime,
        ended_at: datetime,
        audio_file: Path,
        precomputed_transcript: str | None = None,
    ) -> None:
        transcript_path = audio_file.with_suffix(".txt")
        summary_path = audio_file.with_name(audio_file.stem + "_summary.txt")

        live_transcript_text = (precomputed_transcript or "").strip()
        transcript_text = ""
        summary_text = ""

        if self._config.transcription.enabled:
            try:
                logger.info("Transcription started with engine: %s", self._config.transcription.engine)
                engine = self._build_transcription_engine()
                transcript_text = engine.transcribe(audio_file)
                transcript_path.write_text(transcript_text, encoding="utf-8")
                logger.info("Transcript saved: %s", transcript_path)
            except Exception:
                logger.exception("Transcription failed")
                if live_transcript_text:
                    transcript_text = live_transcript_text
                    transcript_path.write_text(transcript_text, encoding="utf-8")
                    logger.warning("Falling back to live-caption transcript: %s", transcript_path)
        elif live_transcript_text:
            transcript_text = live_transcript_text
            transcript_path.write_text(transcript_text, encoding="utf-8")
            logger.info("Transcript saved from live captions: %s", transcript_path)

        if self._config.summary.enabled and transcript_text:
            try:
                logger.info("Summary started with engine: %s", self._config.summary.engine)
                if self._config.summary.engine.strip().lower() == "ollama":
                    if not ensure_ollama_running(self._config.summary.ollama_endpoint, wait_seconds=5.0):
                        logger.warning("Ollama is unreachable at %s; skipping summary", self._config.summary.ollama_endpoint)
                        raise RuntimeError("Ollama unavailable")

                engine = self._build_summary_engine()
                summary_text = engine.summarize(transcript_text)
                summary_path.write_text(summary_text, encoding="utf-8")
                logger.info("Summary saved: %s", summary_path)
            except RuntimeError as exc:
                if str(exc) == "Ollama unavailable":
                    pass
                else:
                    logger.exception("Summary failed")
            except Exception:
                logger.exception("Summary failed")

        if (
            self._config.recording.delete_audio_after_transcription
            and transcript_text
            and audio_file.exists()
        ):
            try:
                audio_file.unlink()
                logger.info("Audio file deleted after transcription: %s", audio_file)
            except Exception:
                logger.exception("Failed to delete audio file after transcription: %s", audio_file)

        self._session_store.append(
            SessionRecord(
                app_name=app_name,
                started_at=started_at.isoformat(timespec="seconds"),
                ended_at=ended_at.isoformat(timespec="seconds"),
                audio_file=str(audio_file),
                transcript_file=str(transcript_path) if transcript_text else "",
                summary_file=str(summary_path) if summary_text else "",
            )
        )

    def _build_summary_engine(self) -> SummaryEngine:
        engine_name = self._config.summary.engine.strip().lower()
        if engine_name == "ollama":
            from meetingai.summary.ollama_engine import OllamaSummaryEngine

            return OllamaSummaryEngine(self._config.summary)

        raise ValueError(
            f"Unsupported summary engine: {self._config.summary.engine}. Supported: ollama"
        )

    def _build_transcription_engine(self) -> TranscriptionEngine:
        engine_name = self._config.transcription.engine.strip().lower()
        if engine_name in {"faster_whisper", "whisper"}:
            return FasterWhisperEngine(self._config.transcription)
        if engine_name in {"parakeet_tdt", "parakeet"}:
            from meetingai.transcription.parakeet_tdt_engine import ParakeetTdtEngine

            return ParakeetTdtEngine(self._config.transcription)

        raise ValueError(
            f"Unsupported transcription engine: {self._config.transcription.engine}. Supported: faster_whisper, parakeet_tdt"
        )
