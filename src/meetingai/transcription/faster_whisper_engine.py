import os
import logging
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from meetingai.config.models import TranscriptionConfig
from meetingai.transcription.base import TranscriptionEngine


logger = logging.getLogger(__name__)


def _format_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours = total_ms // 3_600_000
    rem = total_ms % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _normalize_whisper_model_ref(model_name: str) -> str:
    raw = (model_name or "").strip()
    if not raw:
        return "small"

    lower = raw.lower()
    prefix = "systran/faster-whisper-"
    if lower.startswith(prefix):
        return raw[len(prefix) :]

    return raw


class FasterWhisperEngine(TranscriptionEngine):
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config
        local_only = True
        self._model_ref = _normalize_whisper_model_ref(config.model_name)
        self._local_only = local_only
        self._cpu_fallback_used = False
        preferred_device = os.environ.get("MEETINGAI_WHISPER_DEVICE", "auto").strip().lower()
        if preferred_device not in {"cpu", "cuda", "auto"}:
            preferred_device = "auto"
        self._preferred_device = preferred_device

        # Enforce offline behavior so model loading never contacts Hugging Face.
        if local_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        try:
            self._model = self._build_model(device=self._preferred_device, compute_type=config.compute_type)
        except Exception as exc:
            local_entry_not_found = False
            try:
                from huggingface_hub.errors import LocalEntryNotFoundError

                local_entry_not_found = isinstance(exc, LocalEntryNotFoundError)
            except Exception:
                local_entry_not_found = False

            if local_only and local_entry_not_found:
                raise RuntimeError(
                    f"Local-only transcription is enabled and Whisper model '{self._model_ref}' is not available in local cache. "
                    "Pre-download it once with internet (for example: python -c \"from faster_whisper import WhisperModel; WhisperModel('"
                    + self._model_ref
                    + "', local_files_only=False)\") and then retry."
                ) from exc

            if self._preferred_device != "cpu" and self._is_missing_cuda_runtime_error(exc):
                logger.warning(
                    "CUDA runtime unavailable while initializing faster-whisper (%s). Falling back to CPU.",
                    exc,
                )
                self._model = self._build_model(device="cpu", compute_type="int8")
                self._cpu_fallback_used = True
            else:
                raise

    def _build_model(self, device: str, compute_type: str) -> WhisperModel:
        return WhisperModel(
            self._model_ref,
            device=device,
            compute_type=compute_type,
            local_files_only=self._local_only,
        )

    @staticmethod
    def _is_missing_cuda_runtime_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return any(
            token in message
            for token in [
                "cudnn",
                "cublas",
                "cudart",
                ".dll",
                "cuda",
            ]
        )

    def _transcribe_with_auto_fallback(self, audio_file: Path) -> list[Any]:
        language = None if self._config.language == "auto" else self._config.language
        try:
            segments, _ = self._model.transcribe(str(audio_file), language=language)
            return list(segments)
        except Exception as exc:
            if self._cpu_fallback_used or not self._is_missing_cuda_runtime_error(exc):
                raise

            logger.warning(
                "CUDA runtime unavailable for faster-whisper (%s). Falling back to CPU.",
                exc,
            )
            self._model = self._build_model(device="cpu", compute_type="int8")
            self._cpu_fallback_used = True
            segments, _ = self._model.transcribe(str(audio_file), language=language)
            return list(segments)

    def transcribe(self, audio_file: Path) -> str:
        segments = self._transcribe_with_auto_fallback(audio_file)
        lines: list[str] = []
        for seg in segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            start = _format_timestamp(float(seg.start))
            end = _format_timestamp(float(seg.end))
            lines.append(f"[{start} --> {end}] {text}")
        return "\n".join(lines)
