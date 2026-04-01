import contextlib
import io
from pathlib import Path
from typing import Any

from meetingai.config.models import TranscriptionConfig
from meetingai.transcription.parakeet_runtime import prepare_parakeet_runtime
from meetingai.transcription.base import TranscriptionEngine


def _format_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours = total_ms // 3_600_000
    rem = total_ms % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


class ParakeetTdtEngine(TranscriptionEngine):
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config
        model_name = config.model_name.strip() or "nvidia/parakeet-tdt-0.6b-v2"
        prepare_parakeet_runtime()

        try:
            from nemo.collections.asr.models import ASRModel  # type: ignore[import-not-found]
        except Exception as exc:
            raise RuntimeError(
                "Parakeet-TDT requires NeMo ASR. Install with: pip install nemo_toolkit[asr]"
            ) from exc

        try:
            self._model = ASRModel.from_pretrained(model_name=model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Parakeet-TDT model '{model_name}'. Verify model name and NeMo install."
            ) from exc

    def transcribe(self, audio_file: Path) -> str:
        outputs = self._transcribe_paths([str(audio_file)])
        if not outputs:
            return ""
        return self._normalize_with_timestamps(outputs[0]).strip()

    def _transcribe_paths(self, paths: list[str]) -> list[Any]:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return self._model.transcribe(audio=paths, batch_size=1)
            except TypeError:
                pass

            try:
                return self._model.transcribe(paths2audio_files=paths, batch_size=1)
            except TypeError:
                return self._model.transcribe(paths, batch_size=1)

    def _normalize_item(self, item: Any) -> str:
        if isinstance(item, str):
            return item
        text = getattr(item, "text", None)
        if isinstance(text, str):
            return text
        if isinstance(item, dict):
            for key in ("text", "pred_text", "prediction"):
                value = item.get(key)
                if isinstance(value, str):
                    return value
        return str(item)

    def _normalize_with_timestamps(self, item: Any) -> str:
        text = self._normalize_item(item).strip()
        lines = self._extract_timestamp_lines(item)
        if lines:
            return "\n".join(lines)
        return text

    def _extract_timestamp_lines(self, item: Any) -> list[str]:
        segments = self._extract_segments(item)
        lines: list[str] = []
        for seg in segments:
            start = self._to_float(seg.get("start"))
            end = self._to_float(seg.get("end"))
            seg_text = str(seg.get("text", "")).strip()
            if start is None or end is None or not seg_text:
                continue
            lines.append(f"[{_format_timestamp(start)} --> {_format_timestamp(end)}] {seg_text}")
        return lines

    def _extract_segments(self, item: Any) -> list[dict[str, Any]]:
        # Common NeMo output shapes differ by version/model; this handles dict/object forms.
        candidates: list[Any] = []

        if isinstance(item, dict):
            for key in ("segments", "timestamps", "word_timestamps", "timestamp"):
                value = item.get(key)
                if value is not None:
                    candidates.append(value)
        else:
            for key in ("segments", "timestamps", "word_timestamps", "timestamp"):
                value = getattr(item, key, None)
                if value is not None:
                    candidates.append(value)

        for value in candidates:
            parsed = self._parse_segment_container(value)
            if parsed:
                return parsed

        return []

    def _parse_segment_container(self, value: Any) -> list[dict[str, Any]]:
        if isinstance(value, dict):
            # Some formats use {'word': [(start, end), ...]} or nested dicts.
            if "word" in value and isinstance(value.get("word"), list):
                items = value.get("word") or []
                out: list[dict[str, Any]] = []
                for token in items:
                    if isinstance(token, (list, tuple)) and len(token) >= 3:
                        out.append({"start": token[0], "end": token[1], "text": token[2]})
                if out:
                    return out
            # Nested timestamps container.
            nested = value.get("segments")
            if isinstance(nested, list):
                return self._parse_segment_container(nested)

        if isinstance(value, list):
            out: list[dict[str, Any]] = []
            for entry in value:
                if isinstance(entry, dict):
                    start = entry.get("start", entry.get("start_time"))
                    end = entry.get("end", entry.get("end_time"))
                    text = entry.get("text", entry.get("word", entry.get("token", "")))
                    out.append({"start": start, "end": end, "text": text})
                elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
                    out.append({"start": entry[0], "end": entry[1], "text": entry[2]})
            return out

        return []

    def _to_float(self, value: Any) -> float | None:
        try:
            if value is None:
                return None
            return float(value)
        except Exception:
            return None
