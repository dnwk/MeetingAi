import logging
import os
import queue
import threading
import time
import tempfile
import contextlib
import io
import difflib
import re
import multiprocessing as mp
import tkinter as tk
from datetime import datetime
from pathlib import Path
from typing import Any
from collections import deque
from dataclasses import asdict, fields

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from meetingai.config.models import TranscriptionConfig
from meetingai.transcription.parakeet_runtime import prepare_parakeet_runtime

logger = logging.getLogger(__name__)
ENABLE_LIVE_CAPTION_DEBUG_LOG = False


def _get_stop_timeout_seconds(engine_name: str) -> float:
    env_value = os.environ.get("MEETINGAI_LIVE_CAPTION_STOP_TIMEOUT_SECONDS", "").strip()
    if env_value:
        try:
            value = float(env_value)
            if value > 0:
                return value
        except Exception:
            pass

    if engine_name in {"parakeet_tdt", "parakeet"}:
        return 90.0
    return 20.0


def _get_transcribe_call_timeout_seconds(engine_name: str) -> float:
    env_value = os.environ.get("MEETINGAI_LIVE_CAPTION_TRANSCRIBE_TIMEOUT_SECONDS", "").strip()
    if env_value:
        try:
            value = float(env_value)
            if value > 0:
                return value
        except Exception:
            pass

    if engine_name in {"parakeet_tdt", "parakeet"}:
        return 45.0
    return 15.0


def _normalize_whisper_model_ref(model_name: str) -> str:
    raw = (model_name or "").strip()
    if not raw:
        return "small"

    lower = raw.lower()
    prefix = "systran/faster-whisper-"
    if lower.startswith(prefix):
        return raw[len(prefix) :]

    return raw


def _transcription_config_from_payload(config_payload: dict[str, Any]) -> TranscriptionConfig:
    allowed = {f.name for f in fields(TranscriptionConfig)}
    filtered = {k: v for k, v in config_payload.items() if k in allowed}
    return TranscriptionConfig(**filtered)


def _run_caption_overlay_process(msg_queue: Any) -> None:
    chunks: dict[int, str] = {}
    should_stop = False

    root = tk.Tk()
    root.title("MeetingAi Live Captions")
    root.geometry("740x220+80+80")
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.82)

    frame = tk.Frame(root, bg="#111111")
    frame.pack(fill=tk.BOTH, expand=True)

    text = tk.Text(
        frame,
        wrap=tk.WORD,
        bg="#111111",
        fg="#f5f5f5",
        insertbackground="#f5f5f5",
        relief=tk.FLAT,
        font=("Segoe UI", 12),
    )
    scrollbar = tk.Scrollbar(frame, command=text.yview)
    text.configure(yscrollcommand=scrollbar.set)

    text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=8)

    def pump() -> None:
        nonlocal should_stop
        updated = False
        while True:
            try:
                msg = msg_queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break

            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type")
            if msg_type == "stop":
                should_stop = True
                break
            if msg_type == "upsert":
                key = int(msg.get("key", 0))
                value = str(msg.get("text", "")).strip()
                if value:
                    chunks[key] = value
                    updated = True

        if should_stop:
            try:
                root.destroy()
            except Exception:
                pass
            return

        if updated:
            text.delete("1.0", tk.END)
            for key in sorted(chunks.keys()):
                text.insert(tk.END, chunks[key] + "\n")
            text.see(tk.END)

        root.after(150, pump)

    def on_close() -> None:
        nonlocal should_stop
        should_stop = True

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(150, pump)
    root.mainloop()


def _normalize_parakeet_output_item(item: object) -> str:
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


def _parakeet_transcribe_paths_with_fallback(model: Any, paths: list[str]) -> list[object]:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            return model.transcribe(audio=paths, batch_size=1)
        except TypeError:
            pass

        try:
            return model.transcribe(paths2audio_files=paths, batch_size=1)
        except TypeError:
            return model.transcribe(paths, batch_size=1)


def _run_caption_transcriber_process(
    config_payload: dict,
    sample_rate: int,
    request_queue: Any,
    response_queue: Any,
) -> None:
    engine = "faster_whisper"
    model: Any = None
    language: str | None = None

    try:
        cfg = _transcription_config_from_payload(config_payload)
        engine = (cfg.live_caption_engine.strip().lower() or cfg.engine.strip().lower() or "faster_whisper")
        language = None if cfg.language == "auto" else cfg.language

        if engine in {"parakeet_tdt", "parakeet"}:
            model_name = (cfg.live_caption_model_name or cfg.model_name).strip() or "nvidia/parakeet-tdt-0.6b-v2"
            prepare_parakeet_runtime()
            from nemo.collections.asr.models import ASRModel  # type: ignore[import-not-found]

            model = ASRModel.from_pretrained(model_name=model_name)
        else:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            model_ref = _normalize_whisper_model_ref(cfg.live_caption_model_name or cfg.model_name)
            model = WhisperModel(
                model_ref,
                compute_type=cfg.compute_type,
                local_files_only=True,
            )
    except Exception as exc:
        response_queue.put({"type": "init_error", "error": str(exc)})
        return

    response_queue.put({"type": "ready"})

    while True:
        try:
            msg = request_queue.get()
        except Exception:
            break

        if not isinstance(msg, dict):
            continue
        if msg.get("type") == "stop":
            break
        if msg.get("type") != "transcribe":
            continue

        req_id = int(msg.get("id", 0))
        audio_arr = np.asarray(msg.get("audio"), dtype=np.float32)

        try:
            if engine in {"parakeet_tdt", "parakeet"}:
                tmp_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    sf.write(str(tmp_path), audio_arr.astype(np.float32), sample_rate)
                    outputs = _parakeet_transcribe_paths_with_fallback(model, [str(tmp_path)])
                    text = ""
                    if outputs:
                        text = _normalize_parakeet_output_item(outputs[0]).strip()
                    response_queue.put({"type": "result", "id": req_id, "engine": engine, "text": text})
                finally:
                    if tmp_path is not None:
                        try:
                            tmp_path.unlink(missing_ok=True)
                        except Exception:
                            pass
            else:
                segments, _ = model.transcribe(
                    audio_arr,
                    language=language,
                    vad_filter=True,
                    condition_on_previous_text=True,
                )
                payload: list[tuple[float, float, str]] = []
                for seg in segments:
                    seg_text = (seg.text or "").strip()
                    if not seg_text:
                        continue
                    payload.append((float(seg.start), float(seg.end), seg_text))
                response_queue.put({"type": "result", "id": req_id, "engine": engine, "segments": payload})
        except Exception as exc:
            response_queue.put({"type": "result", "id": req_id, "engine": engine, "error": str(exc)})


class LiveCaptionTranscriberProcess:
    def __init__(self, config: TranscriptionConfig, sample_rate: int) -> None:
        self._config_payload = asdict(config)
        self._sample_rate = sample_rate
        self._request_queue: Any | None = None
        self._response_queue: Any | None = None
        self._process: mp.Process | None = None
        self._next_id = 1

    def start(self, init_timeout_seconds: float = 20.0) -> None:
        if self._process and self._process.is_alive():
            return

        self._request_queue = mp.Queue(maxsize=16)
        self._response_queue = mp.Queue(maxsize=16)
        self._process = mp.Process(
            target=_run_caption_transcriber_process,
            args=(self._config_payload, self._sample_rate, self._request_queue, self._response_queue),
            daemon=True,
            name="caption-transcriber-process",
        )
        self._process.start()

        deadline = time.monotonic() + max(1.0, init_timeout_seconds)
        while time.monotonic() < deadline:
            if not self._process.is_alive():
                raise RuntimeError("Live caption transcriber process exited during startup")
            try:
                msg = self._response_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if not isinstance(msg, dict):
                continue
            if msg.get("type") == "ready":
                return
            if msg.get("type") == "init_error":
                raise RuntimeError(f"Live caption transcriber init failed: {msg.get('error', 'unknown error')}")

        raise TimeoutError("Live caption transcriber process did not become ready in time")

    def transcribe(self, audio: np.ndarray, timeout_seconds: float) -> dict[str, Any]:
        if self._process is None or not self._process.is_alive() or self._request_queue is None or self._response_queue is None:
            raise RuntimeError("Live caption transcriber process is not running")

        req_id = self._next_id
        self._next_id += 1

        self._request_queue.put({"type": "transcribe", "id": req_id, "audio": np.asarray(audio, dtype=np.float32)})

        deadline = time.monotonic() + max(0.5, timeout_seconds)
        while time.monotonic() < deadline:
            if self._process is not None and not self._process.is_alive():
                raise RuntimeError("Live caption transcriber process exited during transcription")
            try:
                msg = self._response_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if not isinstance(msg, dict):
                continue
            if int(msg.get("id", -1)) != req_id:
                continue
            return msg

        raise TimeoutError("Timed out waiting for live caption transcription result")

    def stop(self, join_timeout_seconds: float = 2.0) -> None:
        if self._request_queue is not None:
            try:
                self._request_queue.put_nowait({"type": "stop"})
            except Exception:
                pass

        self._terminate_if_needed(join_timeout_seconds=join_timeout_seconds, force=True)
        self._cleanup_queues()

    def terminate_now(self) -> None:
        self._terminate_if_needed(join_timeout_seconds=0.2, force=True)
        self._cleanup_queues()

    def _terminate_if_needed(self, join_timeout_seconds: float, force: bool = False) -> None:
        proc = self._process
        if proc is None:
            return

        if proc.is_alive():
            proc.join(timeout=max(0.1, join_timeout_seconds))
        if force and proc.is_alive():
            proc.terminate()
            proc.join(timeout=1.0)

        if not proc.is_alive():
            self._process = None

    def _cleanup_queues(self) -> None:
        if self._request_queue is not None:
            try:
                self._request_queue.close()
            except Exception:
                pass
            try:
                self._request_queue.join_thread()
            except Exception:
                pass
        if self._response_queue is not None:
            try:
                self._response_queue.close()
            except Exception:
                pass
            try:
                self._response_queue.join_thread()
            except Exception:
                pass

        self._request_queue = None
        self._response_queue = None


class LiveCaptionOverlay:
    def __init__(self) -> None:
        self._queue: Any | None = None
        self._process: mp.Process | None = None

    def start(self) -> None:
        if self._process and self._process.is_alive():
            return

        self._queue = mp.Queue(maxsize=256)
        self._process = mp.Process(
            target=_run_caption_overlay_process,
            args=(self._queue,),
            daemon=True,
            name="caption-overlay-process",
        )
        self._process.start()

    def upsert_chunk(self, chunk_key: int, text: str) -> None:
        norm = text.strip()
        if not norm or self._queue is None:
            return
        try:
            self._queue.put_nowait({"type": "upsert", "key": int(chunk_key), "text": norm})
        except Exception:
            pass

    def stop(self) -> None:
        if self._queue is not None:
            try:
                self._queue.put_nowait({"type": "stop"})
            except Exception:
                try:
                    self._queue.get_nowait()
                    self._queue.put_nowait({"type": "stop"})
                except Exception:
                    pass

        if self._process and self._process.is_alive():
            self._process.join(timeout=3)
        if self._process and self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1)

        self._process = None
        self._queue = None

    def is_running(self) -> bool:
        return bool(self._process and self._process.is_alive())


class LiveCaptionService:
    def __init__(self, config: TranscriptionConfig, sample_rate: int) -> None:
        self._config = config
        self._sample_rate = sample_rate
        self._overlay = LiveCaptionOverlay()
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=96)
        self._lines: list[str] = []
        self._chunk_lines: dict[int, str] = {}
        self._chunk_line_order: deque[int] = deque(maxlen=28)
        self._chunk_meta: dict[int, tuple[float, float]] = {}
        self._last_line = ""
        self._recent_lines: deque[str] = deque(maxlen=8)
        self._emitted_tail = ""
        self._model: Any = None
        self._transcriber: LiveCaptionTranscriberProcess | None = None
        self._engine_name = "faster_whisper"
        self._chunk_index = 0
        self._debug_log_path: Path | None = None
        self._debug_lock = threading.Lock()

    def start(self) -> None:
        self._start_debug_log()
        self._init_engine_name()
        self._transcriber = LiveCaptionTranscriberProcess(self._config, self._sample_rate)
        self._transcriber.start()
        self._overlay.start()

        self._running.set()
        self._thread = threading.Thread(target=self._run, daemon=True, name="live-captions")
        self._thread.start()

    def push_mixed_chunk(self, chunk: np.ndarray) -> None:
        if not self._running.is_set():
            return
        try:
            self._audio_queue.put_nowait(chunk.copy())
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(chunk.copy())
            except queue.Full:
                pass

    def stop(self) -> str:
        self._running.clear()
        self._clear_audio_queue()
        join_timeout = _get_stop_timeout_seconds(self._engine_name)
        logger.info("Waiting up to %.1fs for live captions to stop", join_timeout)
        if self._thread and self._thread.is_alive():
            deadline = time.monotonic() + float(join_timeout)
            while self._thread.is_alive() and time.monotonic() < deadline:
                self._thread.join(timeout=0.5)
        if self._thread and self._thread.is_alive():
            logger.warning("Live captions worker did not stop before timeout; returning best-effort transcript")
            if self._transcriber is not None:
                logger.warning("Force-terminating live caption transcriber process after stop timeout")
                self._transcriber.terminate_now()
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=1.0)

        if self._transcriber is not None:
            self._transcriber.stop(join_timeout_seconds=1.0)
            self._transcriber = None

        self._overlay.stop()
        if self._chunk_lines:
            ordered = [self._chunk_lines[k] for k in sorted(self._chunk_lines.keys()) if self._chunk_lines.get(k, "").strip()]
            self._lines = ordered
        self._debug_write("[STOP] Live captions stopped")
        return "\n".join(self._lines).strip()

    def _clear_audio_queue(self) -> None:
        cleared = 0
        while True:
            try:
                self._audio_queue.get_nowait()
                cleared += 1
            except queue.Empty:
                break
            except Exception:
                break
        if cleared > 0:
            logger.info("Cleared %d buffered live-caption audio chunks during stop", cleared)

    def _start_debug_log(self) -> None:
        if not ENABLE_LIVE_CAPTION_DEBUG_LOG:
            self._debug_log_path = None
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = Path(tempfile.gettempdir()) / "meetingai"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._debug_log_path = log_dir / f"live_captions_debug_{timestamp}.log"
        self._debug_write("[START] Live caption debug trace")
        self._debug_write(f"[CONFIG] engine={self._config.engine}, model={self._config.live_caption_model_name or self._config.model_name}, language={self._config.language}")
        logger.info("Live caption debug log: %s", self._debug_log_path)

    def _debug_write(self, line: str) -> None:
        path = self._debug_log_path
        if path is None:
            return
        with self._debug_lock:
            try:
                stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                with path.open("a", encoding="utf-8") as f:
                    f.write(f"{stamp} {line}\n")
            except Exception:
                logger.debug("Failed to write live caption debug log", exc_info=True)

    def _init_engine_name(self) -> None:
        self._engine_name = (
            self._config.live_caption_engine.strip().lower()
            or self._config.engine.strip().lower()
            or "faster_whisper"
        )
        self._model = None

    def _init_parakeet_model(self) -> None:
        model_name = (self._config.live_caption_model_name or self._config.model_name).strip() or "nvidia/parakeet-tdt-0.6b-v2"
        prepare_parakeet_runtime()
        try:
            from nemo.collections.asr.models import ASRModel  # type: ignore[import-not-found]
        except Exception as exc:
            raise RuntimeError(
                "Parakeet-TDT live captions require NeMo ASR. Install with: pip install nemo_toolkit[asr]"
            ) from exc

        self._model = ASRModel.from_pretrained(model_name=model_name)

    def _run(self) -> None:
        if self._model is None:
            return

        pending = np.zeros((0,), dtype=np.float32)
        context_tail = np.zeros((0,), dtype=np.float32)
        total_processed_samples = 0
        step_seconds = 1.4 if self._engine_name in {"parakeet_tdt", "parakeet"} else 1.6
        step_samples = int(self._sample_rate * step_seconds)
        min_flush_samples = int(self._sample_rate * 0.6)
        context_seconds = 0.3 if self._engine_name in {"parakeet_tdt", "parakeet"} else 0.4
        context_samples = int(self._sample_rate * context_seconds)
        max_pending_samples = int(self._sample_rate * 12)
        min_rms = 0.0005

        while self._running.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.25)
            except queue.Empty:
                chunk = None

            if chunk is not None:
                mono = self._to_mono(chunk)
                if self._rms(mono) < min_rms:
                    continue
                pending = np.concatenate((pending, mono))

                # Drain additional queued chunks immediately to reduce UI lag/backlog.
                while True:
                    try:
                        extra = self._audio_queue.get_nowait()
                    except queue.Empty:
                        break

                    extra_mono = self._to_mono(extra)
                    if self._rms(extra_mono) < min_rms:
                        continue
                    pending = np.concatenate((pending, extra_mono))

                if len(pending) > max_pending_samples:
                    # Keep most recent audio so captions stay close to real-time.
                    pending = pending[-max_pending_samples:]

            # Process fixed-size fresh audio slices so the same audio is not sent repeatedly.
            while len(pending) >= step_samples:
                fresh = pending[:step_samples]
                pending = pending[step_samples:]
                fresh_start_sample = total_processed_samples
                total_processed_samples += len(fresh)
                payload = np.concatenate((context_tail, fresh)) if len(context_tail) else fresh
                context_seconds = len(context_tail) / float(self._sample_rate)
                payload_start_sample = max(0, fresh_start_sample - len(context_tail))
                self._transcribe_payload(payload, context_seconds, payload_start_sample)
                context_tail = payload[-context_samples:] if len(payload) > context_samples else payload

        logger.info("Live caption processing loop exited")

    def _transcribe_payload(self, audio: np.ndarray, context_seconds: float, payload_start_sample: int) -> None:
        if len(audio) == 0:
            return
        if self._transcriber is None:
            return

        self._chunk_index += 1
        chunk_id = self._chunk_index

        try:
            result = self._transcriber.transcribe(
                audio,
                timeout_seconds=_get_transcribe_call_timeout_seconds(self._engine_name),
            )

            if result.get("error"):
                self._debug_write(f"[CHUNK {chunk_id}] ERROR {result.get('error')}")
                return

            if self._engine_name in {"parakeet_tdt", "parakeet"}:
                text = str(result.get("text", "")).strip()
                prefix = f"[CHUNK {chunk_id}] "
                if not text:
                    self._debug_write(f"{prefix}parakeet joined_text=<empty>")
                    return
                self._debug_write(f"{prefix}parakeet joined_text={text}")
                self._emit_transcription_text(text, chunk_id=chunk_id)
                return

            segments = result.get("segments") or []
            segment_debug: list[str] = []
            segment_payloads: list[tuple[float, float, str]] = []
            max_segment_seconds = 6.0
            for seg in segments:
                if not isinstance(seg, (list, tuple)) or len(seg) < 3:
                    continue
                seg_start_raw, seg_end_raw, seg_text_raw = seg[0], seg[1], seg[2]
                seg_text = str(seg_text_raw).strip()
                if not seg_text:
                    continue
                # Skip segments fully inside context overlap to avoid repeated captions.
                seg_start = float(seg_start_raw)
                seg_end = float(seg_end_raw)
                if context_seconds > 0.0 and seg_end <= (context_seconds + 0.05):
                    continue
                seg_start_abs = (payload_start_sample + int(seg_start * self._sample_rate)) / float(self._sample_rate)
                seg_end_abs = (payload_start_sample + int(seg_end * self._sample_rate)) / float(self._sample_rate)
                if (seg_end_abs - seg_start_abs) > max_segment_seconds:
                    self._debug_write(
                        f"[CHUNK {chunk_id}] drop_segment reason=duration span={seg_end_abs - seg_start_abs:.2f}s"
                    )
                    continue
                norm_seg_text = self._collapse_immediate_repeated_tail(seg_text)
                if not norm_seg_text:
                    continue
                segment_debug.append(f"[{seg_start_abs:.2f}-{seg_end_abs:.2f}] {norm_seg_text}")
                segment_payloads.append((seg_start_abs, seg_end_abs, norm_seg_text))

            if segment_debug:
                self._debug_write(
                    f"[CHUNK {chunk_id}] whisper input_samples={len(audio)} context_s={context_seconds:.3f} segments={len(segment_debug)}"
                )
                for line in segment_debug:
                    self._debug_write(f"[CHUNK {chunk_id}] SEG {line}")
            else:
                self._debug_write(
                    f"[CHUNK {chunk_id}] whisper input_samples={len(audio)} context_s={context_seconds:.3f} segments=0"
                )

            if not segment_payloads:
                self._debug_write(f"[CHUNK {chunk_id}] joined_text=<empty>")
                return

            joined_text = " ".join([item[2] for item in segment_payloads]).strip()
            self._debug_write(f"[CHUNK {chunk_id}] joined_text={joined_text}")

            for seg_start_abs, seg_end_abs, seg_text in segment_payloads:
                chunk_key = self._resolve_chunk_key(seg_start_abs, seg_end_abs, seg_text)
                self._upsert_chunk_caption(
                    chunk_key,
                    seg_text,
                    start_sec=seg_start_abs,
                    end_sec=seg_end_abs,
                    chunk_id=chunk_id,
                )
        except TimeoutError:
            logger.warning("Live caption transcription timed out for chunk %s", chunk_id)
            self._debug_write(f"[CHUNK {chunk_id}] ERROR transcription timeout")
        except Exception:
            logger.exception("Live caption transcription failed")
            self._debug_write(f"[CHUNK {chunk_id}] ERROR transcription failed")

    def _transcribe_payload_parakeet(self, audio: np.ndarray, chunk_id: int | None = None) -> None:
        if self._model is None:
            return

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            sf.write(str(tmp_path), audio.astype(np.float32), self._sample_rate)
            outputs = self._parakeet_transcribe_paths([str(tmp_path)])
            if not outputs:
                return

            text = self._normalize_parakeet_output(outputs[0]).strip()
            if not text:
                prefix = f"[CHUNK {chunk_id}] " if chunk_id is not None else "[CHUNK] "
                self._debug_write(f"{prefix}parakeet joined_text=<empty>")
                return

            prefix = f"[CHUNK {chunk_id}] " if chunk_id is not None else "[CHUNK] "
            self._debug_write(f"{prefix}parakeet joined_text={text}")
            self._emit_transcription_text(text, chunk_id=chunk_id)
        except Exception:
            logger.exception("Parakeet live caption transcription failed")
            prefix = f"[CHUNK {chunk_id}] " if chunk_id is not None else "[CHUNK] "
            self._debug_write(f"{prefix}ERROR parakeet transcription failed")
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    logger.debug("Failed to delete temp audio file for parakeet captions", exc_info=True)

    def _parakeet_transcribe_paths(self, paths: list[str]) -> list[object]:
        assert self._model is not None
        model: Any = self._model
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return model.transcribe(audio=paths, batch_size=1)
            except TypeError:
                pass

            try:
                return model.transcribe(paths2audio_files=paths, batch_size=1)
            except TypeError:
                return model.transcribe(paths, batch_size=1)

    def _normalize_parakeet_output(self, item: object) -> str:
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

    def _to_mono(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.ndim == 1:
            return chunk.astype(np.float32)
        if chunk.shape[1] == 1:
            return chunk[:, 0].astype(np.float32)
        return np.mean(chunk, axis=1).astype(np.float32)

    def _rms(self, audio: np.ndarray) -> float:
        if len(audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio))))

    def _emit_transcription_text(self, text: str, chunk_id: int | None = None) -> None:
        chunk_prefix = f"[CHUNK {chunk_id}] " if chunk_id is not None else ""
        self._debug_write(f"{chunk_prefix}emit_input={text}")
        norm = " ".join(text.split()).strip()
        if not norm:
            self._debug_write(f"{chunk_prefix}drop_reason=empty_norm")
            return

        auto_chunk_key = chunk_id if chunk_id is not None else (self._chunk_index + 1)
        start_sec = float(auto_chunk_key)
        end_sec = start_sec + 1.0
        self._upsert_chunk_caption(
            auto_chunk_key,
            norm,
            start_sec=start_sec,
            end_sec=end_sec,
            chunk_id=chunk_id,
        )

    def _resolve_chunk_key(self, start_sec: float, end_sec: float, text: str) -> int:
        norm = " ".join(text.lower().split())
        bucket_seconds = 1.2
        base_key = max(0, int(start_sec / bucket_seconds))

        def _words(s: str) -> list[str]:
            return [w for w in s.replace("-", " ").split() if w]

        def _boundary_overlap(a: list[str], b: list[str]) -> int:
            # Largest n where suffix(a, n) == prefix(b, n)
            max_n = min(len(a), len(b), 5)
            for n in range(max_n, 0, -1):
                if a[-n:] == b[:n]:
                    return n
            return 0

        norm_words = _words(norm)

        # Prefer updating a recent chunk whose time overlaps and text is similar.
        best_key: int | None = None
        best_score = 0.0
        for key in list(self._chunk_line_order)[-10:]:
            if key not in self._chunk_lines or key not in self._chunk_meta:
                continue

            existing_text = " ".join(self._chunk_lines.get(key, "").lower().split())
            if not existing_text:
                continue
            existing_words = _words(existing_text)

            existing_start, existing_end = self._chunk_meta[key]
            overlap = max(0.0, min(end_sec, existing_end) - max(start_sec, existing_start))
            min_span = max(0.2, min(end_sec - start_sec, existing_end - existing_start))
            overlap_ratio = overlap / min_span

            # Accept candidates that overlap in time or are very close neighbors.
            near_in_time = overlap > 0.0 or abs(start_sec - existing_end) <= 0.6 or abs(existing_start - end_sec) <= 0.6
            if not near_in_time:
                continue

            text_score = difflib.SequenceMatcher(a=norm, b=existing_text).ratio()
            has_containment = norm in existing_text or existing_text in norm
            if has_containment:
                text_score = max(text_score, 0.88)

            boundary = _boundary_overlap(existing_words, norm_words)
            reverse_boundary = _boundary_overlap(norm_words, existing_words)
            if boundary > 0 or reverse_boundary > 0:
                text_score = max(text_score, 0.75)

            shared = len(set(existing_words) & set(norm_words))
            max_len = max(1, min(len(existing_words), len(norm_words)))
            token_overlap = shared / max_len

            continuation_bonus = 0.0
            if boundary >= 1:
                continuation_bonus += 0.15
            if reverse_boundary >= 1:
                continuation_bonus += 0.1

            score = text_score + (0.15 * min(1.0, overlap_ratio)) + (0.1 * token_overlap) + continuation_bonus

            # Only allow update matches when there is clear textual continuity.
            has_lexical_anchor = (
                has_containment
                or boundary >= 1
                or reverse_boundary >= 1
                or token_overlap >= 0.22
                or text_score >= 0.78
            )
            if not has_lexical_anchor:
                # Keep unrelated nearby text from hijacking an existing chunk.
                score = min(score, 0.39)

            if score > best_score:
                best_score = score
                best_key = key

        if best_key is not None and best_score >= 0.46:
            return best_key

        return base_key

    def _upsert_chunk_caption(
        self,
        chunk_key: int,
        text: str,
        start_sec: float,
        end_sec: float,
        chunk_id: int | None = None,
    ) -> None:
        norm = " ".join(text.split()).strip()
        if not norm:
            return

        # For newly-created buckets, attach to the nearest previous chunk when this is clearly
        # a continuation fragment, so display lines are less fragmented.
        if chunk_key not in self._chunk_lines:
            attach_key = self._find_attach_target(chunk_key, norm, start_sec, end_sec)
            if attach_key is not None:
                chunk_key = attach_key

        existing = self._chunk_lines.get(chunk_key, "")
        created = chunk_key not in self._chunk_lines
        merged = norm
        if not created and existing.strip():
            merged = self._merge_chunk_revision(existing, norm)

        changed = existing != merged
        self._chunk_lines[chunk_key] = merged
        self._chunk_meta[chunk_key] = (start_sec, end_sec)

        if chunk_key in self._chunk_line_order:
            self._chunk_line_order.remove(chunk_key)
        self._chunk_line_order.append(chunk_key)

        # Keep memory bounded by dropping oldest chunk keys.
        max_chunks = self._chunk_line_order.maxlen or 28
        while len(self._chunk_line_order) > max_chunks:
            old_key = self._chunk_line_order.popleft()
            self._chunk_lines.pop(old_key, None)
            self._chunk_meta.pop(old_key, None)

        if changed:
            self._overlay.upsert_chunk(chunk_key, merged)
            prefix = f"[CHUNK {chunk_id}] " if chunk_id is not None else ""
            action = "create" if created else "update"
            self._debug_write(
                f"{prefix}upsert_chunk key={chunk_key} action={action} time=[{start_sec:.2f}-{end_sec:.2f}] text={merged}"
            )

    def _find_attach_target(self, chunk_key: int, text: str, start_sec: float, end_sec: float) -> int | None:
        if not self._chunk_line_order:
            return None

        prev_key = self._chunk_line_order[-1]
        if prev_key == chunk_key:
            return prev_key
        if prev_key not in self._chunk_lines or prev_key not in self._chunk_meta:
            return None

        prev_text = " ".join(self._chunk_lines.get(prev_key, "").split()).strip()
        if not prev_text:
            return None

        prev_start, prev_end = self._chunk_meta[prev_key]
        gap = start_sec - prev_end
        if gap > 0.9:
            return None
        if end_sec < (prev_start - 0.4):
            return None

        prev_words = [w.lower().strip(".,;:!?()[]{}\"'") for w in prev_text.split() if w.strip()]
        curr_words = [w.lower().strip(".,;:!?()[]{}\"'") for w in text.split() if w.strip()]
        if not prev_words or not curr_words:
            return None

        overlap = 0
        max_n = min(5, len(prev_words), len(curr_words))
        for n in range(max_n, 0, -1):
            if prev_words[-n:] == curr_words[:n]:
                overlap = n
                break

        shared = len(set(prev_words) & set(curr_words))
        token_overlap = shared / max(1, min(len(prev_words), len(curr_words)))
        seq_score = difflib.SequenceMatcher(a=" ".join(prev_words), b=" ".join(curr_words)).ratio()

        lower = text[:1].islower()
        prev_incomplete = prev_text.endswith(("...", "-", ",", ":", ";"))
        trailing_joiners = {"and", "or", "to", "of", "the", "a", "an", "in", "on", "with", "for", "as", "at", "from", "but"}
        ends_with_joiner = prev_words[-1] in trailing_joiners

        if overlap >= 1 or token_overlap >= 0.2 or seq_score >= 0.7:
            return prev_key
        if (lower or prev_incomplete or ends_with_joiner) and gap <= 0.5:
            return prev_key

        return None

    def _merge_chunk_revision(self, previous: str, current: str) -> str:
        prev = " ".join(previous.split()).strip()
        curr = " ".join(current.split()).strip()
        if not prev:
            return curr
        if not curr:
            return prev

        prev_l = prev.lower()
        curr_l = curr.lower()

        # If one fully contains the other, keep the richer form.
        if curr_l in prev_l:
            return self._clean_merged_text(prev)
        if prev_l in curr_l:
            return self._clean_merged_text(curr)

        prev_words = prev.split()
        curr_words = curr.split()

        def _norm_word(word: str) -> str:
            return re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", word).lower()

        prev_norm_words = [_norm_word(w) for w in prev_words]
        curr_norm_words = [_norm_word(w) for w in curr_words]

        # Join with word-overlap, e.g. "... very wrong" + "wrong on this train".
        max_overlap = min(8, len(prev_words), len(curr_words))
        for n in range(max_overlap, 0, -1):
            prev_suffix = prev_norm_words[-n:]
            curr_prefix = curr_norm_words[:n]
            if prev_suffix == curr_prefix:
                merged = (prev + " " + " ".join(curr_words[n:])).strip()
                return self._clean_merged_text(merged)

        # If no explicit overlap but update is likely a continuation tail, append.
        if len(curr_words) <= len(prev_words) or curr[:1].islower():
            sep = "" if curr[:1] in ",.;:!?)]}%" else " "
            return self._clean_merged_text((prev + sep + curr).strip())

        # Otherwise treat as replacement rewrite.
        return self._clean_merged_text(curr)

    def _clean_merged_text(self, text: str) -> str:
        cleaned = " ".join(text.split()).strip()

        # Fix split-word stutter from partial tokens, e.g. "have- have".
        cleaned = re.sub(r"\b([A-Za-z']+)-\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)

        # Collapse immediate repeated phrase windows up to 5 words.
        words = cleaned.split()
        if len(words) >= 4:
            max_size = min(5, len(words) // 2)
            for size in range(max_size, 1, -1):
                left = [re.sub(r"[^A-Za-z0-9']", "", w).lower() for w in words[-2 * size : -size]]
                right = [re.sub(r"[^A-Za-z0-9']", "", w).lower() for w in words[-size:]]
                if left == right and any(left):
                    cleaned = " ".join(words[:-size]).strip()
                    break

        # De-duplicate repeated sentence prefix, e.g. "Turning the paper. turning the paper over".
        cleaned = re.sub(
            r"(?i)\b([A-Za-z']+(?:\s+[A-Za-z']+){1,4})\.\s+\1\b",
            r"\1",
            cleaned,
        )

        return cleaned.strip()

    def _strip_tail_overlap(self, text: str) -> str:
        norm = " ".join(text.split())
        if not norm:
            return ""

        tail_words = self._emitted_tail.split()
        if not tail_words:
            return norm

        curr_words = norm.split()
        max_overlap = min(len(tail_words), len(curr_words), 24)
        if max_overlap <= 0:
            return norm

        tail_lower = [w.lower() for w in tail_words]
        curr_lower = [w.lower() for w in curr_words]

        for overlap in range(max_overlap, 0, -1):
            if tail_lower[-overlap:] == curr_lower[:overlap]:
                return " ".join(curr_words[overlap:]).strip(" ,.;:-")

        return norm

    def _is_near_duplicate(self, delta: str) -> bool:
        norm = " ".join(delta.lower().split())
        if not norm:
            return True

        if self._emitted_tail:
            tail = self._emitted_tail.lower()
            if len(norm) >= 28 and norm in tail:
                return True

        for prev in self._recent_lines:
            if norm == prev:
                return True
            if len(norm) >= 24 and (norm in prev or prev in norm):
                return True
            score = difflib.SequenceMatcher(a=norm, b=prev).ratio()
            if score >= 0.96:
                return True
        return False

    def _extract_novel_delta(self, previous: str, current: str) -> str:
        prev = " ".join(previous.split())
        curr = " ".join(current.split())
        if not curr:
            return ""
        if not prev:
            return curr

        prev_lower = prev.lower()
        curr_lower = curr.lower()

        if curr_lower == prev_lower:
            return ""

        # Ignore regressions where the newer decode is only a shorter subset.
        if curr_lower in prev_lower:
            return ""

        if curr_lower.startswith(prev_lower):
            return curr[len(prev) :].strip(" ,.;:-")

        prev_words = prev.split()
        curr_words = curr.split()
        max_overlap = min(len(prev_words), len(curr_words), 20)

        for overlap in range(max_overlap, 0, -1):
            prev_suffix = " ".join(prev_words[-overlap:]).lower()
            curr_prefix = " ".join(curr_words[:overlap]).lower()
            if prev_suffix == curr_prefix:
                return " ".join(curr_words[overlap:]).strip(" ,.;:-")

        return curr

    def _collapse_immediate_repeated_tail(self, text: str) -> str:
        words = text.split()
        n = len(words)
        if n < 4:
            return text

        # Collapse patterns like: "... the gentle sway the gentle sway"
        max_block = min(8, n // 2)
        for size in range(max_block, 1, -1):
            a = [w.lower() for w in words[-2 * size : -size]]
            b = [w.lower() for w in words[-size:]]
            if a == b:
                return " ".join(words[:-size])

        return text
