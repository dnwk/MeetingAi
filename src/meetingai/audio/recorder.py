import logging
import importlib
import queue
import threading
import warnings
import wave
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np


def _patch_numpy_binary_fromstring() -> None:
    """Compat shim for soundcard on NumPy 2.4+.

    soundcard/mediafoundation still uses numpy.fromstring in binary mode.
    NumPy 2.4 removed binary-mode fromstring, so we forward only that path
    to numpy.frombuffer while keeping text-mode behavior unchanged.
    """

    if getattr(np, "_meetingai_fromstring_patched", False):
        return

    original = np.fromstring

    def _compat_fromstring(string: Any, dtype: Any = float, count: int = -1, sep: str = "", **kwargs: Any) -> Any:
        sep_value = kwargs.get("sep", sep)
        if sep_value == "":
            try:
                # frombuffer may alias native capture memory; force copy to avoid
                # later mutation/overwrite causing audible corruption.
                return np.frombuffer(string, dtype=dtype, count=count).copy()
            except Exception:
                pass
        return original(string, dtype=dtype, count=count, sep=sep_value)

    np.fromstring = _compat_fromstring  # type: ignore[assignment]
    np._meetingai_fromstring_patched = True  # type: ignore[attr-defined]


_patch_numpy_binary_fromstring()

try:
    sc = importlib.import_module("soundcard")
except ImportError:
    sc = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


class DualAudioRecorder:
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        capture_mic: bool = True,
        capture_speaker: bool = True,
        debug_separate_tracks_lr: bool = False,
        mic_gain: float = 1.8,
        speaker_gain: float = 1.0,
        mic_device_hints: list[str] | None = None,
        speaker_device_hints: list[str] | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._capture_mic = capture_mic
        self._capture_speaker = capture_speaker
        self._debug_separate_tracks_lr = debug_separate_tracks_lr
        self._mic_gain = max(0.0, mic_gain)
        self._speaker_gain = max(0.0, speaker_gain)
        self._mic_device_hints = [h.strip() for h in (mic_device_hints or []) if h.strip()]
        self._speaker_device_hints = [h.strip() for h in (speaker_device_hints or []) if h.strip()]
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._output_path: Path | None = None
        self._mixed_chunk_callback: Any = None
        self._dropped_mic_chunks = 0
        self._dropped_spk_chunks = 0
        self._mic_level_acc = 0.0
        self._spk_level_acc = 0.0
        self._level_samples = 0

    def start(self, output_path: Path) -> None:
        if self._thread and self._thread.is_alive():
            return

        self._output_path = output_path
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._dropped_mic_chunks = 0
        self._dropped_spk_chunks = 0
        self._mic_level_acc = 0.0
        self._spk_level_acc = 0.0
        self._level_samples = 0
        self._running.set()
        self._thread = threading.Thread(target=self._record_loop, daemon=True, name="dual-recorder")
        self._thread.start()

    def set_mixed_chunk_callback(self, callback: Any) -> None:
        self._mixed_chunk_callback = callback

    def stop(self) -> Path | None:
        self._running.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=15)
        if self._thread and self._thread.is_alive():
            logger.warning("Recorder thread did not stop cleanly before timeout; using best-effort output file")
            if self._output_path and self._output_path.exists():
                return self._output_path
            return None
        return self._output_path

    def _record_loop(self) -> None:
        assert self._output_path is not None

        if sc is None:
            raise RuntimeError("soundcard package is not installed")

        try:
            mic_sources = self._resolve_microphones() if self._capture_mic else []
            loopback_sources = self._resolve_loopback_microphones() if self._capture_speaker else []

            if not mic_sources and not loopback_sources:
                raise RuntimeError("No capture sources available. Enable microphone and/or speaker capture.")

            logger.info(
                "Capture sources - mic: %s | speaker(loopback): %s",
                [str(getattr(m, "name", "unknown")) for m in mic_sources],
                [str(getattr(s, "name", "unknown")) for s in loopback_sources],
            )

            # 200ms chunks balance latency and CPU usage.
            block_frames = int(self._sample_rate * 0.2)
            runtime_warning_cls = getattr(sc, "SoundcardRuntimeWarning", RuntimeWarning)
            source_queues: dict[str, queue.Queue[np.ndarray]] = {}
            workers: list[threading.Thread] = []

            with ExitStack() as stack:
                mic_labels: list[str] = []
                spk_labels: list[str] = []

                for idx, mic_src in enumerate(mic_sources):
                    rec = stack.enter_context(
                        mic_src.recorder(samplerate=self._sample_rate, channels=self._channels)
                    )
                    label = f"mic:{idx}:{getattr(mic_src, 'name', 'unknown')}"
                    mic_labels.append(label)
                    source_queues[label] = queue.Queue(maxsize=24)
                    workers.append(
                        threading.Thread(
                            target=self._capture_worker,
                            args=(rec, source_queues[label], block_frames, label),
                            daemon=True,
                            name=f"capture-{idx}-mic",
                        )
                    )

                for idx, spk_src in enumerate(loopback_sources):
                    rec = stack.enter_context(
                        spk_src.recorder(samplerate=self._sample_rate, channels=self._channels)
                    )
                    label = f"speaker:{idx}:{getattr(spk_src, 'name', 'unknown')}"
                    spk_labels.append(label)
                    source_queues[label] = queue.Queue(maxsize=24)
                    workers.append(
                        threading.Thread(
                            target=self._capture_worker,
                            args=(rec, source_queues[label], block_frames, label),
                            daemon=True,
                            name=f"capture-{idx}-speaker",
                        )
                    )

                wav = stack.enter_context(wave.open(str(self._output_path), "wb"))
                out_channels = 2 if self._debug_separate_tracks_lr else self._channels
                wav.setnchannels(out_channels)
                wav.setsampwidth(2)
                wav.setframerate(self._sample_rate)

                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="data discontinuity in recording",
                        category=runtime_warning_cls,
                    )

                    for worker in workers:
                        worker.start()

                    while self._running.is_set():
                        mic_chunks = self._collect_chunks_for_labels(source_queues, mic_labels)
                        spk_chunks = self._collect_chunks_for_labels(source_queues, spk_labels)

                        if not mic_chunks and not spk_chunks:
                            continue

                        min_len_candidates = [len(chunk) for chunk in [*mic_chunks, *spk_chunks] if len(chunk) > 0]
                        if not min_len_candidates:
                            continue

                        min_len = min(min_len_candidates)
                        if min_len == 0:
                            continue

                        if mic_chunks:
                            mic_mix = np.mean([chunk[:min_len] for chunk in mic_chunks], axis=0)
                        else:
                            mic_mix = np.zeros((min_len, self._channels), dtype=np.float32)

                        if spk_chunks:
                            spk_mix = np.mean([chunk[:min_len] for chunk in spk_chunks], axis=0)
                        else:
                            spk_mix = np.zeros((min_len, self._channels), dtype=np.float32)

                        weighted_mic = mic_mix * self._mic_gain
                        weighted_spk = spk_mix * self._speaker_gain

                        if self._debug_separate_tracks_lr:
                            mic_mono = self._to_mono(weighted_mic)
                            spk_mono = self._to_mono(weighted_spk)
                            mixed = np.column_stack((mic_mono, spk_mono))
                        else:
                            denom = 0.0
                            if self._capture_mic:
                                denom += self._mic_gain
                            if self._capture_speaker:
                                denom += self._speaker_gain
                            if denom <= 0.0:
                                denom = 1.0
                            mixed = (weighted_mic + weighted_spk) / denom

                        mixed = np.clip(mixed, -1.0, 1.0)
                        if callable(self._mixed_chunk_callback):
                            try:
                                self._mixed_chunk_callback(mixed)
                            except Exception:
                                logger.debug("Mixed chunk callback failed", exc_info=True)
                        pcm16 = (mixed * 32767.0).astype(np.int16)
                        wav.writeframes(pcm16.tobytes())

                        mic_rms = float(np.sqrt(np.mean(np.square(mic_mix))))
                        spk_rms = float(np.sqrt(np.mean(np.square(spk_mix))))
                        self._mic_level_acc += mic_rms
                        self._spk_level_acc += spk_rms
                        self._level_samples += 1

                for worker in workers:
                    worker.join(timeout=2.0)

            if self._dropped_mic_chunks or self._dropped_spk_chunks:
                logger.warning(
                    "Dropped chunks during recording - mic: %d, speaker: %d",
                    self._dropped_mic_chunks,
                    self._dropped_spk_chunks,
                )

            if self._level_samples > 0:
                avg_mic = self._mic_level_acc / self._level_samples
                avg_spk = self._spk_level_acc / self._level_samples
                logger.info("Average stream levels - mic: %.6f, speaker: %.6f", avg_mic, avg_spk)
                if avg_mic > 0.01 and avg_spk < 0.001:
                    logger.warning(
                        "Speaker capture level is very low compared to mic. Check default Windows output device and MeetingAi speaker gain."
                    )

            logger.info("Audio recording finished: %s", self._output_path)
        except Exception:
            logger.exception("Audio recording loop failed")
        finally:
            self._running.clear()
            self._mic_level_acc = 0.0
            self._spk_level_acc = 0.0
            self._level_samples = 0

    def _capture_worker(
        self,
        recorder: Any,
        out_queue: queue.Queue[np.ndarray],
        block_frames: int,
        label: str,
    ) -> None:
        while self._running.is_set():
            try:
                chunk = recorder.record(numframes=block_frames)
            except Exception:
                logger.exception("Capture worker failed for %s", label)
                return

            chunk = self._normalize_chunk(chunk)
            if chunk is None or len(chunk) == 0:
                continue

            try:
                out_queue.put_nowait(chunk)
            except queue.Full:
                try:
                    out_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    out_queue.put_nowait(chunk)
                except queue.Full:
                    pass

                if label.startswith("mic:"):
                    self._dropped_mic_chunks += 1
                else:
                    self._dropped_spk_chunks += 1

    def _normalize_chunk(self, chunk: Any) -> np.ndarray | None:
        if chunk is None:
            return None

        try:
            arr = np.asarray(chunk, dtype=np.float32)
        except Exception:
            logger.debug("Failed to convert audio chunk to float32", exc_info=True)
            return None

        if arr.size == 0:
            return None

        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)

        if arr.shape[1] < self._channels:
            pad = np.zeros((arr.shape[0], self._channels - arr.shape[1]), dtype=np.float32)
            arr = np.concatenate((arr, pad), axis=1)
        elif arr.shape[1] > self._channels:
            arr = arr[:, : self._channels]

        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        return np.array(arr, dtype=np.float32, copy=True, order="C")

    def _collect_chunks_for_labels(
        self,
        source_queues: dict[str, queue.Queue[np.ndarray]],
        labels: list[str],
    ) -> list[np.ndarray]:
        chunks: list[np.ndarray] = []
        for label in labels:
            q = source_queues.get(label)
            if q is None:
                continue
            try:
                chunks.append(q.get(timeout=0.2))
            except queue.Empty:
                continue
        return chunks

    def _resolve_microphones(self) -> list[Any]:
        microphones: list[Any] = []
        if self._mic_device_hints:
            all_mics = sc.all_microphones(include_loopback=False)
            for hint in self._mic_device_hints:
                candidate = self._match_device_by_hint(all_mics, hint)
                if candidate is not None:
                    microphones.append(candidate)
                else:
                    logger.warning("Configured microphone hint not found: %s", hint)

        if not microphones:
            default_mic = sc.default_microphone()
            if default_mic is not None:
                microphones.append(default_mic)

        return self._dedupe_devices(microphones)

    def _resolve_loopback_microphones(self) -> list[Any]:
        loopbacks: list[Any] = []

        if self._speaker_device_hints:
            all_speakers = sc.all_speakers()
            for hint in self._speaker_device_hints:
                spk = self._match_device_by_hint(all_speakers, hint)
                if spk is None:
                    logger.warning("Configured speaker source hint not found: %s", hint)
                    continue
                try:
                    loopbacks.append(self._get_loopback_microphone(spk))
                except Exception:
                    logger.warning("Could not derive loopback from speaker source: %s", hint)

        if not loopbacks:
            speaker = self._resolve_speaker()
            if speaker is not None:
                loopbacks.append(self._get_loopback_microphone(speaker))

        return self._dedupe_devices(loopbacks)

    def _get_loopback_microphone(self, speaker: Any) -> Any:
        speaker_name = str(getattr(speaker, "name", "")).strip()
        speaker_id = str(getattr(speaker, "id", "")).strip()

        exact_matches: list[Any] = []
        partial_matches: list[Any] = []
        generic_loopbacks: list[Any] = []
        all_loopbacks: list[Any] = []

        try:
            for mic in sc.all_microphones(include_loopback=True):
                if not self._is_loopback_microphone(mic):
                    continue

                all_loopbacks.append(mic)

                mic_name = str(getattr(mic, "name", "")).lower()
                mic_id = str(getattr(mic, "id", "")).lower()

                if speaker_id and speaker_id.lower() and speaker_id.lower() in mic_id:
                    exact_matches.append(mic)
                    continue

                if speaker_name and speaker_name.lower():
                    if mic_name == speaker_name.lower() or mic_name.startswith(speaker_name.lower()):
                        exact_matches.append(mic)
                        continue
                    if speaker_name.lower() in mic_name:
                        partial_matches.append(mic)
                        continue

                if "loopback" in mic_name:
                    generic_loopbacks.append(mic)
        except Exception:
            logger.debug("Loopback microphone scan failed", exc_info=True)

        if exact_matches:
            return exact_matches[0]
        if partial_matches:
            return partial_matches[0]
        if generic_loopbacks:
            return generic_loopbacks[0]
        if all_loopbacks:
            return all_loopbacks[0]

        raise RuntimeError(
            "Unable to find a loopback recording device. Verify Windows output device and soundcard loopback support."
        )

    def _is_loopback_microphone(self, mic: Any) -> bool:
        try:
            is_loopback = getattr(mic, "isloopback", None)
            if is_loopback is not None:
                return bool(is_loopback)
        except Exception:
            pass

        name = str(getattr(mic, "name", "")).lower()
        dev_id = str(getattr(mic, "id", "")).lower()
        return ("loopback" in name) or ("loopback" in dev_id)

    def _resolve_speaker(self) -> Any:
        return sc.default_speaker()

    def _match_device_by_hint(self, devices: list[Any], hint: str) -> Any | None:
        target = hint.strip().lower()
        if not target:
            return None

        exact_name: Any | None = None
        partial_name: Any | None = None
        partial_id: Any | None = None

        for dev in devices:
            name = str(getattr(dev, "name", "")).strip().lower()
            dev_id = str(getattr(dev, "id", "")).strip().lower()
            if not name and not dev_id:
                continue

            if target == name or target == dev_id:
                return dev
            if target in name and partial_name is None:
                partial_name = dev
            if target in dev_id and partial_id is None:
                partial_id = dev

            if exact_name is None and name.startswith(target):
                exact_name = dev

        return exact_name or partial_name or partial_id

    def _dedupe_devices(self, devices: list[Any]) -> list[Any]:
        unique: list[Any] = []
        seen: set[str] = set()
        for dev in devices:
            key = f"{getattr(dev, 'id', '')}|{getattr(dev, 'name', '')}"
            if key in seen:
                continue
            seen.add(key)
            unique.append(dev)
        return unique

    def _to_mono(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.ndim == 1:
            return chunk
        if chunk.shape[1] == 1:
            return chunk[:, 0]
        return np.mean(chunk, axis=1)
