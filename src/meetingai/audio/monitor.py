import logging
import importlib
import importlib.util
import warnings
import threading
import time
from collections.abc import Callable
from pathlib import Path

from meetingai.config.models import TriggerConfig
from meetingai.audio.devices import get_audio_device_names

logger = logging.getLogger(__name__)


def _enum_value(value: object, default: int = 1) -> int:
    if value is None:
        return default

    try:
        return int(value)  # Works for int-like values.
    except Exception:
        pass

    # pycaw may return enum objects with .value or .value__.
    for attr in ("value", "value__"):
        raw = getattr(value, attr, None)
        if raw is not None:
            try:
                return int(raw)
            except Exception:
                continue

    return default


def _is_capture_flow(value: object) -> bool:
    text = str(value).lower()
    if "capture" in text:
        return True
    return _enum_value(value, default=-1) == 1


def _normalize_text(value: object) -> str:
    return str(value or "").strip().lower()


def _device_matches_keywords(device_name: str, keywords: set[str]) -> bool:
    norm_name = _normalize_text(device_name)
    if not norm_name or not keywords:
        return False
    return any((keyword in norm_name) or (norm_name in keyword) for keyword in keywords)


def _get_device_display_name(device: object) -> str:
    for attr in ("FriendlyName", "name", "id"):
        value = getattr(device, attr, None)
        norm = str(value or "").strip()
        if norm:
            return norm
    return ""

class MicUsageMonitor:
    def __init__(self, trigger: TriggerConfig, poll_interval_seconds: float = 2.0) -> None:
        self._trigger = trigger
        self._poll_interval_seconds = poll_interval_seconds
        self._on_start: Callable[[str], None] | None = None
        self._on_stop: Callable[[], None] | None = None
        self._running = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False
        self._active_app_name = ""
        self._active_process_name = ""
        self._last_active_processes: set[str] = set()
        self._last_seen_active_ts = 0.0
        self._backend_available = self._check_backend_availability()
        self._specific_mic_empty_logged = False
        self._specific_mic_unavailable_signature = ""
        self._specific_mic_fallback_signature = ""
        self._specific_mic_generic_fallback_signature = ""

    def set_callbacks(self, on_start: Callable[[str], None], on_stop: Callable[[], None]) -> None:
        self._on_start = on_start
        self._on_stop = on_stop

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._running.set()
        self._thread = threading.Thread(target=self._run, daemon=True, name="mic-monitor")
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
            return
        self._paused.clear()

    def _run(self) -> None:
        if not self._backend_available:
            logger.warning(
                "MicUsageMonitor backend unavailable. Install pycaw and comtypes for Core Audio capture-session detection."
            )

        while self._running.is_set():
            if self._paused.is_set():
                time.sleep(0.2)
                continue

            active_processes = self._get_active_mic_processes()
            now = time.time()

            if not self._active:
                if active_processes:
                    process_name = self._select_trigger_process(active_processes)
                    app_name = Path(process_name).stem or process_name
                    self._last_seen_active_ts = now
                    self._active = True
                    self._active_process_name = process_name
                    self._active_app_name = app_name
                    logger.info("Monitor start trigger for process=%s app=%s", process_name, app_name)
                    if self._on_start:
                        self._on_start(app_name)
            else:
                # Keep recording only while the original triggering process remains active.
                if self._active_process_name in active_processes:
                    self._last_seen_active_ts = now
                else:
                    elapsed = now - self._last_seen_active_ts
                    if elapsed >= self._trigger.stop_grace_seconds:
                        self._active = False
                        self._active_process_name = ""
                        logger.info("Monitor stop trigger after %.1f seconds", elapsed)
                        if self._on_stop:
                            self._on_stop()

            self._last_active_processes = set(active_processes)

            time.sleep(self._poll_interval_seconds)

    def _select_trigger_process(self, active_processes: set[str]) -> str:
        if not active_processes:
            return "unknown"

        # In specific_mic mode, prefer newly appeared process to better represent
        # the process that initiated microphone use.
        if self._trigger.mode == "specific_mic":
            newly_started = active_processes - self._last_active_processes
            if newly_started:
                return sorted(newly_started)[0]

        return sorted(active_processes)[0]

    def _check_backend_availability(self) -> bool:
        # Use find_spec to avoid importing comtypes/pycaw on the main thread,
        # which can trigger COM apartment conflicts during app startup.
        return (
            importlib.util.find_spec("pycaw.pycaw") is not None
            and importlib.util.find_spec("comtypes") is not None
        )

    def _get_active_mic_processes(self) -> set[str]:
        if self._trigger.mode == "manual_only":
            return set()

        sessions_with_device = self._get_active_capture_sessions_with_device()
        sessions = {proc for proc, _device_name in sessions_with_device}

        selected = {p.lower() for p in self._trigger.selected_apps}
        selected_mic_keywords = {_normalize_text(item) for item in self._trigger.selected_mic_devices if _normalize_text(item)}

        if self._trigger.mode == "specific_mic":
            if not selected_mic_keywords:
                if not self._specific_mic_empty_logged:
                    logger.info(
                        "specific_mic trigger mode active, but no microphone sources are selected in Audio settings; monitoring will not auto-start recording"
                    )
                    self._specific_mic_empty_logged = True
                self._specific_mic_unavailable_signature = ""
                return set()

            self._specific_mic_empty_logged = False
            available_devices = self._get_available_capture_device_names()
            has_any_matching_device = any(
                _device_matches_keywords(device_name, selected_mic_keywords)
                for device_name in available_devices
            )
            if not has_any_matching_device:
                signature = "|".join(sorted(selected_mic_keywords)) + "::" + "|".join(sorted(available_devices))
                if signature != self._specific_mic_unavailable_signature:
                    logger.info(
                        "specific_mic trigger is idle because selected microphone sources are unavailable. selected=%s available=%s",
                        sorted(selected_mic_keywords),
                        sorted(available_devices),
                    )
                    self._specific_mic_unavailable_signature = signature
                return set()

            self._specific_mic_unavailable_signature = ""
            matched_processes = {
                proc_name
                for proc_name, device_name in sessions_with_device
                if _device_matches_keywords(device_name, selected_mic_keywords)
            }
            if matched_processes:
                self._specific_mic_fallback_signature = ""
                self._specific_mic_generic_fallback_signature = ""
                return matched_processes

            # Some drivers/virtual microphones do not provide reliable per-device
            # capture-session mapping. Fall back to active audio sessions so
            # specific_mic mode can still trigger when the chosen device is available.
            generic_sessions = self._get_active_audio_session_processes()
            if generic_sessions:
                if selected:
                    fallback_sessions = {name for name in generic_sessions if name in selected}
                    if not fallback_sessions:
                        signature = "|".join(sorted(generic_sessions))
                        if signature != self._specific_mic_generic_fallback_signature:
                            logger.info(
                                "specific_mic generic fallback skipped because no active sessions match selected_apps allowlist. sessions=%s selected_apps=%s",
                                sorted(generic_sessions),
                                sorted(selected),
                            )
                            self._specific_mic_generic_fallback_signature = signature
                        self._specific_mic_fallback_signature = ""
                        return set()
                else:
                    fallback_sessions = generic_sessions

                if fallback_sessions:
                    signature = "|".join(sorted(fallback_sessions))
                    if signature != self._specific_mic_generic_fallback_signature:
                        logger.info(
                            "specific_mic falling back to active audio sessions because device-session mapping is unavailable. sessions=%s",
                            sorted(fallback_sessions),
                        )
                        self._specific_mic_generic_fallback_signature = signature
                    self._specific_mic_fallback_signature = ""
                    return fallback_sessions

            signature = "|".join(sorted(selected_mic_keywords))
            if signature != self._specific_mic_fallback_signature:
                logger.info(
                    "specific_mic matched selected devices but no mapped capture-session process is active yet. selected=%s",
                    sorted(selected_mic_keywords),
                )
                self._specific_mic_fallback_signature = signature
            self._specific_mic_generic_fallback_signature = ""
            return set()

        if self._trigger.mode == "selected_apps":
            # Some Windows stacks do not expose capture sessions consistently.
            # Fallback to active audio sessions while still filtering by selected apps.
            if not sessions:
                sessions = self._get_active_audio_session_processes()

            if not sessions:
                return set()

            filtered = {name for name in sessions if name in selected}
            if not filtered:
                return set()

            # Remove stale sessions whose process is no longer running.
            running_selected = self._get_running_selected_processes()
            if running_selected:
                filtered = filtered & running_selected

            return filtered

        if not sessions:
            sessions = self._get_active_audio_session_processes()

        if not sessions:
            return set()

        return sessions

    def _get_active_capture_sessions_with_device(self) -> set[tuple[str, str]]:
        if not self._backend_available:
            return set()

        sessions_with_device: set[tuple[str, str]] = set()
        try:
            pycaw_mod = importlib.import_module("pycaw.pycaw")
            audio_utils = getattr(pycaw_mod, "AudioUtilities")

            with warnings.catch_warnings():
                # Some endpoints expose incomplete properties and pycaw warns while probing.
                # This is expected on certain drivers and does not affect session detection.
                warnings.filterwarnings(
                    "ignore",
                    message=r"COMError attempting to get property .* from device",
                    category=UserWarning,
                )
                devices = audio_utils.GetAllDevices()
            for device in devices:
                data_flow = getattr(device, "data_flow", None)
                state = _enum_value(getattr(device, "state", None), default=1)

                # Capture endpoints only; state=1 means active.
                is_capture = _is_capture_flow(data_flow)
                if not is_capture or state != 1:
                    continue

                device_name = _get_device_display_name(device)

                try:
                    sessions = audio_utils.GetDeviceSessions(device.id)
                except Exception:
                    continue

                for session in sessions:
                    proc = getattr(session, "Process", None)
                    if proc is None:
                        continue

                    proc_name = ""
                    try:
                        proc_name = (proc.name() or "").strip().lower()
                    except Exception:
                        proc_name = ""

                    if proc_name:
                        sessions_with_device.add((proc_name, device_name))
        except Exception:
            logger.debug("Failed to query capture sessions via Core Audio", exc_info=True)

        return sessions_with_device

    def _get_available_capture_device_names(self) -> set[str]:
        mic_names, _speaker_names = get_audio_device_names()
        return {_normalize_text(name) for name in mic_names if _normalize_text(name)}

    def _get_active_audio_session_processes(self) -> set[str]:
        if not self._backend_available:
            return set()

        processes: set[str] = set()
        try:
            pycaw_mod = importlib.import_module("pycaw.pycaw")
            audio_utils = getattr(pycaw_mod, "AudioUtilities")

            for session in audio_utils.GetAllSessions():
                proc = getattr(session, "Process", None)
                if proc is None:
                    continue

                state = getattr(session, "State", None)
                # Active state is usually 1 in Core Audio session state enum.
                if state not in (None, 1):
                    continue

                try:
                    proc_name = (proc.name() or "").strip().lower()
                except Exception:
                    proc_name = ""

                if proc_name:
                    processes.add(proc_name)
        except Exception:
            logger.debug("Fallback audio-session query failed", exc_info=True)

        return processes

    def _get_running_selected_processes(self) -> set[str]:
        try:
            psutil_mod = importlib.import_module("psutil")
        except ImportError:
            return set()

        selected = {p.strip().lower() for p in self._trigger.selected_apps if p.strip()}
        found: set[str] = set()

        try:
            for proc in psutil_mod.process_iter(["name"]):
                name = (proc.info.get("name") or "").strip().lower()
                if name and name in selected:
                    found.add(name)
        except Exception:
            logger.debug("Selected-app running-process check failed", exc_info=True)

        return found

