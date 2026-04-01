import logging
import importlib
import importlib.util
import threading
import time
from collections.abc import Callable
from pathlib import Path

from meetingai.config.models import TriggerConfig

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
        self._last_seen_active_ts = 0.0
        self._backend_available = self._check_backend_availability()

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
            active_stems = {Path(name).stem for name in active_processes}
            now = time.time()

            if not self._active:
                if active_stems:
                    app_name = sorted(active_stems)[0]
                    self._last_seen_active_ts = now
                    self._active = True
                    self._active_app_name = app_name
                    logger.info("Monitor start trigger for %s", app_name)
                    if self._on_start:
                        self._on_start(app_name)
            else:
                # Keep recording only while the original triggering app remains active.
                if self._active_app_name in active_stems:
                    self._last_seen_active_ts = now
                else:
                    elapsed = now - self._last_seen_active_ts
                    if elapsed >= self._trigger.stop_grace_seconds:
                        self._active = False
                        logger.info("Monitor stop trigger after %.1f seconds", elapsed)
                        if self._on_stop:
                            self._on_stop()

            time.sleep(self._poll_interval_seconds)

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

        sessions = self._get_active_capture_session_processes()

        selected = {p.lower() for p in self._trigger.selected_apps}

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

    def _get_active_capture_session_processes(self) -> set[str]:
        if not self._backend_available:
            return set()

        processes: set[str] = set()
        try:
            pycaw_mod = importlib.import_module("pycaw.pycaw")
            audio_utils = getattr(pycaw_mod, "AudioUtilities")

            devices = audio_utils.GetAllDevices()
            for device in devices:
                data_flow = getattr(device, "data_flow", None)
                state = _enum_value(getattr(device, "state", None), default=1)

                # Capture endpoints only; state=1 means active.
                is_capture = _is_capture_flow(data_flow)
                if not is_capture or state != 1:
                    continue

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
                        processes.add(proc_name)
        except Exception:
            logger.debug("Failed to query capture sessions via Core Audio", exc_info=True)

        return processes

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

