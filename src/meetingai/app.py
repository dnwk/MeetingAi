import logging
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw
import pystray

from meetingai.audio.monitor import MicUsageMonitor
from meetingai.config.models import AppConfig
from meetingai.audio.recorder import DualAudioRecorder
from meetingai.config.service import ConfigService
from meetingai.core.logging import configure_logging
from meetingai.core.state import AppState, RuntimeStatus
from meetingai.services.live_captions import LiveCaptionService
from meetingai.services.pipeline import ProcessingPipeline
from meetingai.summary.ollama_runtime import ensure_ollama_running

logger = logging.getLogger(__name__)


def _post_process_session_worker(
    config_payload: dict,
    app_name: str,
    started_at_iso: str,
    ended_at_iso: str,
    audio_path_str: str,
    live_transcript: str,
) -> None:
    configure_logging()
    worker_logger = logging.getLogger(__name__)
    try:
        cfg = AppConfig.from_dict(config_payload)
        pipeline = ProcessingPipeline(cfg)
        pipeline.process_session(
            app_name=app_name,
            started_at=datetime.fromisoformat(started_at_iso),
            ended_at=datetime.fromisoformat(ended_at_iso),
            audio_file=Path(audio_path_str),
            precomputed_transcript=live_transcript,
        )
        worker_logger.info("Post-processing completed for audio: %s", audio_path_str)
    except Exception:
        worker_logger.exception("Post-processing worker failed for audio: %s", audio_path_str)


class MeetingAiApplication:
    def __init__(self) -> None:
        configure_logging()

        self._config_service = ConfigService()
        self._config = self._config_service.load()
        self._sync_specific_mic_trigger_devices()
        self._status = RuntimeStatus()

        self._monitor = MicUsageMonitor(self._config.trigger)
        self._monitor.set_callbacks(self._handle_monitor_start, self._handle_monitor_stop)

        self._recorder = DualAudioRecorder(
            sample_rate=self._config.recording.sample_rate,
            channels=self._config.recording.channels,
            capture_mic=self._config.recording.capture_mic,
            capture_speaker=self._config.recording.capture_speaker,
            debug_separate_tracks_lr=self._config.recording.debug_separate_tracks_lr,
            mic_gain=self._config.recording.mic_gain,
            speaker_gain=self._config.recording.speaker_gain,
            mic_device_hints=self._config.recording.mic_device_hints,
            speaker_device_hints=self._config.recording.speaker_device_hints,
        )
        self._pipeline = ProcessingPipeline(self._config)

        self._active_app_name = ""
        self._started_at: Optional[datetime] = None
        self._audio_path: Optional[Path] = None
        self._settings_lock = threading.Lock()
        self._settings_open = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._icon: Optional[pystray.Icon] = None
        self._live_caption_service: Optional[LiveCaptionService] = None
        self._post_process_processes: list[mp.Process] = []

    def _sync_specific_mic_trigger_devices(self) -> None:
        # specific_mic mode is sourced from Audio-tab microphone selections.
        self._config.trigger.selected_mic_devices = [
            item.strip()
            for item in self._config.recording.mic_device_hints
            if item.strip()
        ]

    def run(self) -> None:
        if self._config.summary.enabled and self._config.summary.engine.strip().lower() == "ollama":
            ensure_ollama_running(self._config.summary.ollama_endpoint)

        self._status.set_state(AppState.MONITORING, "Monitoring active")
        if self._config.monitoring_enabled:
            self._monitor.start()

        self._icon = pystray.Icon("MeetingAi", self._create_icon(is_recording=False), "MeetingAi", self._build_menu())
        self._icon.run()

    def _create_icon(self, is_recording: bool) -> Image.Image:
        image = Image.new("RGB", (64, 64), "#12343b")
        draw = ImageDraw.Draw(image)
        fill_color = "#c1121f" if is_recording else "#2d6a4f"
        draw.ellipse((12, 12, 52, 52), fill=fill_color)
        draw.rectangle((28, 18, 36, 46), fill="#f8f9fa")
        return image

    def _update_tray_icon(self, is_recording: bool, title: str | None = None) -> None:
        if self._icon is None:
            return

        self._icon.icon = self._create_icon(is_recording=is_recording)
        self._icon.title = title or ("MeetingAi - Recording" if is_recording else "MeetingAi - Idle")

    def _build_menu(self) -> pystray.Menu:
        return pystray.Menu(
            pystray.MenuItem("Settings", self._open_settings),
            pystray.MenuItem("Enable Monitoring", self._enable_monitoring),
            pystray.MenuItem("Disable Monitoring", self._disable_monitoring),
            pystray.MenuItem("Start Recording Now", self._manual_start),
            pystray.MenuItem("Stop Recording", self._manual_stop),
            pystray.MenuItem("Quit", self._quit),
        )

    def _handle_monitor_start(self, app_name: str) -> None:
        if self._settings_open.is_set():
            logger.debug("Ignoring monitor start while settings dialog is open")
            return

        with self._lifecycle_lock:
            try:
                self._prune_post_process_processes()
                if self._status.state == AppState.RECORDING:
                    return

                self._active_app_name = app_name
                self._started_at = datetime.now()
                self._audio_path = self._pipeline.build_audio_path(app_name)

                if self._config.transcription.live_captions_enabled:
                    try:
                        self._live_caption_service = LiveCaptionService(
                            self._config.transcription,
                            sample_rate=self._config.recording.sample_rate,
                        )
                        self._live_caption_service.start()
                        self._recorder.set_mixed_chunk_callback(self._live_caption_service.push_mixed_chunk)
                    except Exception:
                        self._live_caption_service = None
                        logger.exception("Failed to start live captions")
                else:
                    self._live_caption_service = None
                    self._recorder.set_mixed_chunk_callback(None)

                self._recorder.start(self._audio_path)
                self._status.set_state(AppState.RECORDING, f"Recording: {app_name}")
                self._update_tray_icon(is_recording=True, title=f"MeetingAi - Recording ({app_name})")
                logger.info("Recording started for app: %s", app_name)
            except Exception:
                self._status.set_state(AppState.ERROR, "Failed to start recording")
                self._update_tray_icon(is_recording=False, title="MeetingAi - Error")
                logger.exception("Unhandled exception while starting recording")

    def _handle_monitor_stop(self) -> None:
        if self._settings_open.is_set():
            logger.debug("Ignoring monitor stop while settings dialog is open")
            return

        with self._lifecycle_lock:
            try:
                if self._status.state != AppState.RECORDING:
                    return

                ended_at = datetime.now()
                started_at = self._started_at
                app_name = self._active_app_name or "meeting"
                live_caption_service = self._live_caption_service
                self._live_caption_service = None

                self._status.set_state(AppState.PROCESSING, "Stopping live captions...")
                self._update_tray_icon(is_recording=False, title="MeetingAi - Processing")
                thread = threading.Thread(
                    target=self._stop_and_process_async,
                    args=(app_name, started_at, ended_at, live_caption_service),
                    daemon=True,
                    name="stop-and-process",
                )
                thread.start()
            except Exception:
                self._status.set_state(AppState.ERROR, "Failed while stopping recording")
                self._update_tray_icon(is_recording=False, title="MeetingAi - Error")
                logger.exception("Unhandled exception while stopping recording")

    def _stop_and_process_async(
        self,
        app_name: str,
        started_at: Optional[datetime],
        ended_at: datetime,
        live_caption_service: Optional[LiveCaptionService],
    ) -> None:
        try:
            output_audio = self._recorder.stop()
            self._recorder.set_mixed_chunk_callback(None)

            live_transcript = ""
            if live_caption_service is not None:
                try:
                    live_transcript = live_caption_service.stop()
                except Exception:
                    logger.exception("Failed to stop live captions")

            if not output_audio or not started_at:
                self._status.set_state(AppState.ERROR, "Recorder stopped without output")
                self._update_tray_icon(is_recording=False, title="MeetingAi - Error")
                return

            logger.info("Starting post-processing for audio: %s", output_audio)

            self._start_post_process_process(
                app_name=app_name,
                started_at=started_at,
                ended_at=ended_at,
                audio_path=output_audio,
                live_transcript=live_transcript,
            )

            if self._config.monitoring_enabled:
                self._status.set_state(AppState.MONITORING, "Monitoring active (post-processing in background)")
                self._update_tray_icon(is_recording=False, title="MeetingAi - Monitoring")
            else:
                self._status.set_state(AppState.DISABLED, "Monitoring disabled (post-processing in background)")
                self._update_tray_icon(is_recording=False, title="MeetingAi - Disabled")
        except Exception:
            self._status.set_state(AppState.ERROR, "Failed while stopping recording")
            self._update_tray_icon(is_recording=False, title="MeetingAi - Error")
            logger.exception("Unhandled exception during stop/finalize")

    def _start_post_process_process(
        self,
        app_name: str,
        started_at: datetime,
        ended_at: datetime,
        audio_path: Path,
        live_transcript: str,
    ) -> None:
        self._prune_post_process_processes()
        proc = mp.Process(
            target=_post_process_session_worker,
            args=(
                self._config.to_dict(),
                app_name,
                started_at.isoformat(timespec="seconds"),
                ended_at.isoformat(timespec="seconds"),
                str(audio_path),
                live_transcript,
            ),
            daemon=True,
            name="meetingai-post-process",
        )
        proc.start()
        self._post_process_processes.append(proc)
        logger.info("Post-processing dispatched to process pid=%s for audio: %s", proc.pid, audio_path)

    def _prune_post_process_processes(self) -> None:
        alive: list[mp.Process] = []
        for proc in self._post_process_processes:
            if proc.is_alive():
                alive.append(proc)
        self._post_process_processes = alive

    def _enable_monitoring(self, icon: object, item: object) -> None:
        self._config.monitoring_enabled = True
        self._config_service.save(self._config)
        self._monitor.start()
        self._status.set_state(AppState.MONITORING, "Monitoring active")
        self._update_tray_icon(is_recording=False, title="MeetingAi - Monitoring")

    def _disable_monitoring(self, icon: object, item: object) -> None:
        self._config.monitoring_enabled = False
        self._config_service.save(self._config)
        self._monitor.stop()
        self._status.set_state(AppState.DISABLED, "Monitoring disabled")
        self._update_tray_icon(is_recording=False, title="MeetingAi - Disabled")

    def _manual_start(self, icon: object, item: object) -> None:
        if self._status.state == AppState.RECORDING:
            logger.info("Manual start ignored: already recording")
            return
        self._handle_monitor_start("manual")

    def _manual_stop(self, icon: object, item: object) -> None:
        if self._status.state != AppState.RECORDING:
            logger.info("Manual stop ignored: not recording")
            return
        self._handle_monitor_stop()

    def _open_settings(self, icon: object, item: object) -> None:
        if self._status.state == AppState.RECORDING:
            logger.info("Settings dialog is blocked while recording")
            return

        if not self._settings_lock.acquire(blocking=False):
            logger.info("Settings dialog is already open")
            return

        self._settings_open.set()
        self._monitor.set_paused(True)
        try:
            with tempfile.TemporaryDirectory(prefix="meetingai-settings-") as temp_dir:
                input_path = Path(temp_dir) / "settings_input.json"
                output_path = Path(temp_dir) / "settings_output.json"

                with input_path.open("w", encoding="utf-8") as f:
                    json.dump(self._config.to_dict(), f, indent=2)

                if getattr(sys, "frozen", False):
                    # In packaged builds sys.executable is MeetingAi.exe. Invoke a dedicated
                    # worker mode so we do not start a second tray app instance.
                    cmd = [
                        sys.executable,
                        "--settings-worker",
                        "--input",
                        str(input_path),
                        "--output",
                        str(output_path),
                    ]
                    worker_env = dict(os.environ)
                    worker_env["MEETINGAI_SETTINGS_WORKER"] = "1"
                    worker_env["MEETINGAI_RUN_MODE"] = "settings_worker"
                else:
                    cmd = [
                        sys.executable,
                        "-m",
                        "meetingai.services.settings_worker",
                        "--input",
                        str(input_path),
                        "--output",
                        str(output_path),
                    ]
                    worker_env = None

                result = subprocess.run(cmd, check=False, env=worker_env)
                if result.returncode != 0:
                    logger.warning("Settings worker exited with code %s", result.returncode)
                    return

                if not output_path.exists():
                    return

                with output_path.open("r", encoding="utf-8") as f:
                    payload = json.load(f)

                updated_config = AppConfig.from_dict(payload)
                self._apply_updated_config(updated_config)
        finally:
            self._monitor.set_paused(False)
            self._settings_open.clear()
            self._settings_lock.release()

    def _apply_updated_config(self, updated_config: AppConfig) -> None:
        was_monitoring = self._config.monitoring_enabled

        self._monitor.stop()

        self._config = updated_config
        self._sync_specific_mic_trigger_devices()
        self._config_service.save(self._config)

        self._monitor = MicUsageMonitor(self._config.trigger)
        self._monitor.set_callbacks(self._handle_monitor_start, self._handle_monitor_stop)

        self._recorder = DualAudioRecorder(
            sample_rate=self._config.recording.sample_rate,
            channels=self._config.recording.channels,
            capture_mic=self._config.recording.capture_mic,
            capture_speaker=self._config.recording.capture_speaker,
            debug_separate_tracks_lr=self._config.recording.debug_separate_tracks_lr,
            mic_gain=self._config.recording.mic_gain,
            speaker_gain=self._config.recording.speaker_gain,
            mic_device_hints=self._config.recording.mic_device_hints,
            speaker_device_hints=self._config.recording.speaker_device_hints,
        )
        self._pipeline = ProcessingPipeline(self._config)

        if self._config.monitoring_enabled and was_monitoring:
            self._monitor.start()

        logger.info("Settings updated and applied")

    def _quit(self, icon: object, item: object) -> None:
        stop_fn = getattr(icon, "stop", None)
        if callable(stop_fn):
            stop_fn()

        def shutdown_worker() -> None:
            try:
                self._monitor.stop()
                if self._live_caption_service is not None:
                    try:
                        self._live_caption_service.stop()
                    except Exception:
                        logger.debug("Live caption stop during shutdown failed", exc_info=True)
                    self._live_caption_service = None
                if self._status.state == AppState.RECORDING:
                    self._recorder.stop()
            except Exception:
                logger.exception("Shutdown cleanup failed")

        threading.Thread(target=shutdown_worker, daemon=True, name="shutdown-cleanup").start()
