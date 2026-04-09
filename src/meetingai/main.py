import os
import sys
from typing import cast

from meetingai.core.runtime_paths import ensure_bundled_ffmpeg_in_path


def _raw_windows_command_line() -> str:
    if os.name != "nt":
        return ""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCommandLineW.restype = ctypes.c_wchar_p
        cmdline = cast(str, kernel32.GetCommandLineW())
        return cmdline or ""
    except Exception:
        return ""


def main() -> None:
    argv = sys.argv[1:]
    raw_cmdline = _raw_windows_command_line().lower()

    is_settings_worker = (
        os.environ.get("MEETINGAI_SETTINGS_WORKER", "") == "1"
        or os.environ.get("MEETINGAI_RUN_MODE", "").strip().lower() == "settings_worker"
        or "--settings-worker" in argv
        or " --settings-worker" in raw_cmdline
    )

    if is_settings_worker:
        from meetingai.services.settings_worker import main as settings_worker_main

        filtered_argv = [arg for arg in argv if arg != "--settings-worker"]
        raise SystemExit(settings_worker_main(filtered_argv))

    ensure_bundled_ffmpeg_in_path()
    from meetingai.app import MeetingAiApplication

    app = MeetingAiApplication()
    app.run()


if __name__ == "__main__":
    main()
