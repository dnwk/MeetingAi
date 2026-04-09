import sys

from meetingai.core.runtime_paths import ensure_bundled_ffmpeg_in_path


def main() -> None:
    argv = sys.argv[1:]

    if argv and argv[0] == "--settings-worker":
        from meetingai.services.settings_worker import main as settings_worker_main

        raise SystemExit(settings_worker_main(argv[1:]))

    ensure_bundled_ffmpeg_in_path()
    from meetingai.app import MeetingAiApplication

    app = MeetingAiApplication()
    app.run()


if __name__ == "__main__":
    main()
