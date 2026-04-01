from meetingai.core.runtime_paths import ensure_bundled_ffmpeg_in_path


def main() -> None:
    ensure_bundled_ffmpeg_in_path()
    from meetingai.app import MeetingAiApplication

    app = MeetingAiApplication()
    app.run()


if __name__ == "__main__":
    main()
