import logging
import os
import sys
import threading
from pathlib import Path


def configure_logging() -> None:
    appdata = os.getenv("APPDATA", str(Path.home()))
    log_dir = Path(appdata) / "MeetingAi" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "meetingai.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    # Keep external framework startup logs from overwhelming runtime diagnostics.
    noisy_loggers = [
        "matplotlib",
        "matplotlib.font_manager",
        "numexpr",
        "numexpr.utils",
        "nv_one_logger",
        "pydub",
        "pydub.utils",
    ]
    for name in noisy_loggers:
        logging.getLogger(name).setLevel(logging.WARNING)

    def _handle_uncaught(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        logging.getLogger("meetingai").exception("Uncaught exception", exc_info=(exc_type, exc, tb))

    def _handle_thread_exception(args: threading.ExceptHookArgs) -> None:
        logging.getLogger("meetingai").exception(
            "Uncaught thread exception in %s",
            getattr(args.thread, "name", "unknown"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _handle_uncaught
    threading.excepthook = _handle_thread_exception
