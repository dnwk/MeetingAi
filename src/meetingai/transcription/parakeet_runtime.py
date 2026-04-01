import logging
import os
import warnings


def prepare_parakeet_runtime() -> None:
    # Silence noisy startup chatter while preserving MeetingAi logs.
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "16")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TQDM_DISABLE", "1")

    logging.getLogger("nemo").setLevel(logging.ERROR)
    logging.getLogger("nemo_logger").setLevel(logging.ERROR)
    logging.getLogger("lhotse").setLevel(logging.ERROR)

    warnings.filterwarnings(
        "ignore",
        message="Couldn't find ffmpeg or avconv - defaulting to ffmpeg, but may not work",
        category=RuntimeWarning,
        module="pydub.utils",
    )
