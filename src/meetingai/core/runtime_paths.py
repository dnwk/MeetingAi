import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def ensure_bundled_ffmpeg_in_path() -> None:
    """Prepend bundled ffmpeg directories to PATH when they exist."""
    project_root = Path(__file__).resolve().parents[3]
    candidate_dirs = [
        project_root / "bin",
        project_root / "ffmpeg" / "bin",
        project_root / "ffmpeg",
    ]

    existing = [str(path) for path in candidate_dirs if path.exists() and path.is_dir()]
    if not existing:
        return

    current_path = os.environ.get("PATH", "")
    current_parts = current_path.split(os.pathsep) if current_path else []
    current_lower = {part.lower() for part in current_parts}

    to_add = [part for part in existing if part.lower() not in current_lower]
    if not to_add:
        return

    os.environ["PATH"] = os.pathsep.join(to_add + current_parts)
    logger.info("Bundled ffmpeg path(s) added: %s", ", ".join(to_add))
