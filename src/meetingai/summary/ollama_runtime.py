import logging
import subprocess
import time
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)


def _is_local_endpoint(endpoint: str) -> bool:
    try:
        parsed = urlparse(endpoint)
    except Exception:
        return False

    host = (parsed.hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def is_ollama_healthy(endpoint: str, timeout: float = 1.5) -> bool:
    url = f"{endpoint.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


def ensure_ollama_running(endpoint: str, wait_seconds: float = 8.0) -> bool:
    if is_ollama_healthy(endpoint):
        return True

    if not _is_local_endpoint(endpoint):
        logger.warning("Ollama endpoint is not local and is unreachable: %s", endpoint)
        return False

    try:
        creationflags = 0
        if hasattr(subprocess, "DETACHED_PROCESS"):
            creationflags |= int(getattr(subprocess, "DETACHED_PROCESS"))
        if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            creationflags |= int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP"))

        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        logger.info("Started local ollama service process")
    except FileNotFoundError:
        logger.warning("Could not start Ollama automatically: 'ollama' command not found")
        return False
    except Exception:
        logger.exception("Could not start Ollama automatically")
        return False

    deadline = time.time() + max(1.0, wait_seconds)
    while time.time() < deadline:
        if is_ollama_healthy(endpoint, timeout=1.0):
            logger.info("Ollama service is ready at %s", endpoint)
            return True
        time.sleep(0.4)

    logger.warning("Ollama did not become ready within %.1f seconds", wait_seconds)
    return False
