import requests

from meetingai.config.models import SummaryConfig
from meetingai.summary.base import SummaryEngine


class OllamaSummaryEngine(SummaryEngine):
    def __init__(self, config: SummaryConfig) -> None:
        self._config = config

    def summarize(self, transcript: str) -> str:
        prompt = (
            "You are a meeting assistant. Summarize the meeting transcript in this format:\n"
            "1. Key decisions\n2. Action items with owners if available\n"
            "3. Risks or blockers\n4. Short recap\n\n"
            f"Transcript:\n{transcript}\n"
        )

        response = requests.post(
            f"{self._config.ollama_endpoint.rstrip('/')}/api/generate",
            json={
                "model": self._config.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self._config.temperature,
                    "num_ctx": self._config.context_window,
                    "num_predict": self._config.max_tokens,
                },
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()

        result = (payload.get("response") or "").strip()
        if not result:
            raise RuntimeError("Ollama returned an empty summary response")

        return result
