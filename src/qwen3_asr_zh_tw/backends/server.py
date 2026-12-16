"""A running OpenAI-compatible server, such as vLLM. The published numbers were measured this way."""

from __future__ import annotations

import io

import httpx
import soundfile as sf

from qwen3_asr_zh_tw.audio import SAMPLE_RATE, Samples


class ServerBackend:
    """Send audio to ``<url>/audio/transcriptions``, for example ``http://localhost:8000/v1``."""

    def __init__(self, url: str, model: str, *, client: httpx.Client | None = None) -> None:
        self._url = f"{url.rstrip('/')}/audio/transcriptions"
        self._model = model
        self._client = client or httpx.Client(timeout=300)

    def transcribe(self, samples: Samples, context: str, language: str | None) -> str:
        buffer = io.BytesIO()
        sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        data = {"model": self._model, "temperature": "0", "response_format": "json"}
        if context:
            data["prompt"] = context
        if language:
            data["language"] = language
        files = {"file": ("clip.wav", buffer.getvalue(), "audio/wav")}
        response = self._client.post(self._url, data=data, files=files)
        response.raise_for_status()
        return str(response.json()["text"])
