"""Apple Silicon, through mlx-qwen3-asr."""

from __future__ import annotations

import mlx.core as mx
from mlx_qwen3_asr import Session

from qwen3_asr_zh_tw.audio import Samples


class MlxBackend:
    def __init__(self, model: str) -> None:
        self._session = Session(model=model, dtype=mx.float16)

    def transcribe(self, samples: Samples, context: str, language: str | None) -> str:
        return str(self._session.transcribe(samples, context=context, language=language).text)
