"""NVIDIA GPUs (or a slow CPU), through the official qwen-asr package."""

from __future__ import annotations

import torch
from qwen_asr import Qwen3ASRModel

from qwen3_asr_zh_tw.audio import SAMPLE_RATE, Samples
from qwen3_asr_zh_tw.encoder_windows import apply_encoder_windows


class TorchBackend:
    def __init__(self, model: str) -> None:
        # Without FlashAttention, qwen-asr lets audio beyond 8 seconds attend across its
        # 8-second windows, which neither vLLM nor our training does.
        apply_encoder_windows()
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._model = Qwen3ASRModel.from_pretrained(model, dtype=torch.bfloat16, device_map=device)

    def transcribe(self, samples: Samples, context: str, language: str | None) -> str:
        result = self._model.transcribe((samples, SAMPLE_RATE), context=context, language=language)
        return str(result[0].text)
