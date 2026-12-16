"""Transcribe audio with the engine that fits this computer."""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal, Protocol

from opencc import OpenCC

from qwen3_asr_zh_tw.audio import SAMPLE_RATE, Samples, load_audio, split_at_quiet_points
from qwen3_asr_zh_tw.models import resolve_model

BackendName = Literal["auto", "mlx", "torch"]


@dataclass(frozen=True)
class Segment:
    """One piece of a recording. Times are in seconds."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    text: str
    segments: tuple[Segment, ...]
    duration: float


class Backend(Protocol):
    """An inference engine with a loaded model."""

    def transcribe(self, samples: Samples, context: str, language: str | None) -> str: ...


class Transcriber:
    """Load a model once and transcribe any number of recordings.

    >>> asr = Transcriber("1.7b")
    >>> asr.transcribe("meeting.m4a").text
    """

    def __init__(self, model: str = "1.7b", *, backend: BackendName | Backend = "auto") -> None:
        """
        Args:
            model: "1.7b" (more accurate), "0.6b" (smaller), a Hugging Face id or a local folder.
            backend: "mlx" on Apple Silicon, "torch" elsewhere; "auto" picks one. A ready
                :class:`Backend` is used as it is.
        """
        self._backend = load_backend(model, backend) if isinstance(backend, str) else backend

    def transcribe(
        self,
        audio: str | Path | Samples,
        *,
        context: str = "",
        language: str | None = None,
        traditional: bool = True,
    ) -> Transcript:
        """Transcribe one recording of any length.

        Args:
            audio: a file, or 16 kHz mono float32 samples.
            context: names and terms that occur in the recording, separated by spaces.
            language: for example "Chinese" or "English"; None lets the model decide.
            traditional: convert Simplified characters, which the model writes now and then.
        """
        samples = load_audio(audio) if isinstance(audio, str | Path) else audio
        segments: list[Segment] = []
        position = 0
        for piece in split_at_quiet_points(samples):
            text = self._backend.transcribe(piece, context, language).strip()
            if text and traditional:
                text = to_traditional(text)
            end = position + len(piece)
            if text:
                segments.append(Segment(position / SAMPLE_RATE, end / SAMPLE_RATE, text))
            position = end
        return Transcript(join_texts([s.text for s in segments]), tuple(segments), len(samples) / SAMPLE_RATE)


def load_backend(model: str, name: BackendName = "auto") -> Backend:
    """Load ``model`` with the named engine."""
    if name == "auto":
        name = "mlx" if sys.platform == "darwin" and platform.machine() == "arm64" else "torch"
    repo = resolve_model(model, mlx=name == "mlx")
    if name == "mlx":
        from qwen3_asr_zh_tw.backends.mlx import MlxBackend

        return MlxBackend(repo)
    from qwen3_asr_zh_tw.backends.pytorch import TorchBackend

    return TorchBackend(repo)


def join_texts(texts: list[str]) -> str:
    """Join pieces, with a space only between two pieces that meet in Latin letters or digits."""
    joined = ""
    for text in texts:
        latin_seam = (
            joined and text and _is_latin(text[0]) and (_is_latin(joined[-1]) or joined[-1] in ".,?!")
        )
        joined += f" {text}" if latin_seam else text
    return joined


def to_traditional(text: str) -> str:
    """Convert Simplified to Traditional Chinese as written in Taiwan."""
    return str(_converter().convert(text))


@cache
def _converter() -> OpenCC:
    return OpenCC("s2tw")


def _is_latin(character: str) -> bool:
    return character.isascii() and character.isalnum()
