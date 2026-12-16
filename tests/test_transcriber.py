"""Joining and converting the output. A fake engine stands in for the models."""

import numpy as np
import pytest

from qwen3_asr_zh_tw.audio import SAMPLE_RATE, Samples
from qwen3_asr_zh_tw.models import resolve_model
from qwen3_asr_zh_tw.transcriber import Transcriber, join_texts


class FakeBackend:
    def __init__(self, *texts: str) -> None:
        self._texts = iter(texts)
        self.calls: list[tuple[int, str, str | None]] = []

    def transcribe(self, samples: Samples, context: str, language: str | None) -> str:
        self.calls.append((len(samples), context, language))
        return next(self._texts)


def _silence(seconds: float) -> Samples:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def test_silent_pieces_leave_no_segment_but_keep_the_clock_running() -> None:
    backend = FakeBackend("第一段。", "", "第三段。")
    result = Transcriber(backend=backend).transcribe(_silence(70))
    assert result.text == "第一段。第三段。"
    assert [s.text for s in result.segments] == ["第一段。", "第三段。"]
    assert result.segments[1].start == pytest.approx(sum(c[0] for c in backend.calls[:2]) / SAMPLE_RATE)
    assert result.segments[1].end == result.duration == 70


def test_context_and_language_reach_every_piece() -> None:
    backend = FakeBackend("a", "b")
    Transcriber(backend=backend).transcribe(_silence(40), context="Kubernetes", language="Chinese")
    assert [c[1:] for c in backend.calls] == [("Kubernetes", "Chinese")] * 2


@pytest.mark.parametrize(("traditional", "expected"), [(True, "這個訊號"), (False, "这个讯号")])
def test_simplified_output_is_converted_unless_asked_not_to(traditional: bool, expected: str) -> None:
    result = Transcriber(backend=FakeBackend("这个讯号")).transcribe(_silence(1), traditional=traditional)
    assert result.text == expected


@pytest.mark.parametrize(
    ("texts", "joined"),
    [
        (["今天", "開會"], "今天開會"),
        (["use Kubernetes", "to deploy"], "use Kubernetes to deploy"),
        (["It works.", "Next one"], "It works. Next one"),
        (["我們用", "Kubernetes"], "我們用Kubernetes"),
        ([], ""),
    ],
)
def test_join_puts_a_space_only_between_latin_words(texts: list[str], joined: str) -> None:
    assert join_texts(texts) == joined


def test_size_picks_the_repository_for_the_engine() -> None:
    assert resolve_model("1.7B", mlx=True) == "Maxkuo/Qwen3-ASR-1.7B-zh-TW-mlx-q8"
    assert resolve_model("0.6b", mlx=False) == "Maxkuo/Qwen3-ASR-0.6B-zh-TW"
    assert resolve_model("./my-model", mlx=True) == "./my-model"
