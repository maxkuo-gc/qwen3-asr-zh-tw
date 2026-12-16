"""Normalization, error counts, intervals and resuming. The downloads are not tested here."""

import json
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest

from qwen3_asr_zh_tw.backends.server import ServerBackend
from qwen3_asr_zh_tw.evaluation import runner
from qwen3_asr_zh_tw.evaluation.datasets import Clip
from qwen3_asr_zh_tw.evaluation.runner import read_outputs, transcribe_set
from qwen3_asr_zh_tw.evaluation.scoring import compare, summarize
from qwen3_asr_zh_tw.evaluation.text import count_errors, is_loop, normalize


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("我们开会。", "我們開會"),
        ("臺灣", "台灣"),
        ("兩個", "二個"),
        ("15%", "百分之十五"),
        ("1,235", "一千二百三十五"),
        ("3:30", "三點半"),
        ("3:00", "三點"),
        ("sequence-to-sequence", "Sequence to sequence"),
        ("200 ms", "二百毫秒"),
    ],
)
def test_spellings_of_the_same_speech_count_as_equal(one: str, other: str) -> None:
    assert normalize(one) == normalize(other)


def test_tokens_are_characters_and_words() -> None:
    assert normalize("用 Kubernetes 部署！") == ["用", "kubernetes", "部", "署"]


def test_unreadable_numbers_are_kept_as_written() -> None:
    assert normalize("版本 0.4.4")


def test_errors_are_substitutions_deletions_and_insertions() -> None:
    assert count_errors(list("今天開會"), list("今天會議喔")) == 3
    assert count_errors(list("今天"), []) == 2


def test_loop_needs_both_the_ratio_and_the_length() -> None:
    assert is_loop(["發", "財"], ["發", "財"] * 20)
    assert not is_loop(["發", "財"], ["發", "財"] * 5)
    assert not is_loop(["發"] * 100, ["發"] * 140)


def test_error_rate_weighs_by_length_and_reports_what_is_missing() -> None:
    clips = [
        Clip("a", "今天開會", "x"),
        Clip("b", "好", "x"),
        Clip("c", "沒有輸出", "y"),
        Clip("d", "……", "y"),
    ]
    score = summarize(clips, {"a": "今天開會", "b": "嗯", "d": "嗯"})
    assert score.error_rate == pytest.approx(20)
    assert (score.clips, score.missing, score.loops) == (2, 1, 0)


def test_no_output_at_all_is_an_error_and_not_a_perfect_score() -> None:
    with pytest.raises(ValueError, match="output"):
        summarize([Clip("a", "今天", "x")], {})


def test_comparison_resamples_speakers_not_clips() -> None:
    # One speaker with many clips carries the whole difference, so the interval must reach zero.
    clips = [Clip(f"s{i}", "今天開會", "one") for i in range(50)] + [
        Clip(f"t{i}", "今天開會", f"p{i}") for i in range(3)
    ]
    good = {c.id: "今天開會" for c in clips}
    bad = good | {f"s{i}": "今天開" for i in range(50)}
    result = compare(clips, bad, good)
    assert result.difference == pytest.approx(-100 * 50 / 212)
    assert result.high == 0
    assert result.low < result.difference


def test_comparison_needs_common_clips() -> None:
    with pytest.raises(ValueError, match="in common"):
        compare([Clip("a", "今天", "x")], {"a": "今天"}, {})


def test_interrupted_run_continues_without_repeating_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = [Clip(str(i), "今天", "x") for i in range(3)]
    monkeypatch.setattr(
        runner, "iterate_clips", lambda name: ((c, lambda: np.zeros(8, np.float32)) for c in clips)
    )
    output = tmp_path / "cv19.jsonl"
    output.write_text(
        json.dumps({"id": "0", "text": "先前的結果"}) + "\n" + '{"id": "1", "te', encoding="utf-8"
    )

    class Backend:
        calls = 0

        def transcribe(self, samples: object, context: str, language: str | None) -> str:
            self.calls += 1
            return "新的結果"

    backend = Backend()
    assert transcribe_set("cv19", backend, output) == clips
    assert backend.calls == 2
    assert read_outputs(output) == {"0": "先前的結果", "1": "新的結果", "2": "新的結果"}


def test_clips_in_flight_overlap_but_are_written_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = [Clip(str(i), "今天", "x") for i in range(7)]
    monkeypatch.setattr(
        runner,
        "iterate_clips",
        lambda name: ((c, lambda c=c: np.full(8, int(c.id), np.float32)) for c in clips),
    )
    meeting = threading.Barrier(3, timeout=5)

    class Backend:
        def transcribe(self, audio: np.ndarray, context: str, language: str | None) -> str:
            if audio[0] < 3:
                meeting.wait()  # returns only when three calls are running at the same time
            return f"第{int(audio[0])}句"

    output = tmp_path / "cv19.jsonl"
    transcribe_set("cv19", Backend(), output, concurrency=3)
    assert list(read_outputs(output).items()) == [(str(i), f"第{i}句") for i in range(7)]


def test_failure_keeps_the_finished_clips_and_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clips = [Clip(str(i), "今天", "x") for i in range(50)]
    monkeypatch.setattr(
        runner,
        "iterate_clips",
        lambda name: ((c, lambda c=c: np.full(8, int(c.id), np.float32)) for c in clips),
    )
    calls: list[int] = []

    class Backend:
        def transcribe(self, audio: np.ndarray, context: str, language: str | None) -> str:
            calls.append(int(audio[0]))
            if audio[0] == 5:
                raise httpx.ConnectError("server went away")
            return "好"

    output = tmp_path / "cv19.jsonl"
    with pytest.raises(httpx.ConnectError):
        transcribe_set("cv19", Backend(), output, concurrency=2)
    assert list(read_outputs(output)) == ["0", "1", "2", "3", "4"]
    assert len(calls) < 10


def test_server_receives_greedy_settings_and_language() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "好"})

    client = httpx.Client(transport=httpx.MockTransport(answer))
    backend = ServerBackend("http://host/v1/", "breeze", client=client)
    assert backend.transcribe(np.zeros(1600, np.float32), "", "zh") == "好"
    body = seen[0].content
    assert str(seen[0].url) == "http://host/v1/audio/transcriptions"
    assert b'name="temperature"\r\n\r\n0' in body
    assert b'name="language"\r\n\r\nzh' in body
    assert b'name="prompt"' not in body


def test_server_error_stops_the_run() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        ServerBackend("http://host/v1", "m", client=client).transcribe(np.zeros(16, np.float32), "", None)
