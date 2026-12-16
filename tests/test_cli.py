"""What the user sees. The engine is replaced by a fake, so no model is loaded."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from qwen3_asr_zh_tw import cli, transcriber


@pytest.fixture
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    class Backend:
        def transcribe(self, samples: object, context: str, language: str | None) -> str:
            return f"这是{context}" if context else "这是测试"

    monkeypatch.setattr(transcriber, "load_backend", lambda model, name: Backend())
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(16_000, np.float32), 16_000)
    return path


def test_transcribe_prints_only_the_text(recording: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["transcribe", str(recording)]) == 0
    assert capsys.readouterr().out == "這是測試\n"


def test_several_files_are_told_apart(recording: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["transcribe", str(recording), str(recording), "--keep-simplified", "--context", "会议"])
    assert capsys.readouterr().out == f"# {recording}\n这是会议\n" * 2


def test_json_has_times(recording: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["transcribe", str(recording), "--json"])
    row = json.loads(capsys.readouterr().out)
    assert row["segments"] == [{"start": 0.0, "end": 1.0, "text": "這是測試"}]
    assert row["duration"] == 1.0


def test_missing_file_is_found_before_a_model_is_loaded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(transcriber, "load_backend", lambda *a: pytest.fail("loaded a model"))
    assert cli.main(["transcribe", "nowhere.wav"]) == 1
    assert "nowhere.wav" in capsys.readouterr().err


def test_missing_extra_tells_what_to_install(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(args: object) -> int:
        raise ModuleNotFoundError("No module named 'rapidfuzz'", name="rapidfuzz")

    monkeypatch.setattr(cli, "_evaluate", fail)
    assert cli.main(["evaluate"]) == 1
    assert "pip install 'qwen3-asr-zh-tw[eval] @ git+https://" in capsys.readouterr().err
