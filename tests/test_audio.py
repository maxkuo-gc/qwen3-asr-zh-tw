"""Decoding and cutting. ffmpeg itself is not tested, only that it is optional."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from qwen3_asr_zh_tw import audio
from qwen3_asr_zh_tw.audio import SAMPLE_RATE, AudioError, load_audio, split_at_quiet_points


def _tone(seconds: float, rate: int = SAMPLE_RATE) -> np.ndarray:
    return (0.5 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate)).astype(np.float32)


def test_stereo_at_another_rate_becomes_16k_mono_without_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([_tone(1, 48_000)] * 2, axis=1), 48_000)
    samples = load_audio(path)
    assert samples.dtype == np.float32
    assert samples.shape == (SAMPLE_RATE,)
    assert 0.45 < np.abs(samples).max() < 0.55


def test_unreadable_file_names_the_file_and_suggests_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    path = tmp_path / "notes.m4a"
    path.write_bytes(b"not audio")
    with pytest.raises(AudioError, match=r"notes\.m4a.*ffmpeg"):
        load_audio(path)


def test_missing_file_is_reported_as_missing() -> None:
    with pytest.raises(FileNotFoundError, match="nowhere"):
        load_audio("nowhere.wav")


def test_short_recording_is_not_cut() -> None:
    samples = _tone(30)
    assert [len(p) for p in split_at_quiet_points(samples)] == [len(samples)]


def test_long_recording_is_cut_in_the_pauses_and_nothing_is_lost() -> None:
    samples = _tone(70)
    for second in (24, 48):  # half a second of silence inside each search region
        samples[second * SAMPLE_RATE : int((second + 0.5) * SAMPLE_RATE)] = 0
    pieces = split_at_quiet_points(samples)
    assert np.array_equal(np.concatenate(pieces), samples)
    assert all(len(p) <= 30 * SAMPLE_RATE for p in pieces)
    cuts = np.cumsum([len(p) for p in pieces])[:-1] / SAMPLE_RATE
    assert 24 <= cuts[0] <= 24.5
    assert 48 <= cuts[1] <= 48.5


def test_search_region_must_fit_inside_a_piece() -> None:
    with pytest.raises(ValueError, match="search_seconds"):
        split_at_quiet_points(_tone(1), max_seconds=5, search_seconds=5)
