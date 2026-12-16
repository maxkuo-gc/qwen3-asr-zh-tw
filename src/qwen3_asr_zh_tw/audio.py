"""Read audio as 16 kHz mono and cut long recordings at quiet points."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
import soxr

SAMPLE_RATE = 16_000
Samples = npt.NDArray[np.float32]


class AudioError(Exception):
    """The file could not be decoded."""


def load_audio(path: str | Path) -> Samples:
    """Read any common audio file as 16 kHz mono float32.

    ffmpeg is used when it is installed, because it also reads phone recordings (.m4a) and video.
    Without it, WAV, FLAC, OGG and MP3 still work.

    Raises:
        FileNotFoundError: the file does not exist.
        AudioError: the file exists but cannot be decoded.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such audio file: {path}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and not _is_plain_wav(path):
        return _decode_with_ffmpeg(ffmpeg, path)
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as error:
        hint = "" if ffmpeg else " Installing ffmpeg adds support for more formats, such as .m4a."
        raise AudioError(f"Cannot read {path.name}: {error}.{hint}") from error
    mono = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        mono = soxr.resample(mono, rate, SAMPLE_RATE)
    return np.asarray(mono, dtype=np.float32)


def split_at_quiet_points(
    samples: Samples, max_seconds: float = 30.0, search_seconds: float = 10.0
) -> list[Samples]:
    """Cut a recording into pieces of at most ``max_seconds``.

    The models were trained on clips of up to 30 seconds. Each cut is placed at the quietest
    0.2 seconds of the last ``search_seconds`` before the limit, so that words stay whole.
    """
    if not 0 < search_seconds < max_seconds:
        raise ValueError("search_seconds must be between 0 and max_seconds")
    limit, search = int(max_seconds * SAMPLE_RATE), int(search_seconds * SAMPLE_RATE)
    window = SAMPLE_RATE // 5
    pieces: list[Samples] = []
    start = 0
    while len(samples) - start > limit:
        region = samples[start + limit - search : start + limit]
        power = np.convolve(region.astype(np.float64) ** 2, np.ones(window), mode="valid")
        cut = start + limit - search + int(np.argmin(power)) + window // 2
        pieces.append(samples[start:cut])
        start = cut
    pieces.append(samples[start:])
    return pieces


def _is_plain_wav(path: Path) -> bool:
    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        return False
    return bool(info.format == "WAV" and info.samplerate == SAMPLE_RATE and info.channels == 1)


def _decode_with_ffmpeg(ffmpeg: str, path: Path) -> Samples:
    command = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path.resolve())]
    command += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"]
    done = subprocess.run(command, capture_output=True, check=False)
    if done.returncode != 0 or not done.stdout:
        reason = done.stderr.decode(errors="replace").strip() or "no audio stream"
        raise AudioError(f"Cannot read {path.name}: {reason}")
    return np.frombuffer(done.stdout, dtype="<i2").astype(np.float32) / 32768.0
