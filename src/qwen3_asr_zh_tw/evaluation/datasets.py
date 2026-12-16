"""The public test sets, cut exactly as for the model cards."""

from __future__ import annotations

import io
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

from qwen3_asr_zh_tw.audio import SAMPLE_RATE, Samples, load_audio

# One row of a parquet file; its columns differ from dataset to dataset.
Row = dict[str, Any]


@dataclass(frozen=True)
class Clip:
    """One test utterance. Clips of the same ``group`` share a speaker."""

    id: str
    text: str
    group: str


@dataclass(frozen=True)
class TestSet:
    """A test split on the Hugging Face Hub, pinned to the revision we measured on."""

    __test__ = False  # not a pytest class

    repo: str
    revision: str
    files: str
    license: str
    description: str
    text_column: str
    make_id: Callable[[int], str]
    keep: Callable[[int], bool]
    group_column: str | None = None
    stop: int | None = None


TEST_SETS: dict[str, TestSet] = {
    "cv19": TestSet(
        repo="JacobLinCool/common_voice_19_0_zh-TW",
        revision="0a1a9ed96bb2e74f913ca1a2b829b3b91204acff",
        files="data/test-",
        license="CC0-1.0",
        description="Common Voice 19 zh-TW, read sentences, the whole test split",
        text_column="sentence",
        make_id=lambda row: f"cv{row:05d}",
        keep=lambda row: True,
        group_column="client_id",
    ),
    "ntuml2021": TestSet(
        repo="ky552/ML2021_ASR_ST",
        revision="1e121cc419e87eed7d4825400baa06f102931944",
        files="data/test-",
        license="MIT (dataset card)",
        description="NTU machine learning lectures, the first 2,000 test clips",
        text_column="transcription",
        make_id=lambda row: f"{row:05d}",
        keep=lambda row: True,
        stop=2000,
    ),
    "ascend": TestSet(
        repo="CAiRE/ASCEND",
        revision="737e9800ae31be9932ba8464c80366559bd28424",
        files="main/test-",
        license="CC BY-SA 4.0",
        description="Mandarin-English conversations recorded in Hong Kong, every third test clip",
        text_column="transcription",
        make_id=lambda row: f"{row:05d}",
        keep=lambda row: row % 3 == 0,
    ),
}


def iterate_clips(name: str) -> Iterator[tuple[Clip, Callable[[], Samples]]]:
    """Yield every clip with a function that decodes its audio. Downloads the split on first use."""
    test_set = TEST_SETS[name]
    for index, row in enumerate(_rows(test_set)):
        if test_set.stop is not None and index >= test_set.stop:
            return
        if not test_set.keep(index):
            continue
        clip_id = test_set.make_id(index)
        group = str(row[test_set.group_column]) if test_set.group_column else clip_id
        clip = Clip(clip_id, str(row[test_set.text_column]).strip(), group)
        yield clip, partial(decode, row["audio"]["bytes"])


def load_clips(name: str) -> list[Clip]:
    """The references of a test set, without decoding any audio."""
    return [clip for clip, _ in iterate_clips(name)]


def decode(data: bytes) -> Samples:
    """Decode an embedded audio file to 16 kHz mono."""
    try:
        samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        rate = 0
    if rate == SAMPLE_RATE:
        return np.asarray(samples.mean(axis=1), dtype=np.float32)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip"
        path.write_bytes(data)
        return load_audio(path)


def _rows(test_set: TestSet) -> Iterator[Row]:
    files = HfApi().list_repo_files(test_set.repo, repo_type="dataset", revision=test_set.revision)
    shards = sorted(f for f in files if f.startswith(test_set.files) and f.endswith(".parquet"))
    if not shards:
        raise FileNotFoundError(f"{test_set.repo} has no {test_set.files}*.parquet at {test_set.revision}")
    for shard in shards:
        local = hf_hub_download(test_set.repo, shard, repo_type="dataset", revision=test_set.revision)
        for batch in pq.ParquetFile(local).iter_batches(batch_size=64):
            yield from batch.to_pylist()
