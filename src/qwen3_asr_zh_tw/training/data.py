"""Export Maxkuo/Qwen3-ASR-zh-TW-train to WAV files and a manifest."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from qwen3_asr_zh_tw.models import DATASET

MANIFEST = "train11"
"""The training list of the 2026-12-15 release."""
REVISION = "f478d47c92b97566f2c9c8f53fe7555eec181550"

# A manifest row: id, config, text, prompt, length and pool.
Row = dict[str, Any]


def export_training_data(out: Path, *, configs: Sequence[str] | None = None) -> Path:
    """Write ``out/wav/<config>/<id>.wav`` and ``out/train11.jsonl``, and return the manifest path.

    The audio bytes are copied unchanged. The complete set is about 13 GB; ``configs`` limits the
    export to some parts of it, and the manifest then lists only their rows. Files that already
    exist are kept, so an interrupted export can be continued.

    Raises:
        ValueError: a config is not used by the manifest, or a row has no audio.
    """
    out = out.resolve()
    listing = hf_hub_download(DATASET, f"manifests/{MANIFEST}.jsonl", repo_type="dataset", revision=REVISION)
    rows: list[Row] = [json.loads(line) for line in Path(listing).read_text(encoding="utf-8").splitlines()]
    available = sorted({row["config"] for row in rows})
    wanted = list(configs) if configs else available
    unknown = sorted(set(wanted) - set(available))
    if unknown:
        raise ValueError(f"Unknown configs: {', '.join(unknown)}. Choose from: {', '.join(available)}")

    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION)
    audio: dict[tuple[str, str], Path] = {}
    for config in wanted:
        shards = sorted(f for f in files if f.startswith(f"{config}/") and f.endswith(".parquet"))
        before = len(audio)
        for shard in shards:
            local = hf_hub_download(DATASET, shard, repo_type="dataset", revision=REVISION)
            audio.update(
                {(config, key): path for key, path in _write_wavs(Path(local), out / "wav" / config)}
            )
        print(f"{config}: {len(audio) - before} clips", flush=True)

    manifest = out / f"{MANIFEST}.jsonl"
    with manifest.open("w", encoding="utf-8") as file:
        for row in rows:
            config = row.pop("config")
            if config not in wanted:
                continue
            path = audio.get((config, row["id"]))
            if path is None:
                raise ValueError(f"{config}/{row['id']} is in the manifest but has no audio")
            file.write(json.dumps({"audio": str(path), **row}, ensure_ascii=False) + "\n")
    return manifest


def _write_wavs(shard: Path, folder: Path) -> list[tuple[str, Path]]:
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for batch in pq.ParquetFile(shard).iter_batches(columns=["id", "audio"], batch_size=256):
        for key, audio in zip(batch.column("id").to_pylist(), batch.column("audio").to_pylist(), strict=True):
            path = folder / f"{key.replace('/', '_')}.wav"
            if not path.exists():
                partial = path.with_suffix(".part")
                partial.write_bytes(audio["bytes"])
                partial.replace(path)
            written.append((key, path))
    return written
