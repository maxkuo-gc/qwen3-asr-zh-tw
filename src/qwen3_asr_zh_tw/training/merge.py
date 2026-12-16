"""Merge a LoRA adapter into the base weights, with its own strength per part of the model.

Merging the decoder at full strength gains a little more Taiwan Mandarin but costs 2 to 3 points on
meetings and mainland Mandarin. Most of the accent gain sits in the audio encoder and most of the
forgetting in the decoder, so the encoder is merged completely and the decoder only in part.

This works on the safetensors files with NumPy, one tensor at a time, and needs no GPU.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from huggingface_hub import snapshot_download

from qwen3_asr_zh_tw.models import RELEASES, Size

Floats = npt.NDArray[np.float32]
_LAYER = re.compile(r"\.layers\.(\d+)\.")


@dataclass(frozen=True)
class TensorEntry:
    """Where one tensor lives inside a safetensors file."""

    path: Path
    start: int
    end: int
    dtype: str
    shape: tuple[int, ...]

    def read(self) -> Floats:
        with self.path.open("rb") as file:
            file.seek(self.start)
            raw = file.read(self.end - self.start)
        if self.dtype == "BF16":
            widened = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return widened.view(np.float32).reshape(self.shape)
        if self.dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(self.shape)
        raise ValueError(f"Unsupported dtype {self.dtype}")


def merge_release(size: Size, adapter: Path, out: Path, *, base: Path | None = None) -> None:
    """Merge with the strengths of the released model; download the base model unless given."""
    release = RELEASES[size]
    source = base or Path(snapshot_download(release.base_repo, revision=release.base_revision))
    merge_adapter(source, adapter, out, decoder_scales=release.decoder_scales)


def merge_adapter(
    base: Path,
    adapter: Path,
    out: Path,
    *,
    decoder_scales: tuple[float, float, float],
    encoder_scale: float = 1.0,
) -> None:
    """Write ``base + scale * (alpha / r) * B @ A`` to ``out/model.safetensors``.

    Args:
        decoder_scales: strength in the first, middle and last third of the decoder layers.
        encoder_scale: strength in the audio encoder.

    Raises:
        ValueError: the adapter does not fit the base model, or is not a plain LoRA.
    """
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora"):
        raise ValueError("Only plain LoRA adapters are supported")
    strength = float(config["lora_alpha"] / config["r"])
    weights = read_index(base)
    updates = _pair_up(read_index(adapter))
    unknown = sorted(set(updates) - set(weights))
    if unknown:
        raise ValueError(f"The adapter does not fit this base model, for example: {unknown[0]}")
    layers = 1 + max(_layer(name) for name in updates if "audio_tower" not in name)

    def scale(name: str) -> float:
        if "audio_tower" in name:
            return strength * encoder_scale
        return strength * decoder_scales[min(2, _layer(name) * 3 // layers)]

    out.mkdir(parents=True, exist_ok=True)
    partial = out / "model.safetensors.part"
    with partial.open("wb") as file:
        file.write(_header(weights))
        for name in sorted(weights):
            values = weights[name].read()
            if name in updates:
                down, up = updates[name]
                update = scale(name) * (up.read() @ down.read())
                if update.shape != values.shape:
                    raise ValueError(
                        f"{name} is {values.shape} in the base model but {update.shape} in the adapter"
                    )
                values = values + update.astype(np.float32)
            file.write(to_bf16(values) if weights[name].dtype == "BF16" else values.astype("<f4").tobytes())
    partial.replace(out / "model.safetensors")
    for path in base.iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name != "model.safetensors.index.json":
            shutil.copy(path, out / path.name)


def read_index(folder: Path) -> dict[str, TensorEntry]:
    """Read the headers of every safetensors file in a folder."""
    entries: dict[str, TensorEntry] = {}
    for path in sorted(folder.glob("*.safetensors")):
        with path.open("rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            header = json.loads(file.read(length))
        for name, info in header.items():
            if name != "__metadata__":
                start, end = (8 + length + offset for offset in info["data_offsets"])
                entries[name] = TensorEntry(path, start, end, info["dtype"], tuple(info["shape"]))
    if not entries:
        raise FileNotFoundError(f"No safetensors files in {folder}")
    return entries


def to_bf16(values: Floats) -> bytes:
    """Round to the nearest BF16 value, ties to even."""
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()


def _pair_up(adapter: dict[str, TensorEntry]) -> dict[str, tuple[TensorEntry, TensorEntry]]:
    """Map each base weight to its (A, B) matrices."""
    pairs = {}
    for name, down in adapter.items():
        if ".lora_A." in name:
            target = name.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
            pairs[target] = (down, adapter[name.replace(".lora_A.", ".lora_B.")])
    if not pairs:
        raise ValueError("The adapter has no LoRA weights")
    return pairs


def _layer(name: str) -> int:
    match = _LAYER.search(name)
    if match is None:
        raise ValueError(f"{name} does not belong to a layer")
    return int(match.group(1))


def _header(weights: dict[str, TensorEntry]) -> bytes:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name in sorted(weights):
        entry = weights[name]
        size = entry.end - entry.start
        header[name] = {
            "dtype": entry.dtype,
            "shape": list(entry.shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded
