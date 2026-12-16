"""The released models, and the base models they were trained from."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Size = Literal["0.6b", "1.7b"]
DATASET = "Maxkuo/Qwen3-ASR-zh-TW-train"


@dataclass(frozen=True)
class Release:
    """One released model size and everything needed to rebuild it."""

    torch_repo: str
    mlx_repo: str
    base_repo: str
    base_revision: str
    decoder_scales: tuple[float, float, float]
    """Share of the LoRA update kept in the first, middle and last third of the decoder layers."""
    batch_size: int
    gradient_accumulation: int
    epochs: int


RELEASES: dict[Size, Release] = {
    "0.6b": Release(
        torch_repo="Maxkuo/Qwen3-ASR-0.6B-zh-TW",
        mlx_repo="Maxkuo/Qwen3-ASR-0.6B-zh-TW-mlx-q8",
        base_repo="Qwen/Qwen3-ASR-0.6B",
        base_revision="5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
        decoder_scales=(0.6, 0.1, 0.4),
        batch_size=8,
        gradient_accumulation=4,
        epochs=2,
    ),
    "1.7b": Release(
        torch_repo="Maxkuo/Qwen3-ASR-1.7B-zh-TW",
        mlx_repo="Maxkuo/Qwen3-ASR-1.7B-zh-TW-mlx-q8",
        base_repo="Qwen/Qwen3-ASR-1.7B",
        base_revision="7278e1e70fe206f11671096ffdd38061171dd6e5",
        decoder_scales=(0.7, 0.1, 0.5),
        batch_size=4,
        gradient_accumulation=8,
        epochs=1,
    ),
}


def resolve_model(model: str, *, mlx: bool) -> str:
    """Turn "1.7b" or "0.6b" into a repository id; leave paths and other ids alone."""
    release = RELEASES.get(model.lower())  # type: ignore[call-overload]  # any string is a valid lookup
    if release is None:
        return model
    return str(release.mlx_repo if mlx else release.torch_repo)
