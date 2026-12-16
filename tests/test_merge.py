"""Merging on tiny tensors: which strength goes where, rounding, and refusing a wrong adapter."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from qwen3_asr_zh_tw.training.merge import merge_adapter, read_index, to_bf16

LAYERS = 6
DECODER = "thinker.model.layers.{}.mlp.up_proj.weight"
ENCODER = "thinker.audio_tower.layers.0.fc1.weight"


def _write(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, body = {}, b""
    for name, values in tensors.items():
        raw = values.astype("<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": values.shape,
            "data_offsets": [len(body), len(body) + len(raw)],
        }
        body += raw
    encoded = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + body)


def _make(
    tmp_path: Path, *, extra: str | None = None, config: dict[str, object] | None = None
) -> tuple[Path, Path]:
    names = [DECODER.format(i) for i in range(LAYERS)] + [ENCODER]
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _write(base / "model.safetensors", {n: np.zeros((2, 3)) for n in [*names, "thinker.model.norm.weight"]})
    (base / "config.json").write_text("{}")
    tensors = {}
    for name in [*names, *([extra] if extra else [])]:
        stem = "base_model.model." + name.removesuffix(".weight")
        tensors[f"{stem}.lora_A.weight"] = np.ones((1, 3))
        tensors[f"{stem}.lora_B.weight"] = np.ones((2, 1))
    _write(adapter / "adapter_model.safetensors", tensors)
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2, **(config or {})}))
    return base, adapter


def test_each_third_of_the_decoder_gets_its_own_strength(tmp_path: Path) -> None:
    base, adapter = _make(tmp_path)
    merge_adapter(base, adapter, tmp_path / "out", decoder_scales=(0.5, 0.25, 1.0), encoder_scale=2.0)
    merged = read_index(tmp_path / "out")
    # alpha / r is 2, and B @ A is all ones.
    assert [float(merged[DECODER.format(i)].read()[0, 0]) for i in range(LAYERS)] == [1, 1, 0.5, 0.5, 2, 2]
    assert np.all(merged[ENCODER].read() == 4)
    assert np.all(merged["thinker.model.norm.weight"].read() == 0)
    assert (tmp_path / "out/config.json").exists()


def test_adapter_for_another_model_is_refused(tmp_path: Path) -> None:
    base, adapter = _make(tmp_path, extra="thinker.model.layers.99.mlp.up_proj.weight")
    with pytest.raises(ValueError, match="does not fit"):
        merge_adapter(base, adapter, tmp_path / "out", decoder_scales=(1, 1, 1))


def test_dora_is_refused_because_the_formula_differs(tmp_path: Path) -> None:
    base, adapter = _make(tmp_path, config={"use_dora": True})
    with pytest.raises(ValueError, match="plain LoRA"):
        merge_adapter(base, adapter, tmp_path / "out", decoder_scales=(1, 1, 1))


def test_bf16_rounds_to_nearest_and_ties_to_even() -> None:
    step = 2.0**-7  # distance between neighbouring BF16 values at 1.0
    values = np.array(
        [1 + step * 0.4, 1 + step * 0.5, 1 + step * 0.6, 1 + step * 1.5, -1.0], dtype=np.float32
    )
    rounded = (np.frombuffer(to_bf16(values), "<u2").astype(np.uint32) << 16).view(np.float32)
    assert rounded.tolist() == [1, 1, 1 + step, 1 + 2 * step, -1]
