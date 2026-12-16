"""Convert a merged model to 8-bit MLX, the format of the released -mlx-q8 models."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_qwen3_asr.convert import quantize_model
from mlx_qwen3_asr.load_models import _model_uses_tied_lm_head, load_model

BITS, GROUP_SIZE = 8, 64


def convert_to_mlx(source: Path, out: Path) -> None:
    """Quantize every linear and embedding layer of ``source`` and write it to ``out``."""
    model, config = load_model(str(source), dtype=mx.float16)
    quantize_model(model, bits=BITS, group_size=GROUP_SIZE)
    weights = dict(tree_flatten(model.parameters()))
    # A tied output layer is rebuilt from the embeddings when the model is loaded.
    if _model_uses_tied_lm_head(config):
        weights = {name: value for name, value in weights.items() if not name.startswith("lm_head.")}
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "weights.safetensors"), weights)
    (out / "quantization_config.json").write_text(
        json.dumps({"bits": BITS, "group_size": GROUP_SIZE}, indent=2)
    )
    for name in ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
        if (source / name).exists():
            shutil.copy(source / name, out / name)
