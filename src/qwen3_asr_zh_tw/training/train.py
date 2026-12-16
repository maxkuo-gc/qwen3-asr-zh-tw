"""Train the LoRA with the recipe of the released models.

Adapted from finetuning/qwen3_asr_sft.py in QwenLM/Qwen3-ASR (Apache-2.0). Differences that matter:

* LoRA on the text decoder and, at a tenth of the learning rate, on the audio encoder.
* The answer mask is correct for every clip of a batch. The processor pads on the left, so the
  official ``labels[i, :prefix_length]`` only fits the longest one.
* Gradients are averaged over accumulation steps. The model ignores ``num_items_in_batch``, which
  the Trainer takes as a sign that it did the scaling itself.
* The audio encoder attends within 8-second windows, as it does when the model is served.
* The loss has two extra terms against repetition loops, see :mod:`.losses`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from qwen_asr import Qwen3ASRModel
from torch import Tensor, nn
from transformers import GenerationConfig, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from qwen3_asr_zh_tw.audio import SAMPLE_RATE
from qwen3_asr_zh_tw.encoder_windows import apply_encoder_windows
from qwen3_asr_zh_tw.models import RELEASES, Size
from qwen3_asr_zh_tw.training.losses import IGNORE, asr_loss

RANK, ALPHA, DROPOUT = 64, 128, 0.05
LEARNING_RATE = 1e-4
ENCODER_LEARNING_RATE = LEARNING_RATE * 0.1
DECODER_LAYERS = (
    r".*thinker\.model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
ENCODER_LAYERS = r".*thinker\.audio_tower\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc1|fc2)"

# Batches and models come from transformers and qwen-asr without types, hence Any below.
Batch = dict[str, Any]


@dataclass(frozen=True)
class TrainingOptions:
    """What may differ from the released run. None keeps the released value."""

    batch_size: int | None = None
    gradient_accumulation: int | None = None
    epochs: float | None = None
    max_steps: int = -1
    seed: int = 0
    workers: int = 4


def train(size: Size, manifest: Path, out: Path, options: TrainingOptions) -> Path:
    """Train on ``manifest`` and return the folder of the finished adapter.

    Every manifest line is ``{"audio": path, "text": "language Chinese<asr_text>…", "prompt": "",
    "length": seconds}``. Running again with the same ``out`` continues from the last checkpoint.
    """
    if not torch.cuda.is_available():
        raise ValueError("Training needs an NVIDIA GPU")
    release = RELEASES[size]
    out.mkdir(parents=True, exist_ok=True)
    (out / "options.json").write_text(json.dumps({"size": size, **asdict(options)}, indent=1))
    # Batches differ a lot in length; without this the allocator fragments and runs out of memory.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    apply_encoder_windows()
    base = snapshot_download(release.base_repo, revision=release.base_revision)
    loaded = Qwen3ASRModel.from_pretrained(base, dtype=torch.bfloat16, device_map=None)
    processor = loaded.processor
    model, head = _prepare_model(loaded.model)
    dataset = _read_manifest(manifest, processor)
    print(f"{len(dataset)} clips, {sum(dataset['length']) / 3600:.1f} hours", flush=True)

    trainer = AsrTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out),
            per_device_train_batch_size=options.batch_size or release.batch_size,
            gradient_accumulation_steps=options.gradient_accumulation or release.gradient_accumulation,
            num_train_epochs=options.epochs or release.epochs,
            max_steps=options.max_steps,
            learning_rate=LEARNING_RATE,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            weight_decay=0.0,
            max_grad_norm=1.0,
            bf16=True,
            group_by_length=True,
            length_column_name="length",
            seed=options.seed,
            data_seed=options.seed,
            dataloader_num_workers=options.workers,
            dataloader_persistent_workers=options.workers > 0,
            remove_unused_columns=False,
            logging_steps=10,
            save_strategy="steps",
            save_steps=500 if size == "0.6b" else 250,
            save_total_limit=3,
            report_to="none",
        ),
        train_dataset=dataset,
        data_collator=Collator(processor),
        optimizers=(_optimizer(model), None),
    )
    trainer.head = head
    trainer.eos_id = processor.tokenizer.convert_tokens_to_ids(processor.tokenizer.eos_token)
    trainer.model_accepts_loss_kwargs = False  # see the module docstring
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(out)))
    model.save_pretrained(str(out / "final"))
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    return out / "final"


class AnswerHead(nn.Module):
    """Compute logits only for the last ``keep`` positions.

    Padding is on the left, so all answers end at the last position. Skipping the prompt and the
    audio placeholders saves most of the memory of 150,000-wide logits.
    """

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.head = head
        self.keep = 0

    # transformers ties this weight to the embeddings through the attribute, so it must be reachable.
    @property
    def weight(self) -> Any:
        return self.head.weight

    @weight.setter
    def weight(self, value: Any) -> None:
        self.head.weight = value

    def forward(self, hidden_states: Tensor) -> Any:
        return self.head(hidden_states[:, -self.keep :] if self.keep else hidden_states)


class Collator:
    """Turn manifest rows into a padded batch whose labels cover the answers only."""

    def __init__(self, processor: Any) -> None:
        self._processor = processor

    def __call__(self, rows: list[dict[str, Any]]) -> Batch:
        audio = [_read_wav(row["audio"]) for row in rows]
        prefixes = [row["prefix"] for row in rows]
        end = self._processor.tokenizer.eos_token
        complete = [prefix + row["text"] + end for prefix, row in zip(prefixes, rows, strict=True)]
        batch: Batch = dict(self._processor(text=complete, audio=audio, return_tensors="pt", padding=True))
        prompts = self._processor(text=prefixes, audio=audio, return_tensors="pt", padding=True)
        prompt_lengths = prompts["attention_mask"].sum(dim=1).tolist()
        batch["labels"] = answer_labels(batch["input_ids"], batch["attention_mask"], prompt_lengths)
        return batch


class AsrTrainer(Trainer):  # type: ignore[misc]  # transformers is untyped here
    head: AnswerHead
    eos_id: int

    def compute_loss(
        self, model: Any, inputs: Batch, return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        labels: Tensor = inputs.pop("labels")
        first_answer = int((labels != IGNORE).any(dim=0).nonzero()[0])
        # One position before the first answer token, because it predicts that token.
        keep = labels.shape[1] - first_answer + 1
        self.head.keep = keep
        try:
            outputs = model(**inputs)
        finally:
            self.head.keep = 0
        loss = asr_loss(outputs.logits, labels[:, -keep:], self.eos_id).total
        return (loss, outputs) if return_outputs else loss

    def _prepare_inputs(self, inputs: Batch) -> Batch:
        prepared: Batch = super()._prepare_inputs(inputs)
        for name, value in prepared.items():
            if torch.is_tensor(value) and value.is_floating_point():
                prepared[name] = value.to(torch.bfloat16)
        return prepared


def answer_labels(input_ids: Tensor, attention_mask: Tensor, prompt_lengths: list[int]) -> Tensor:
    """Copy ``input_ids`` and hide padding and prompt, whichever side the padding is on."""
    labels = input_ids.masked_fill(attention_mask == 0, IGNORE)
    for row, length in enumerate(prompt_lengths):
        real = attention_mask[row].nonzero(as_tuple=True)[0]
        labels[row, real[:length]] = IGNORE
    return labels


def _prepare_model(model: Any) -> tuple[Any, AnswerHead]:
    _forward_to_thinker(type(model))
    model.generation_config = GenerationConfig.from_model_config(model.config)
    model.requires_grad_(False)
    model = get_peft_model(
        model,
        LoraConfig(
            r=RANK,
            lora_alpha=ALPHA,
            lora_dropout=DROPOUT,
            target_modules=f"({DECODER_LAYERS})|({ENCODER_LAYERS})",
            bias="none",
        ),
    )
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    thinker = next(
        m for name, m in model.named_modules() if name.endswith("thinker") and hasattr(m, "lm_head")
    )
    thinker.lm_head = AnswerHead(thinker.lm_head)
    for layer in thinker.model.layers:
        layer.compile(dynamic=True)
    return model.cuda(), thinker.lm_head


def _forward_to_thinker(model_class: Any) -> None:
    """The qwen-asr wrapper has no forward of its own; training needs the one of the inner model."""

    def forward(self: Any, **inputs: Any) -> Any:
        return self.thinker.forward(**inputs)

    model_class.forward = forward


def _optimizer(model: Any) -> torch.optim.Optimizer:
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for name, p in trainable if "audio_tower" not in name], "lr": LEARNING_RATE},
        {"params": [p for name, p in trainable if "audio_tower" in name], "lr": ENCODER_LEARNING_RATE},
    ]
    return torch.optim.AdamW(groups, weight_decay=0.0, fused=True)


def _read_manifest(manifest: Path, processor: Any) -> Any:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{manifest} is empty")
    prompts = {str(row.get("prompt") or "") for row in rows}
    prefixes = {prompt: _prefix(processor, prompt) for prompt in prompts}
    return Dataset.from_list(
        [
            {
                "audio": row["audio"],
                "text": row["text"],
                "prefix": prefixes[str(row.get("prompt") or "")],
                "length": float(row["length"]),
            }
            for row in rows
        ]
    )


def _prefix(processor: Any, prompt: str) -> str:
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": [{"type": "audio", "audio": None}]},
    ]
    return str(processor.apply_chat_template([messages], add_generation_prompt=True, tokenize=False)[0])


def _read_wav(path: str) -> Any:
    samples, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path} is {rate} Hz; training audio must be {SAMPLE_RATE} Hz mono")
    return samples
