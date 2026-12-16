# Training

## Rebuild the released models

```bash
qwen3-asr-zh-tw export-data data
qwen3-asr-zh-tw train 1.7b data/train11.jsonl runs/1.7b
qwen3-asr-zh-tw merge 1.7b runs/1.7b/final Qwen3-ASR-1.7B-zh-TW
```

`train` continues from the last checkpoint when you run the same command again. To check the setup in a few minutes first:

```bash
qwen3-asr-zh-tw export-data small --configs taimecs aishell4_silence nonspeech_synthetic
qwen3-asr-zh-tw train 0.6b small/train11.jsonl runs/test --max-steps 20
```

| | 0.6B | 1.7B |
|---|---|---|
| Steps | 4,186 (2 epochs) | 2,093 (1 epoch) |
| Time on one RTX 5090, shared with other jobs | 1 h 28 min | 1 h 24 min |
| Peak GPU memory | 4.9 GiB | 6.8 GiB |

The 0.6B recipe also trains on an 8 GB card. The 1.7B recipe does not fit there with its default batch; `--batch-size 1 --grad-acc 32` ran for a short test on 8 GB, but we have not done a full run that way. Keep the product of the two at 32.

On Windows with WSL, set `PYTORCH_ALLOC_CONF=` (empty) if training stops with "device not ready".

Training is not bit-for-bit repeatable across GPUs and library versions, so a rerun gives a close model and not the same file. The released runs also started from LoRA matrices that were drawn without a fixed seed; this package fixes it with `--seed`.

This package is a cleaned-up version of the [scripts that trained the released models](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-zh-TW-train/tree/main/scripts). Started from the same LoRA matrices, 20 training steps of the two differ no more than two runs of the original script do. Merging is: `merge` on our released adapters reproduces every tensor of the published weights exactly (checked on Apple Silicon; x86 can differ by rounding).

## Your own data

Write one JSON object per line. Audio must be 16 kHz mono WAV, and clips of up to 30 seconds work best.

```json
{"audio": "/data/0001.wav", "text": "language Chinese<asr_text>我們用 Kubernetes 部署。", "prompt": "", "length": 3.2}
{"audio": "/data/0002.wav", "text": "language Chinese<asr_text>", "prompt": "", "length": 2.0}
```

* `text` is the language, the marker `<asr_text>` and the transcript. Write `language English` for English.
* `prompt` is the optional list of names and terms that a user would pass as context. About half of our clips have one, with words that occur in the clip and words that do not, so the model keeps using the context without copying it.
* `length` is the duration in seconds. Clips of similar length are batched together.
* The second line is a clip without speech. Read the next section before leaving these out.

Add these lines to `train11.jsonl` rather than training on them alone, or the model forgets other kinds of speech.

## What we learned

**Silence needs its own training examples.** Our first 1.7B release wrote a whole invented sentence on 59.5% of 153 real silences. Two things caused it. Speech recordings have about a second of room noise before and after the sentence, so the model learned that this noise is followed by words. And no target was ever empty after `language Chinese`, so a model that had decided the audio was Chinese had no way to stop. Adding clips without speech was not enough as long as all of them were labelled `language None`; about half of the empty targets now follow `language Chinese`. The 2,782 clips (synthetic noise, recorded noise, coughs and 1,107 real silences cut from speech recordings) brought the rate to 0% without changing the accuracy on speech. The same release adds quiet copies of normal speech, so that soft voices are not taken for silence.

**Merge the encoder completely and the decoder in part.** A full merge gained a little more Taiwan Mandarin but cost 2 to 3 points on meetings and mainland Mandarin. Most of the accent gain sits in the audio encoder and most of the forgetting in the decoder.

| | Encoder | Decoder, first third | Middle | Last |
|---|---|---|---|---|
| 0.6B | 1.0 | 0.6 | 0.1 | 0.4 |
| 1.7B | 1.0 | 0.7 | 0.1 | 0.5 |

The strengths were chosen on one half of each test set and checked on the other half and on data that was not used for tuning.

**Penalize repetition during training.** When the last three tokens have occurred before, copying the token that followed them starts a loop. The loss pushes the probability of that token down, unless the reference really repeats, and counts the end-of-sequence token twice.

## Fixes to the official fine-tuning script

These matter for anyone who trains Qwen3-ASR with `finetuning/qwen3_asr_sft.py` (commit `7c6daf7`) and qwen-asr 0.0.6:

1. **The answer mask is wrong for batches larger than one.** The processor pads on the left, but the script hides the first tokens of each row. For every clip except the longest, part of the prompt is learned as if it were the answer.
2. **Gradient accumulation is not averaged.** The model accepts extra keyword arguments, so the Trainer assumes it scales the loss itself. Gradients come out larger by the number of accumulation steps. Setting `trainer.model_accepts_loss_kwargs = False` fixes it.
3. **Without FlashAttention the audio encoder ignores its 8-second windows.** Clips longer than 8 seconds are then encoded differently in training than in vLLM. See [`encoder_windows.py`](../src/qwen3_asr_zh_tw/encoder_windows.py), which this package also uses for transcription.
