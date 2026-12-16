# qwen3-asr-zh-tw

Speech recognition for Taiwan Mandarin and Mandarin–English code-switching. This repository transcribes recordings, reproduces the benchmark numbers and contains the complete training recipe of [Qwen3-ASR-1.7B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW) and [Qwen3-ASR-0.6B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW).

[繁體中文](README.zh-TW.md) · [Try it in your browser](https://huggingface.co/spaces/Maxkuo/taiwan-mandarin-asr-comparison) · [Training data](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-zh-TW-train)

```bash
pip install git+https://github.com/maxkuo-gc/qwen3-asr-zh-tw
qwen3-asr-zh-tw transcribe meeting.m4a
```

The same two lines work on Apple Silicon (8-bit MLX) and on Linux with an NVIDIA GPU (the official qwen-asr package); on Windows, use WSL. Python 3.11 to 3.13. Install [ffmpeg](https://ffmpeg.org) to read phone recordings and video; WAV, FLAC, OGG and MP3 work without it. The first run downloads the model: 2.2 GB on a Mac, 4.7 GB elsewhere.

## Results

Error rate in percent, lower is better. Chinese is counted by character and English by word.

| Test set | 1.7B-zh-TW | 0.6B-zh-TW | Qwen3-ASR-1.7B | TEA-ASR-1.1 | Breeze-ASR-25 |
|---|---|---|---|---|---|
| Common Voice 19 zh-TW, read sentences | **3.17** | 4.46 | 3.75 | 3.62 | 7.09 |
| NTUML2021, university lectures | **5.41** | 5.78 | 8.87 | 6.42 | 8.66 |
| ASCEND, code-switching recorded in Hong Kong | **8.34** | 9.57 | 10.13 | 9.57 | 17.17 |
| Legislative Yuan, substitutions and deletions | 5.82 | 6.82 | 5.85 | 6.69 | **5.50** |

1.7B-zh-TW, TEA-ASR-1.1 and Breeze-ASR-25 ran in BF16, 0.6B-zh-TW and Qwen3-ASR-1.7B in FP8. The [model card](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW#results) has more test sets, confidence intervals and the limitations.

## Transcribe

```bash
qwen3-asr-zh-tw transcribe interview.mp3 meeting.mp4          # any number of files, any length
qwen3-asr-zh-tw transcribe standup.wav --context "Kubernetes Terraform 王小明"   # names and terms to expect
qwen3-asr-zh-tw transcribe interview.mp3 --model 0.6b         # smaller and faster
qwen3-asr-zh-tw transcribe interview.mp3 --json               # with the start and end of each piece
```

```python
from qwen3_asr_zh_tw import Transcriber

asr = Transcriber("1.7b")
print(asr.transcribe("meeting.m4a", context="Kubernetes Terraform").text)
```

Recordings longer than 30 seconds are cut at quiet points, because the models were trained on clips of up to 30 seconds. The model now and then writes Simplified characters, so the output is converted to Traditional; `--keep-simplified` leaves it as it is. There are no speaker labels and no word times.

For many users at once, serve the model with vLLM (0.34.0 works): `vllm serve Maxkuo/Qwen3-ASR-1.7B-zh-TW`. To run it without Python, there are [GGUF files](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-GGUF) for transcribe.cpp and the Handy dictation app.

## Reproduce the benchmark

```bash
pip install "qwen3-asr-zh-tw[eval] @ git+https://github.com/maxkuo-gc/qwen3-asr-zh-tw"
qwen3-asr-zh-tw evaluate --model 1.7b --limit 50              # a quick check
qwen3-asr-zh-tw evaluate --model 1.7b                         # all three public sets
```

This downloads the public test sets, transcribes them and prints the error rates. An interrupted run continues where it stopped. [docs/evaluation.md](docs/evaluation.md) explains how to get the published numbers, evaluate any other model and compare two models with confidence intervals.

## Fine-tune

```bash
pip install "qwen3-asr-zh-tw[train] @ git+https://github.com/maxkuo-gc/qwen3-asr-zh-tw"
qwen3-asr-zh-tw export-data data                              # 13 GB of audio and the training list
qwen3-asr-zh-tw train 0.6b data/train11.jsonl runs/0.6b       # needs an NVIDIA GPU with 8 GB
qwen3-asr-zh-tw merge 0.6b runs/0.6b/final my-model
qwen3-asr-zh-tw transcribe meeting.m4a --model my-model --backend torch
```

[docs/training.md](docs/training.md) covers your own data, the hardware, and what we learned: why a fine-tuned model invents sentences on silence, and why the decoder is merged only in part.

## License

The code is [Apache-2.0](LICENSE); parts of it are adapted from [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR), see [NOTICE](NOTICE). The model weights are CC BY-SA 4.0 and each part of the training data keeps its own license, listed on the [dataset card](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-zh-TW-train).

Found audio the model gets wrong? Tell us in the [model discussions](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW/discussions): what was said, what the model wrote, and what kind of recording it was. Please do not post recordings of other people without their consent.
