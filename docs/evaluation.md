# Evaluation

## Test sets

`evaluate` downloads these from the Hugging Face Hub, at the revisions we measured on.

| Name | Clips | Source | License |
|---|---|---|---|
| `cv19` | 5,013 | [Common Voice 19 zh-TW](https://huggingface.co/datasets/JacobLinCool/common_voice_19_0_zh-TW), the whole test split | CC0-1.0 |
| `ntuml2021` | 2,000 | [NTUML2021](https://huggingface.co/datasets/ky552/ML2021_ASR_ST), the first 2,000 test clips | MIT (dataset card) |
| `ascend` | 439 | [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND), every third test clip | CC BY-SA 4.0 |

Two things to keep in mind when reading the numbers. The NTUML2021 clips come from two lectures by the lecturer who is also in the training data, so part of that gain is familiarity with the speaker. The ASCEND clips come from two speakers in Hong Kong.

The other sets on the model card are not included. The Legislative Yuan transcripts are licensed for non-commercial use only, and meetings are scored per session rather than per clip.

## How errors are counted

Substitutions, deletions and insertions over all clips, divided by the number of tokens in the references. A token is one Chinese character, or one English word or number. Punctuation, case and Simplified/Traditional differences do not count, and numbers are brought to one spoken form (`15%` equals 百分之十五). Fillers such as 嗯 count as errors if the reference leaves them out.

The `loops` column is the number of clips where the output is more than three times as long as the reference and at least 30 tokens longer, which means the model got stuck repeating itself.

## Getting exactly the published numbers

The model card numbers were measured through vLLM, with greedy decoding. Start a server and point `evaluate` at it:

```bash
vllm serve Maxkuo/Qwen3-ASR-1.7B-zh-TW --dtype bfloat16
qwen3-asr-zh-tw evaluate --server http://localhost:8000/v1 --model Maxkuo/Qwen3-ASR-1.7B-zh-TW --name 1.7b
```

On an 8 GB card the 1.7B model leaves too little memory for the default settings, and the server stops with "Engine core initialization failed". Limit the clip length and the batch:

```bash
vllm serve Maxkuo/Qwen3-ASR-1.7B-zh-TW --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 1024 --max-num-seqs 16 --limit-mm-per-prompt '{"audio":{"count":1,"length":480000}}'
```

Without `--server` the model runs inside this package: 8-bit MLX on a Mac, BF16 with qwen-asr elsewhere. Expect small differences. On a sample of 2,539 clips the MLX version was within 0.25 points of vLLM with FP8 on every set.

Scoring our stored vLLM outputs with this code gives the model card numbers (3.17, 5.41 and 8.34), and the confidence intervals against TEA-ASR-1.1 also match.

## Other models

Any model behind an OpenAI-compatible transcription endpoint can be measured the same way. Breeze-ASR-25 was called with the language fixed to Chinese:

```bash
vllm serve MediaTek-Research/Breeze-ASR-25 --dtype bfloat16
qwen3-asr-zh-tw evaluate --server http://localhost:8000/v1 --model MediaTek-Research/Breeze-ASR-25 --language zh --name breeze
```

Then compare the two runs:

```bash
qwen3-asr-zh-tw compare results/breeze results/1.7b
```

The difference comes with a 95% paired bootstrap interval from 2,000 resamples. On Common Voice whole speakers are drawn, because the errors of one speaker are related. An interval that contains zero means the test set cannot tell the two models apart.
