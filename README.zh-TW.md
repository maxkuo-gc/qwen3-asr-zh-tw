# qwen3-asr-zh-tw

台灣華語與中英夾雜的語音辨識。這個程式庫可以轉錄錄音、重現評測成績，也附上 [Qwen3-ASR-1.7B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW) 與 [Qwen3-ASR-0.6B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW) 的完整訓練方法。

[English](README.md) · [線上試用](https://huggingface.co/spaces/Maxkuo/taiwan-mandarin-asr-comparison) · [訓練資料](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-zh-TW-train)

```bash
pip install git+https://github.com/maxkuo-gc/qwen3-asr-zh-tw
qwen3-asr-zh-tw transcribe meeting.m4a
```

Apple Silicon 的 Mac（8-bit MLX）和有 NVIDIA 顯示卡的 Linux（官方 qwen-asr 套件）都是這兩行，Windows 請用 WSL。需要 Python 3.11 到 3.13。要讀手機錄音或影片，先裝 [ffmpeg](https://ffmpeg.org)；WAV、FLAC、OGG、MP3 不用裝。第一次執行會下載模型，Mac 是 2.2 GB，其他是 4.7 GB。

## 成績

錯誤率（%），越低越好。中文按字算，英文按詞算。

| 測試集 | 1.7B-zh-TW | 0.6B-zh-TW | Qwen3-ASR-1.7B | TEA-ASR-1.1 | Breeze-ASR-25 |
|---|---|---|---|---|---|
| Common Voice 19 zh-TW，朗讀 | **3.17** | 4.46 | 3.75 | 3.62 | 7.09 |
| NTUML2021，大學課堂 | **5.41** | 5.78 | 8.87 | 6.42 | 8.66 |
| ASCEND，香港錄的中英夾雜對話 | **8.34** | 9.57 | 10.13 | 9.57 | 17.17 |
| 立法院，只算替換與刪除 | 5.82 | 6.82 | 5.85 | 6.69 | **5.50** |

1.7B-zh-TW、TEA-ASR-1.1、Breeze-ASR-25 用 BF16 跑，0.6B-zh-TW 與 Qwen3-ASR-1.7B 用 FP8 跑。其他測試集、信賴區間與限制寫在[模型頁](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW#results)。

## 轉錄

```bash
qwen3-asr-zh-tw transcribe interview.mp3 meeting.mp4          # 幾個檔案、多長都可以
qwen3-asr-zh-tw transcribe standup.wav --context "Kubernetes Terraform 王小明"   # 先告訴它會出現的人名與術語
qwen3-asr-zh-tw transcribe interview.mp3 --model 0.6b         # 比較小、比較快
qwen3-asr-zh-tw transcribe interview.mp3 --json               # 附上每一段的起訖時間
```

```python
from qwen3_asr_zh_tw import Transcriber

asr = Transcriber("1.7b")
print(asr.transcribe("meeting.m4a", context="Kubernetes Terraform").text)
```

模型是用 30 秒以內的片段訓練的，所以超過 30 秒的錄音會先在安靜的地方切開。模型偶爾會寫出簡體字，預設會轉成繁體；想看原始輸出就加 `--keep-simplified`。目前不分辨說話者，也沒有逐字時間。

要給很多人同時用，請用 vLLM 架伺服器（0.34.0 測過可以用）：`vllm serve Maxkuo/Qwen3-ASR-1.7B-zh-TW`。不想裝 Python 的話，有 [GGUF 檔](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-GGUF)，可以給 transcribe.cpp 和離線語音輸入 App Handy 用。

## 重現評測

```bash
pip install "qwen3-asr-zh-tw[eval] @ git+https://github.com/maxkuo-gc/qwen3-asr-zh-tw"
qwen3-asr-zh-tw evaluate --model 1.7b --limit 50              # 先快速試一下
qwen3-asr-zh-tw evaluate --model 1.7b                         # 三份公開測試集全跑
```

它會下載公開的測試集、轉錄，再印出錯誤率。中途停掉，再執行一次會從停下的地方接著跑。怎麼跑出模型頁的數字、怎麼測別的模型、怎麼比較兩個模型，請看 [docs/evaluation.md](docs/evaluation.md)（英文）。

## 微調

```bash
pip install "qwen3-asr-zh-tw[train] @ git+https://github.com/maxkuo-gc/qwen3-asr-zh-tw"
qwen3-asr-zh-tw export-data data                              # 13 GB 的音檔與訓練清單
qwen3-asr-zh-tw train 0.6b data/train11.jsonl runs/0.6b       # 需要 8 GB 的 NVIDIA 顯示卡
qwen3-asr-zh-tw merge 0.6b runs/0.6b/final my-model
qwen3-asr-zh-tw transcribe meeting.m4a --model my-model --backend torch
```

怎麼用自己的資料、需要什麼硬體，還有我們學到的事，都在 [docs/training.md](docs/training.md)（英文）。裡面說明微調後的模型為什麼會在靜音時亂編句子，以及解碼器為什麼只合併一部分。

## 授權

程式碼是 [Apache-2.0](LICENSE)，其中一部分改自 [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)，見 [NOTICE](NOTICE)。模型權重是 CC BY-SA 4.0。訓練資料各有各的授權，列在[資料集頁](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-zh-TW-train)。

有辨識錯的錄音，歡迎到[模型討論區](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW/discussions)告訴我們：原本說什麼、模型寫成什麼、是哪一種錄音。沒有取得對方同意的錄音請不要貼上來。
