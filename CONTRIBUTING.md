# Contributing

```bash
git clone https://github.com/maxkuo-gc/qwen3-asr-zh-tw && cd qwen3-asr-zh-tw
uv sync --extra eval --extra train
uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest
```

Tests use tiny tensors and a fake engine, so they need neither a GPU nor a download. Changes to the loss, the collator, the encoder windows or the merge change the released recipe: say in the pull request how you checked the result.
