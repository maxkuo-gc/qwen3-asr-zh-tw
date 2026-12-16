"""Transcribe a test set to a JSONL file that can be resumed, scored and compared."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from qwen3_asr_zh_tw.evaluation.datasets import Clip, iterate_clips
from qwen3_asr_zh_tw.transcriber import Backend

Progress = Callable[[int, str], None]


def transcribe_set(
    name: str,
    backend: Backend,
    output: Path,
    *,
    language: str | None = None,
    limit: int | None = None,
    concurrency: int = 1,
    progress: Progress | None = None,
) -> list[Clip]:
    """Write one ``{"id", "text"}`` line per clip and return the clips that were covered.

    Clips already in ``output`` are skipped, so an interrupted run continues where it stopped.
    ``concurrency`` is the number of clips in flight; use more than one only with a server.
    The text is stored as the model wrote it; scoring ignores Simplified/Traditional differences.
    """
    done = read_outputs(output) if output.exists() else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Start from complete lines only. Appending to half a line would spoil the next result as well.
    output.write_text("".join(_line(key, text) for key, text in done.items()), encoding="utf-8")
    clips: list[Clip] = []
    running: deque[tuple[str, Future[str]]] = deque()
    with output.open("a", encoding="utf-8") as file, ThreadPoolExecutor(concurrency) as pool:

        def write_oldest() -> None:
            clip_id, future = running.popleft()
            file.write(_line(clip_id, future.result()))
            file.flush()

        try:
            for clip, decode in islice(iterate_clips(name), limit):
                clips.append(clip)
                if clip.id not in done:
                    running.append((clip.id, pool.submit(backend.transcribe, decode(), "", language)))
                    if len(running) >= concurrency:
                        write_oldest()
                if progress:
                    progress(len(clips), clip.id)
            while running:
                write_oldest()
        except BaseException:
            # Do not send the clips that are still waiting when one failed or the user stopped the run.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return clips


def read_outputs(path: Path) -> dict[str, str]:
    """Read a results file. A line cut off by an interrupted run is ignored."""
    outputs: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "text" in row:
            outputs[str(row["id"])] = str(row["text"])
    return outputs


def _line(clip_id: str, text: str) -> str:
    return json.dumps({"id": clip_id, "text": text}, ensure_ascii=False) + "\n"
