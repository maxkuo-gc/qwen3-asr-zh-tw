"""Command line: transcribe, evaluate, compare, export-data, train and merge."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from qwen3_asr_zh_tw import __version__
from qwen3_asr_zh_tw.audio import AudioError
from qwen3_asr_zh_tw.models import RELEASES
from qwen3_asr_zh_tw.transcriber import Backend, Transcriber, load_backend

SIZES = tuple(RELEASES)
TEST_SET_NAMES = ("cv19", "ntuml2021", "ascend")
PACKAGE = "qwen3-asr-zh-tw[{extra}] @ git+https://github.com/maxkuo-gc/qwen3-asr-zh-tw"


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.run(args))
    except ModuleNotFoundError as error:
        extra = args.extra
        if extra is None or (error.name or "").startswith("qwen3_asr_zh_tw"):
            raise
        print(
            f"This command needs more packages: pip install '{PACKAGE.format(extra=extra)}'", file=sys.stderr
        )
        print(f"(missing: {error.name})", file=sys.stderr)
        return 1
    except (AudioError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qwen3-asr-zh-tw", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")

    command = commands.add_parser("transcribe", help="turn recordings into text")
    command.set_defaults(run=_transcribe, extra=None)
    command.add_argument("audio", nargs="+", type=Path, help="audio or video files of any length")
    _add_model_options(command)
    command.add_argument(
        "--context", default="", help="names and terms in the recording, separated by spaces"
    )
    command.add_argument(
        "--keep-simplified", action="store_true", help="do not convert to Traditional Chinese"
    )
    command.add_argument("--json", action="store_true", help="print one JSON object per file, with times")

    command = commands.add_parser("evaluate", help="measure the error rate on the public test sets")
    command.set_defaults(run=_evaluate, extra="eval")
    command.add_argument(
        "--sets", nargs="+", choices=TEST_SET_NAMES, default=list(TEST_SET_NAMES), metavar="SET"
    )
    _add_model_options(command)
    command.add_argument(
        "--server", metavar="URL", help="use an OpenAI-compatible server, e.g. http://localhost:8000/v1"
    )
    command.add_argument(
        "--concurrency", type=int, default=8, help="clips sent to the server at once (default: 8)"
    )
    command.add_argument(
        "--out", type=Path, default=Path("results"), help="results folder (default: results)"
    )
    command.add_argument("--name", help="name of this run (default: the model name)")
    command.add_argument("--limit", type=int, help="only the first N clips of each set, for a quick check")

    command = commands.add_parser("compare", help="compare two evaluated models with confidence intervals")
    command.set_defaults(run=_compare, extra="eval")
    command.add_argument("baseline", type=Path, help="results folder of the first model")
    command.add_argument("candidate", type=Path, help="results folder of the second model")

    command = commands.add_parser(
        "export-data", help="download the training data as WAV files and a manifest"
    )
    command.set_defaults(run=_export_data, extra="train")
    command.add_argument("out", type=Path)
    command.add_argument("--configs", nargs="+", metavar="CONFIG", help="only these parts, for a quick check")

    command = commands.add_parser("train", help="train the LoRA with the released recipe")
    command.set_defaults(run=_train, extra="train")
    command.add_argument("size", choices=SIZES)
    command.add_argument("manifest", type=Path, help="train11.jsonl from export-data, or your own")
    command.add_argument("out", type=Path, help="output folder; run the same command again to resume")
    command.add_argument(
        "--batch-size", type=int, help="clips per forward pass; keep the product with --grad-acc at 32"
    )
    command.add_argument("--grad-acc", type=int, help="forward passes per step")
    command.add_argument("--epochs", type=float)
    command.add_argument("--max-steps", type=int, default=-1, help="stop early, for a quick check")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--workers", type=int, default=4)

    command = commands.add_parser("merge", help="merge a trained LoRA into the base model")
    command.set_defaults(run=_merge, extra="train")
    command.add_argument("size", choices=SIZES)
    command.add_argument("adapter", type=Path, help="the final folder written by train")
    command.add_argument("out", type=Path)
    command.add_argument(
        "--base", type=Path, help="base model folder (default: download the revision we used)"
    )
    command.add_argument(
        "--mlx", type=Path, metavar="DIR", help="also write an 8-bit MLX model (Apple Silicon)"
    )
    return parser


def _add_model_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--model", default="1.7b", help="1.7b (default), 0.6b, a Hugging Face id or a folder"
    )
    command.add_argument("--backend", choices=("auto", "mlx", "torch"), default="auto")
    command.add_argument("--language", help='for example "Chinese"; left out, the model decides')


def _transcribe(args: argparse.Namespace) -> int:
    missing = [str(path) for path in args.audio if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"No such audio file: {', '.join(missing)}")
    asr = Transcriber(args.model, backend=args.backend)
    for path in args.audio:
        result = asr.transcribe(
            path, context=args.context, language=args.language, traditional=not args.keep_simplified
        )
        if args.json:
            print(json.dumps({"file": str(path), **asdict(result)}, ensure_ascii=False), flush=True)
        else:
            if len(args.audio) > 1:
                print(f"# {path}")
            print(result.text, flush=True)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from qwen3_asr_zh_tw.evaluation.runner import read_outputs, transcribe_set
    from qwen3_asr_zh_tw.evaluation.scoring import summarize

    backend: Backend
    if args.server:
        from qwen3_asr_zh_tw.backends.server import ServerBackend

        backend = ServerBackend(args.server, args.model)
    else:
        backend = load_backend(args.model, args.backend)
    folder = args.out / (args.name or args.model.rstrip("/").split("/")[-1])
    print(f"{'set':<12}{'clips':>7}{'error rate':>12}{'loops':>7}")
    for name in args.sets:
        path = folder / f"{name}.jsonl"
        clips = transcribe_set(
            name,
            backend,
            path,
            language=args.language,
            limit=args.limit,
            concurrency=args.concurrency if args.server else 1,
            progress=_show_progress(name),
        )
        score = summarize(clips, read_outputs(path))
        print(f"\r{name:<12}{score.clips:>7}{score.error_rate:>11.2f}%{score.loops:>7}", flush=True)
    print(f"Outputs are in {folder}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from qwen3_asr_zh_tw.evaluation.datasets import load_clips
    from qwen3_asr_zh_tw.evaluation.runner import read_outputs
    from qwen3_asr_zh_tw.evaluation.scoring import compare

    shared = [
        s for s in TEST_SET_NAMES if all((d / f"{s}.jsonl").exists() for d in (args.baseline, args.candidate))
    ]
    if not shared:
        raise FileNotFoundError("The two folders have no test set in common; run evaluate for both first")
    print(f"{'set':<12}{'clips':>7}{'baseline':>10}{'candidate':>11}{'difference (95% CI)':>28}")
    for name in shared:
        outputs = [read_outputs(d / f"{name}.jsonl") for d in (args.baseline, args.candidate)]
        c = compare(load_clips(name), *outputs)
        interval = f"{c.difference:+.2f} ({c.low:+.2f} to {c.high:+.2f})"
        print(f"{name:<12}{c.clips:>7}{c.baseline:>9.2f}%{c.candidate:>10.2f}%{interval:>28}")
    return 0


def _export_data(args: argparse.Namespace) -> int:
    from qwen3_asr_zh_tw.training.data import export_training_data

    manifest = export_training_data(args.out, configs=args.configs)
    print(f"Wrote {manifest}")
    return 0


def _train(args: argparse.Namespace) -> int:
    # Batches differ a lot in length; without this the allocator fragments and runs out of memory.
    # PyTorch reads it once, so it has to be set before PyTorch is imported.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    from qwen3_asr_zh_tw.training.train import TrainingOptions, train

    adapter = train(
        args.size,
        args.manifest,
        args.out,
        TrainingOptions(
            batch_size=args.batch_size,
            gradient_accumulation=args.grad_acc,
            epochs=args.epochs,
            max_steps=args.max_steps,
            seed=args.seed,
            workers=args.workers,
        ),
    )
    print(f"The adapter is in {adapter}. Next: qwen3-asr-zh-tw merge {args.size} {adapter} <output folder>")
    return 0


def _merge(args: argparse.Namespace) -> int:
    from qwen3_asr_zh_tw.training.merge import merge_release

    merge_release(args.size, args.adapter, args.out, base=args.base)
    print(f"Wrote {args.out}")
    if args.mlx:
        from qwen3_asr_zh_tw.training.mlx_convert import convert_to_mlx

        convert_to_mlx(args.out, args.mlx)
        print(f"Wrote {args.mlx}")
    return 0


def _show_progress(name: str):  # type: ignore[no-untyped-def]  # the return type needs the eval extra
    def show(count: int, clip_id: str) -> None:
        if sys.stderr.isatty() and count % 10 == 0:
            print(f"\r{name}: {count} clips", end="", file=sys.stderr, flush=True)

    return show


if __name__ == "__main__":
    sys.exit(main())
