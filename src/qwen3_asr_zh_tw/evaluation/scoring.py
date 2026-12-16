"""Error rates and paired confidence intervals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from qwen3_asr_zh_tw.evaluation.datasets import Clip
from qwen3_asr_zh_tw.evaluation.text import count_errors, is_loop, normalize


@dataclass(frozen=True)
class ClipScore:
    errors: int
    tokens: int
    loop: bool


@dataclass(frozen=True)
class Score:
    """The result on one test set. ``error_rate`` is in percent."""

    error_rate: float
    clips: int
    missing: int
    loops: int


@dataclass(frozen=True)
class Comparison:
    """``difference`` is candidate minus baseline in percentage points; negative is better."""

    baseline: float
    candidate: float
    difference: float
    low: float
    high: float
    clips: int


def score_clips(clips: list[Clip], outputs: dict[str, str]) -> dict[str, ClipScore]:
    """Score every clip that has an output and a reference with something to count."""
    scores: dict[str, ClipScore] = {}
    for clip in clips:
        reference = normalize(clip.text)
        if not reference or clip.id not in outputs:
            continue
        output = normalize(outputs[clip.id])
        scores[clip.id] = ClipScore(
            count_errors(reference, output), len(reference), is_loop(reference, output)
        )
    return scores


def summarize(clips: list[Clip], outputs: dict[str, str]) -> Score:
    """Error rate over all tokens, so long clips weigh more than short ones.

    Raises:
        ValueError: no clip has an output, so there is no error rate to report.
    """
    scores = score_clips(clips, outputs)
    tokens = sum(s.tokens for s in scores.values())
    if not tokens:
        raise ValueError("None of the clips has an output to score")
    return Score(
        error_rate=100 * sum(s.errors for s in scores.values()) / tokens,
        clips=len(scores),
        missing=sum(clip.id not in outputs for clip in clips),
        loops=sum(s.loop for s in scores.values()),
    )


def compare(
    clips: list[Clip],
    baseline: dict[str, str],
    candidate: dict[str, str],
    *,
    resamples: int = 2000,
    seed: int = 0,
) -> Comparison:
    """Compare two models on the clips both transcribed, with a 95% paired bootstrap interval.

    Clips of one speaker are drawn together, because their errors are related.
    """
    first, second = score_clips(clips, baseline), score_clips(clips, candidate)
    groups: dict[str, list[str]] = defaultdict(list)
    for clip in clips:
        if clip.id in first and clip.id in second:
            groups[clip.group].append(clip.id)
    if not groups:
        raise ValueError("The two results have no clip in common")

    def per_group(scores: dict[str, ClipScore]) -> np.ndarray:
        return np.array([sum(scores[i].errors for i in ids) for ids in groups.values()], dtype=float)

    tokens = np.array([sum(first[i].tokens for i in ids) for ids in groups.values()], dtype=float)
    a, b = per_group(first), per_group(second)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(resamples):
        drawn = rng.integers(0, len(tokens), len(tokens))
        differences.append(100 * (b[drawn].sum() - a[drawn].sum()) / tokens[drawn].sum())
    low, high = np.percentile(differences, [2.5, 97.5])
    rate_a, rate_b = 100 * a.sum() / tokens.sum(), 100 * b.sum() / tokens.sum()
    return Comparison(
        baseline=float(rate_a),
        candidate=float(rate_b),
        difference=float(rate_b - rate_a),
        low=float(low),
        high=float(high),
        clips=sum(len(ids) for ids in groups.values()),
    )
