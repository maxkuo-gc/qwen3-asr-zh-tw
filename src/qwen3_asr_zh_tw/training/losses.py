"""The training loss: cross-entropy plus two terms that keep the model from repeating itself."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

IGNORE = -100


@dataclass(frozen=True)
class LossParts:
    total: Tensor
    cross_entropy: Tensor
    repetition: Tensor | None
    """Unlikelihood of copying what followed the same three tokens before; None if nothing could repeat."""
    end_of_sequence: Tensor | None
    """Cross-entropy at the end token, which is added once more; None if the batch has none."""


def asr_loss(logits: Tensor, labels: Tensor, eos_id: int) -> LossParts:
    """Compute the loss of the released recipe.

    Args:
        logits: (batch, tokens, vocabulary). Position i predicts ``labels[:, i + 1]``.
        labels: (batch, tokens), with -100 everywhere except on the answer.
        eos_id: the end-of-sequence token.
    """
    predicted, targets = logits[:, :-1], labels[:, 1:]
    answer = targets != IGNORE
    cross_entropy = F.cross_entropy(predicted[answer].float(), targets[answer])
    total = cross_entropy

    repetition = _repetition_loss(predicted, targets)
    if repetition is not None:
        total = total + repetition

    end_of_sequence = None
    at_end = targets == eos_id
    if bool(at_end.any()):
        end_of_sequence = F.cross_entropy(predicted[at_end].float(), targets[at_end])
        total = total + end_of_sequence
    return LossParts(total, cross_entropy, repetition, end_of_sequence)


def repeat_negatives(answer: list[int], n: int = 3) -> list[tuple[int, int]]:
    """Find the tokens that would start a repetition.

    If the ``n`` tokens before position j occurred earlier, copying the token that followed them
    then would begin a loop. Returns (j, that token), unless the reference really repeats there.
    """
    negatives: list[tuple[int, int]] = []
    followers: dict[tuple[int, ...], set[int]] = {}
    for j in range(n, len(answer)):
        key = tuple(answer[j - n : j])
        seen = followers.setdefault(key, set())
        negatives += [(j, token) for token in seen if token != answer[j]]
        seen.add(answer[j])
    return negatives


def _repetition_loss(predicted: Tensor, targets: Tensor) -> Tensor | None:
    rows: list[int] = []
    columns: list[int] = []
    tokens: list[int] = []
    for row, target in enumerate(targets.cpu()):
        positions = (target != IGNORE).nonzero(as_tuple=True)[0]
        for j, token in repeat_negatives(target[positions].tolist()):
            rows.append(row)
            columns.append(int(positions[j]))
            tokens.append(token)
    if not rows:
        return None
    log_probabilities = torch.log_softmax(predicted[rows, columns].float(), dim=-1)
    index = torch.tensor(tokens, device=log_probabilities.device)[:, None]
    probabilities = log_probabilities.gather(1, index).exp().squeeze(1)
    return -torch.log((1 - probabilities).clamp(min=1e-5)).mean()
