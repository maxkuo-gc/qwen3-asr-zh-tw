"""The parts of training that can go wrong silently: loss, answer mask and encoder windows.

A full run needs a GPU and is not covered here.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from qwen3_asr_zh_tw.encoder_windows import window_lengths  # noqa: E402
from qwen3_asr_zh_tw.training.losses import IGNORE, asr_loss, repeat_negatives  # noqa: E402
from qwen3_asr_zh_tw.training.train import AnswerHead, answer_labels  # noqa: E402

EOS = 9


def _logits(predictions: list[int], strength: float = 20.0) -> "torch.Tensor":
    """Logits that put almost all probability on one token per position."""
    return strength * torch.nn.functional.one_hot(torch.tensor([predictions]), 10).float()


def test_copying_after_a_repeated_context_is_a_negative() -> None:
    # After 1 2 3 came 4 the first time and 5 the second time, so copying 4 would start a loop.
    assert repeat_negatives([1, 2, 3, 4, 1, 2, 3, 5]) == [(7, 4)]


def test_a_reference_that_really_repeats_is_not_punished() -> None:
    assert repeat_negatives([1, 2, 3, 4, 1, 2, 3, 4]) == []


def test_repeating_costs_more_than_any_other_mistake() -> None:
    labels = torch.tensor([[IGNORE, 1, 2, 3, 4, 1, 2, 3, 5, EOS]])
    copies = asr_loss(_logits([1, 2, 3, 4, 1, 2, 3, 4, EOS, 0]), labels, EOS)
    differs = asr_loss(_logits([1, 2, 3, 4, 1, 2, 3, 7, EOS, 0]), labels, EOS)
    assert copies.repetition is not None
    assert differs.repetition is not None
    assert copies.cross_entropy == pytest.approx(differs.cross_entropy.item())
    assert copies.total > differs.total + 5


def test_missing_the_end_counts_twice() -> None:
    labels = torch.tensor([[IGNORE, 1, 2, EOS]])
    parts = asr_loss(_logits([1, 2, 3, 0]), labels, EOS)
    assert parts.end_of_sequence is not None
    assert parts.repetition is None
    assert parts.total == pytest.approx((parts.cross_entropy + parts.end_of_sequence).item())


@pytest.mark.parametrize("padding", ["left", "right"])
def test_only_the_answer_is_learned_whichever_side_is_padded(padding: str) -> None:
    long, short = [11, 12, 13, 21, 22], [11, 12, 31]
    pad = [0, 0]
    rows = [long, pad + short if padding == "left" else short + pad]
    mask = [[1] * 5, [0, 0, 1, 1, 1] if padding == "left" else [1, 1, 1, 0, 0]]
    labels = answer_labels(torch.tensor(rows), torch.tensor(mask), prompt_lengths=[3, 2])
    assert [row[row != IGNORE].tolist() for row in labels] == [[21, 22], [31]]


def test_answer_head_computes_the_last_positions_only_when_asked() -> None:
    head = AnswerHead(torch.nn.Linear(4, 7, bias=False))
    hidden = torch.randn(2, 6, 4)
    complete = head(hidden)
    head.keep = 2
    assert torch.equal(head(hidden), complete[:, -2:])


def test_windows_never_cross_clips() -> None:
    assert window_lengths([104, 250, 30], 104) == [104, 104, 104, 42, 30]
