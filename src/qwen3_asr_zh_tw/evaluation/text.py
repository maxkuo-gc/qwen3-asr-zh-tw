"""Text normalization and error counting behind the numbers on the model cards."""

from __future__ import annotations

import contextlib
import re
from functools import cache

import cn2an
from opencc import OpenCC
from rapidfuzz.distance import Levenshtein

_PUNCTUATION = re.compile(r"[^\w\s]|_")
_TOKEN = re.compile(r"[㐀-鿿]|[a-z0-9]+")
# s2tw also rewrites characters that Taiwan uses in both forms; map them back to one.
_VARIANTS = str.maketrans({"臺": "台", "賬": "帳"})


def normalize(text: str) -> list[str]:
    """Split text into scoring tokens: one per Chinese character, one per English word or number.

    Punctuation, case and the difference between Simplified and Traditional are ignored, and
    "15%", "3:30" and "二" / "兩" are brought to one spoken form.
    """
    text = _converter().convert(text).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(\d+):00", r"\1點", text)
    text = re.sub(r"(\d+):30", r"\1點半", text)
    text = re.sub(r"(\d+):(\d{2})", r"\1點\2分", text)
    text = re.sub(r"(\d+)\s*ms(?![a-z])", r"\1毫秒", text)
    text = text.replace("％", "%").replace("-", " ")
    # cn2an raises on number-like text it cannot read, such as a version string; keep that as written.
    with contextlib.suppress(ValueError):
        text = cn2an.transform(text, "an2cn")
    text = text.replace("兩", "二").replace("美元", "美金").translate(_VARIANTS)
    return _TOKEN.findall(_PUNCTUATION.sub(" ", text))


def count_errors(reference: list[str], output: list[str]) -> int:
    """Substitutions, deletions and insertions between two token lists."""
    return int(Levenshtein.distance(reference, output))


def is_loop(reference: list[str], output: list[str]) -> bool:
    """Whether the model got stuck repeating itself: far more output than was said."""
    return len(output) > 3 * len(reference) and len(output) - len(reference) >= 30


@cache
def _converter() -> OpenCC:
    return OpenCC("s2tw")
