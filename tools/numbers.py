"""Reading numbers out of text, so that figures can be compared with their source."""

from __future__ import annotations

import re
from dataclasses import dataclass

SCALES = {"thousand": 1e3, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12, "tn": 1e12}
_SCALE = "|".join(SCALES)
_NUMBER = re.compile(rf"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)(?:[\s-]?({_SCALE})\b)?", re.IGNORECASE)
_UNITS = "one two three four five six seven eight nine".split()
_TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORDS = {w: i for i, w in enumerate(_UNITS, 1)} | {w: i for i, w in enumerate(_TEENS, 10)}
_WORDS |= {w: i * 10 for i, w in enumerate(_TENS, 2)}
_WORDS |= {f"{t}{sep}{u}": _WORDS[t] + _WORDS[u] for t in _TENS for u in _UNITS for sep in "- "}
_WORD_NUMBER = re.compile(rf"\b({'|'.join(sorted(_WORDS, key=len, reverse=True))})(?:\s+({_SCALE}))?\b", re.IGNORECASE)


@dataclass(frozen=True)
class Amount:
    written: float  # 2.5 in "2.5 million"
    value: float  # 2500000
    precision: float  # the size of the last digit written: 100000
    text: str


def amounts_in(text: str) -> list[Amount]:
    """Numbers written with digits, with any scale word applied."""
    found = []
    for number, scale in _NUMBER.findall(re.sub(r"\u2212(?=\d)", "-", text)):
        plain = number.replace(",", "").rstrip(".")
        written = float(plain)
        factor = SCALES[scale.lower()] if scale else 1.0
        decimals = len(plain.partition(".")[2])
        found.append(Amount(written, written * factor, 10**-decimals * factor, f"{number.rstrip(',')} {scale}".strip()))
    return found


def values_in(text: str) -> list[float]:
    """Every value a text supports: digits, scaled digits, and numbers written as words."""
    values = []
    for amount in amounts_in(text):
        values += [amount.written, amount.value]
    for word, scale in _WORD_NUMBER.findall(text):
        value = float(_WORDS[word.lower()])
        values += [value, value * SCALES[scale.lower()]] if scale else [value]
    return values


def matches(amount: Amount, known: list[float]) -> bool:
    """Whether a known value, rounded as coarsely as the text is written, gives this amount."""
    allowed = amount.precision / 2 * (1 + 1e-9)
    return any(abs(abs(value) - abs(amount.value)) <= allowed for value in known)


def unit_scale(unit: str) -> float:
    words = re.findall(r"[a-z]+", unit.lower())
    return next((SCALES[w] for w in words if w in SCALES), 1.0)
