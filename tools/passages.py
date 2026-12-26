"""Finds the passages of long texts that bear on a question or a claim."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection, Iterable, Iterator

from models.claim import Claim
from models.source import Source
from tools.source_evaluator import search_terms

PASSAGE_CHARS = 450
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\u201c\"])")
# A list of references mentions every keyword and says nothing.
_REFERENCE = re.compile(
    r"arXiv preprint|\barXiv:\d|\bIn Proceedings\b|\bIn International Conference\b|\bdoi\.org|\bpp?\. ?\d+"
    r"|, pages \d+|\bPMLR\b|\b(?:19|20)\d{2}[a-z]?\. (?=[A-Z])|\((?:19|20)\d{2}\)\. |, (?:19|20)\d{2}[a-z]?\.(?: |$)"
    r"|\b[A-Z][a-z]+, [A-Z]\.,|, and (?:[A-Z][\w.-]+ ){1,3}(?:19|20)\d{2}\.|, and (?:[A-Z]\w+ ?){2,3}\.$|^\[\d+\] [A-Z]"
)


def stem(word: str) -> str:
    """The first letters without a plural s, so that "models" matches "model" and "improved" "improves"."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:6]


def terms(text: str) -> list[str]:
    """The stems of the meaningful words. Unlike search_terms, short numbers such as "3" count."""
    words = search_terms(text) + re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.]*\w)", text)
    return list(dict.fromkeys(stem(w) for w in words))


def names_in(text: str) -> set[str]:
    """Stems of words such as "GPTQ" or "HybridQuant", which say what a claim is about."""
    return {stem(w.lower()) for w in re.findall(r"\b\w*[a-zA-Z]\w*[A-Z]\w*\b", text)}


def subject_of(text: str) -> str:
    """The first distinctive name in a claim, such as "GPTQ" or "HybridQuant", or nothing.

    Short abbreviations are left out, because other sources may write them in full ("US", "LLMs").
    """
    for word in re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", text):
        name = word.removesuffix("s")
        capitals = sum(c.isupper() for c in name)
        if capitals >= 4 or (capitals >= 2 and not name.isupper()):
            return name
    return ""


def mentions(text: str, name: str) -> bool:
    return not name or re.search(rf"(?<![^\W_]){re.escape(name)}(?![^\W\d_]{{2}})", text, re.IGNORECASE) is not None


# Words that say how something turned out: worse, better or the same.
_OUTCOME = re.compile(
    r"\b(?:drop|declin|los[est]|degrad|decreas|reduc|lower|fall|fell|worse|suffer|deteriorat|fewer|less|weak|fail"
    r"|collaps|down\b|increas|improv|gain|ris[ei]|rose|higher|grow|grew|better|enhanc|boost|superior|outperform"
    r"|benefi|effective|up\b|maintain|preserv|retain|retention|surviv|same\b|similar|near|comparabl|unchanged"
    r"|stable|robust|minimal|negligibl|mixed|significant)",
    re.IGNORECASE,
)


def states_outcome(text: str) -> bool:
    return _OUTCOME.search(text) is not None


def sentences(text: str) -> list[str]:
    return _SENTENCE_END.split(text.strip())


def split_passages(text: str, size: int = PASSAGE_CHARS) -> list[str]:
    """Consecutive pieces of whole sentences, each within one paragraph."""
    passages = []
    for paragraph in text.split("\n"):
        current = ""
        for sentence in sentences(paragraph):
            while len(sentence) > 2 * size:  # A table, or text without full stops.
                cut = sentence.rfind(" ", 0, size) + 1 or size
                passages += [current] if current else []
                current = ""
                passages.append(sentence[:cut].strip())
                sentence = sentence[cut:]
            if current and len(current) + len(sentence) > size:
                passages.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            passages.append(current)
    return passages


def is_reference(passage: str) -> bool:
    return len(_REFERENCE.findall(passage)) >= 2


class PassageIndex:
    """Scores passages by the wanted words they contain, the rarer words counting more."""

    def __init__(self, passages: Iterable[str]):
        self.passages = [p for p in passages if len(p) >= 25 and not is_reference(p)]
        self._terms = [set(terms(p)) for p in self.passages]
        self._frequency = Counter(t for found in self._terms for t in found)

    def _weight(self, term: str) -> float:
        return math.log(1 + len(self.passages) / (1 + self._frequency[term]))

    def score(self, wanted: list[str], names: Collection[str] = ()) -> list[float]:
        """For each passage, the share of the wanted words that it contains, from 0 to 1."""
        weights = {t: self._weight(t) * (2 if t in names else 1) for t in wanted}
        total = sum(weights.values()) or 1
        return [sum(weights[t] for t in weights if t in found) / total for found in self._terms]

    def repeats(self, index: int, chosen: Iterable[int]) -> bool:
        """Papers often come with the same abstract twice."""
        own = self._terms[index]
        return any(len(own & self._terms[i]) > 0.8 * min(len(own), len(self._terms[i])) for i in chosen)


def relevant_excerpt(text: str, question: str, limit: int) -> str:
    """The passages that best match the question, in their original order."""
    if len(text) <= limit:
        return text
    index = PassageIndex(split_passages(text))
    scores = index.score(terms(question))
    ranked = []
    for number, (passage, score) in enumerate(zip(index.passages, scores, strict=True)):
        # The opening says what the text is about, and figures are what a report needs.
        score += 0.3 * (number < 3) + 0.05 * bool(re.search(r"\d", passage))
        ranked.append((-score, number))
    chosen: list[int] = []
    used = 0
    for _, number in sorted(ranked):
        size = len(index.passages[number]) + 1
        if used + size <= limit and not index.repeats(number, chosen):
            chosen.append(number)
            used += size
    return "\n".join(index.passages[n] for n in sorted(chosen)) or text[:limit]


def best_passages(
    claims: list[Claim], sources: list[Source], per_claim: int, per_source: int, enough: float = 0.27
) -> Iterator[tuple[Claim, str, str]]:
    """(claim, source id, passage) for the passages most like each claim, in sources it does not cite yet.

    Only a word search: it shows an agent where to look, and says nothing about whether a passage
    supports the claim or contradicts it. The most important claims come first.
    """
    pieces = [(s, p) for s in sources if s.content for p in split_passages(s.content)]
    pieces = [(s, p) for s, p in pieces if len(p) >= 25 and not is_reference(p)]
    index = PassageIndex(p for _, p in pieces)
    rank = {"high": 0, "medium": 1, "low": 2}
    for claim in sorted(claims, key=lambda c: rank[c.importance]):
        subject = subject_of(claim.text)
        # A paper about another method cannot confirm this one, however similar its words.
        skip = {e.source_id for e in claim.evidence} | {s.id for s in sources if not mentions(s.content, subject)}
        scores = index.score(terms(claim.text), names_in(claim.text))
        ranked = sorted((-s, n) for n, s in enumerate(scores) if s >= enough and pieces[n][0].id not in skip)
        chosen: list[int] = []
        for _, number in ranked:
            source_id = pieces[number][0].id
            if sum(pieces[n][0].id == source_id for n in chosen) < per_source and not index.repeats(number, chosen):
                chosen.append(number)
                yield claim, source_id, pieces[number][1]
            if len(chosen) == per_claim:
                break


def passages_for_claims(claims: list[Claim], sources: list[Source], most_chars: int) -> list[tuple[str, str]]:
    """Passages for an agent to read with the claims, as (heading, passage)."""
    found: dict[tuple[str, str], list[str]] = {}
    used = 0
    for claim, source_id, passage in best_passages(claims, sources, per_claim=4, per_source=2):
        key = (source_id, passage)
        if key not in found:
            if used + len(passage) > most_chars:
                continue
            used += len(passage)
        found.setdefault(key, []).append(claim.id)
    return [(f"[{source}] passage that may bear on {', '.join(ids)}", text) for (source, text), ids in found.items()]
