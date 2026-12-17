"""Read-only evidence extraction, never authority or a memory mutation."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class CorrectionCandidate:
    before: Span
    after: Span


_START = re.compile(r"\A\s*(?:en la página [0-9.]+[, :]\s*)?donde\s+dice\s*:?\s*", re.I)
_MIDDLE = re.compile(r"\bdebe\s+decir\s*:?\s*", re.I)
_MARKERS = re.compile(r"\b(?:donde\s+dice|debe\s+decir)\b", re.I)
_UNCERTAIN = re.compile(r"\b(?:quizás?|tal vez|proponemos|propuesta|borrador|podría|si se aprueba)\b", re.I)


def _literal(text: str, start: int, end: int, separators: str) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while start < end and (text[end - 1].isspace() or text[end - 1] in separators):
        end -= 1
    if start == end:
        return None
    brackets = {"«": "»", '"': '"', "“": "”"}
    if text[start] in brackets:
        if text[end - 1] != brackets[text[start]] or end - start < 3:
            return None
        start += 1
        end -= 1
    value = text[start:end]
    if (not value.strip() or len(value) > 400 or any(ch in value for ch in '«»"“”¿?')
            or _UNCERTAIN.search(value)):
        return None
    return Span(start, end, value)


def extract_explicit_correction(text: str) -> CorrectionCandidate | None:
    """Return original spans only. Trust, scope and effective time are separate."""
    if len(text) > 1000 or len(_MARKERS.findall(text)) != 2:
        return None
    head = _START.match(text)
    if head is None:
        return None
    middle = _MIDDLE.search(text, head.end())
    if middle is None:
        return None
    before = _literal(text, head.end(), middle.start(), ",;")
    after = _literal(text, middle.end(), len(text), ".")
    if before is None or after is None or before.text.strip().casefold() == after.text.strip().casefold():
        return None
    return CorrectionCandidate(before, after)
