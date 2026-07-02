from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from ..models import CanonicalRecord

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    (
        "PHONE",
        re.compile(r"(?<![\w.-])\+?\d{1,3}[ .-]\d{2,4}(?:[ .-]\d{2,4}){1,3}(?![\w.-])"),
    ),
]


def scrub_text(text: str) -> str:
    """
    Masks common PII patterns with typed placeholders, using regexes only.

    Input:
    - text: the text to scrub.

    Output:
    - The text with emails, SSNs, card numbers, IPv4 addresses, and phone
      numbers replaced by [EMAIL], [SSN], [CARD], [IP], [PHONE]. Pattern order
      matters: more specific number shapes run before the phone regex.
    """
    for name, pattern in _PATTERNS:
        text = pattern.sub(f"[{name}]", text)
    return text


def scrub_records(records: Iterable[CanonicalRecord]) -> Iterator[CanonicalRecord]:
    """
    Applies scrub_text to every record.

    Input:
    - records: iterable of CanonicalRecord to scrub.

    Output:
    - A lazy iterator of CanonicalRecord with scrubbed text, original order
      kept.

    Interacts with:
    - scrub_text: does the per-record work.
    """
    for rec in records:
        yield CanonicalRecord(
            id=rec.id,
            text=scrub_text(rec.text),
            metadata=rec.metadata,
            label=rec.label,
        )
