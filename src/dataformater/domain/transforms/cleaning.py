from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator

from ..models import CanonicalRecord

_SPACES = re.compile(r"[ \t]+")
_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """
    Normalizes unicode and whitespace in a piece of text.

    Input:
    - text: the raw text.

    Output:
    - NFC-normalized text with control characters removed (newlines and tabs
      survive; tabs collapse into spaces), runs of spaces collapsed to one,
      runs of 3+ newlines collapsed to 2, and outer whitespace stripped.
    """
    text = unicodedata.normalize("NFC", text)
    text = "".join(
        c
        for c in text
        if c in ("\n", "\t") or not unicodedata.category(c).startswith("C")
    )
    text = _SPACES.sub(" ", text)
    text = _NEWLINES.sub("\n\n", text)
    return text.strip()


def clean_records(records: Iterable[CanonicalRecord]) -> Iterator[CanonicalRecord]:
    """
    Applies clean_text to every record and drops records left empty.

    Input:
    - records: iterable of CanonicalRecord to clean.

    Output:
    - A lazy iterator of CanonicalRecord with cleaned text, original order
      kept; records whose text cleans down to nothing are dropped. Streaming,
      so arbitrarily large sources never sit in memory at once.

    Interacts with:
    - clean_text: does the per-record work.
    """
    for rec in records:
        cleaned = clean_text(rec.text)
        if cleaned:
            yield CanonicalRecord(
                id=rec.id, text=cleaned, metadata=rec.metadata, label=rec.label
            )
