from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..domain.models import CanonicalRecord, Chunk, InstructionPair


def chat_rows(pairs: Iterable[InstructionPair]) -> list[dict[str, Any]]:
    """
    Formats instruction pairs as chat rows for fine-tuning.

    Input:
    - pairs: the finished InstructionPair items.

    Output:
    - A list of {"messages": [...]} rows.

    Interacts with:
    - InstructionPair.to_chat: produces each row.
    """
    return [pair.to_chat() for pair in pairs]


def classifier_rows(records: Iterable[CanonicalRecord]) -> list[dict[str, Any]]:
    """
    Formats labeled records as text-classification rows.

    Input:
    - records: CanonicalRecord items; records without a label are skipped.

    Output:
    - A list of {"text": ..., "label": ...} rows.
    """
    return [
        {"text": rec.text, "label": rec.label}
        for rec in records
        if rec.label is not None
    ]


def text_rows(chunks: Iterable[Chunk]) -> list[dict[str, Any]]:
    """
    Formats chunks as plain-text rows for continued pretraining.

    Input:
    - chunks: the deduplicated Chunk items.

    Output:
    - A list of {"text": ...} rows.
    """
    return [{"text": chunk.text} for chunk in chunks]
