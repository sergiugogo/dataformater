from __future__ import annotations

from collections.abc import Iterable, Iterator

from ..models import CanonicalRecord, InstructionPair


def _alpha_ratio(text: str) -> float:
    """
    Measures how much of a text is letters or whitespace.

    Input:
    - text: the text to measure; must be non-empty.

    Output:
    - The fraction of characters that are alphabetic or whitespace, in [0, 1].
    """
    good = sum(1 for c in text if c.isalpha() or c.isspace())
    return good / len(text)


def filter_records(
    records: Iterable[CanonicalRecord],
    *,
    min_chars: int = 30,
    max_chars: int = 1_000_000,
    min_alpha_ratio: float = 0.5,
) -> Iterator[CanonicalRecord]:
    """
    Drops records that fail cheap quality heuristics.

    Input:
    - records: iterable of CanonicalRecord to filter.
    - min_chars: drop records shorter than this.
    - max_chars: drop records longer than this.
    - min_alpha_ratio: drop records whose letter+whitespace fraction is below
      this (catches tables of numbers, binary junk, markup dumps).

    Output:
    - A lazy iterator of the surviving records, original order kept.

    Interacts with:
    - _alpha_ratio: computes the letter fraction.
    """
    for rec in records:
        n = len(rec.text)
        if n < min_chars or n > max_chars:
            continue
        if _alpha_ratio(rec.text) < min_alpha_ratio:
            continue
        yield rec


def filter_pairs(
    pairs: Iterable[InstructionPair],
    *,
    min_instruction_chars: int = 8,
    min_response_chars: int = 20,
    max_response_chars: int = 8000,
) -> Iterator[InstructionPair]:
    """
    Drops generated pairs that fail cheap length heuristics, before any LLM
    judging, so the judge only scores plausible candidates.

    Input:
    - pairs: iterable of InstructionPair to filter.
    - min_instruction_chars: drop pairs with a shorter instruction.
    - min_response_chars: drop pairs with a shorter response.
    - max_response_chars: drop pairs with a longer response.

    Output:
    - A lazy iterator of the surviving pairs, original order kept.
    """
    for pair in pairs:
        if len(pair.instruction) < min_instruction_chars:
            continue
        n = len(pair.response)
        if n < min_response_chars or n > max_response_chars:
            continue
        yield pair
