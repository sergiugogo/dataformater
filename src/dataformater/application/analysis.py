from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..domain.models import CanonicalRecord


@dataclass
class DatasetStats:
    """Deterministic summary of a dataset, computed without any LLM."""

    count: int = 0
    total_chars: int = 0
    char_lengths: list[int] = field(default_factory=list)
    word_counts: list[int] = field(default_factory=list)
    label_counts: dict[str, int] = field(default_factory=dict)
    samples: list[dict[str, str]] = field(default_factory=list)

    @property
    def avg_chars(self) -> float:
        """
        Computes the mean text length.

        Input:
        - self: uses count and total_chars.

        Output:
        - Mean characters per item, 0.0 for an empty dataset.
        """
        return self.total_chars / self.count if self.count else 0.0

    @property
    def avg_words(self) -> float:
        """
        Computes the mean word count.

        Input:
        - self: uses word_counts.

        Output:
        - Mean words per item, 0.0 for an empty dataset.
        """
        return sum(self.word_counts) / self.count if self.count else 0.0


def row_text(row: dict[str, Any]) -> str:
    """
    Extracts the display text from a training row of any task schema.

    Input:
    - row: a training row; either {"text": ...} or a chat row
      {"messages": [{"role", "content"}, ...]}.

    Output:
    - The row's text; chat rows join every message content with newlines.
    """
    if "messages" in row:
        parts = [str(m.get("content", "")) for m in row["messages"]]
        return "\n".join(p for p in parts if p)
    return str(row.get("text", ""))


def _build_stats(
    items: Iterable[tuple[str, str | None]], sample_size: int
) -> DatasetStats:
    """
    Accumulates stats over (text, label) pairs.

    Input:
    - items: iterable of (text, optional label) tuples.
    - sample_size: how many leading items to keep as preview samples.

    Output:
    - A filled DatasetStats; sample text is truncated to 300 characters.
    """
    stats = DatasetStats()
    for text, label in items:
        stats.count += 1
        stats.total_chars += len(text)
        stats.char_lengths.append(len(text))
        stats.word_counts.append(len(text.split()))
        if label is not None:
            stats.label_counts[label] = stats.label_counts.get(label, 0) + 1
        if len(stats.samples) < sample_size:
            sample = {"text": text[:300] + ("..." if len(text) > 300 else "")}
            if label is not None:
                sample["label"] = label
            stats.samples.append(sample)
    return stats


def stats_from_records(
    records: Iterable[CanonicalRecord], *, sample_size: int = 5
) -> DatasetStats:
    """
    Summarizes source records before any transformation.

    Input:
    - records: the loaded CanonicalRecord items.
    - sample_size: how many preview samples to keep.

    Output:
    - A DatasetStats over the records' text and labels.

    Interacts with:
    - _build_stats: does the accumulation.
    """
    return _build_stats(((r.text, r.label) for r in records), sample_size)


def stats_from_rows(
    rows: Sequence[dict[str, Any]], *, sample_size: int = 5
) -> DatasetStats:
    """
    Summarizes finished training rows after transformation.

    Input:
    - rows: training rows in any task schema (chat, classifier, text).
    - sample_size: how many preview samples to keep.

    Output:
    - A DatasetStats over the rows' text and labels.

    Interacts with:
    - row_text: extracts comparable text from each row.
    - _build_stats: does the accumulation.
    """
    labeled = (
        (row_text(row), str(row["label"]) if row.get("label") is not None else None)
        for row in rows
    )
    return _build_stats(labeled, sample_size)
