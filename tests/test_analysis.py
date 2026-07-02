from dataformater.application.analysis import (
    row_text,
    stats_from_records,
    stats_from_rows,
)
from dataformater.domain.models import CanonicalRecord


def test_stats_from_records_counts_lengths_and_labels() -> None:
    """
    Checks counts, averages, label tallies, and samples over records.

    Input:
    - None.

    Output:
    - None; asserts on the computed DatasetStats.

    Interacts with:
    - stats_from_records.
    """
    records = [
        CanonicalRecord(id="1", text="four word text here", label="a"),
        CanonicalRecord(id="2", text="two words", label="a"),
        CanonicalRecord(id="3", text="unlabeled record text"),
    ]
    stats = stats_from_records(records, sample_size=2)
    assert stats.count == 3
    assert stats.char_lengths == [19, 9, 21]
    assert stats.word_counts == [4, 2, 3]
    assert stats.label_counts == {"a": 2}
    assert len(stats.samples) == 2
    assert stats.samples[0]["label"] == "a"
    assert stats.avg_chars == (19 + 9 + 21) / 3


def test_row_text_handles_chat_and_text_schemas() -> None:
    """
    Checks text extraction from chat rows and plain text rows.

    Input:
    - None.

    Output:
    - None; asserts the extracted strings.

    Interacts with:
    - row_text.
    """
    chat = {
        "messages": [
            {"role": "user", "content": "What is rain?"},
            {"role": "assistant", "content": "Falling water."},
        ]
    }
    assert row_text(chat) == "What is rain?\nFalling water."
    assert row_text({"text": "plain"}) == "plain"


def test_stats_from_rows_reads_labels_and_truncates_samples() -> None:
    """
    Checks stats over classifier rows, including sample truncation.

    Input:
    - None.

    Output:
    - None; asserts label counts and the truncated sample text.

    Interacts with:
    - stats_from_rows.
    """
    rows = [
        {"text": "x" * 400, "label": "pos"},
        {"text": "short one", "label": "neg"},
    ]
    stats = stats_from_rows(rows)
    assert stats.count == 2
    assert stats.label_counts == {"pos": 1, "neg": 1}
    assert stats.samples[0]["text"].endswith("...")
    assert len(stats.samples[0]["text"]) == 303
