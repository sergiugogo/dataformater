from dataformater.domain.models import CanonicalRecord, InstructionPair
from dataformater.domain.transforms import (
    balance_records,
    chunk_records,
    clean_text,
    dedup_pairs,
    filter_pairs,
    filter_records,
    near_dedup,
    scrub_text,
    split_rows,
)


def _record(rid: str, text: str, label: str | None = None) -> CanonicalRecord:
    """
    Builds a CanonicalRecord for tests.

    Input:
    - rid: the record id.
    - text: the record text.
    - label: optional label.

    Output:
    - A CanonicalRecord with empty metadata.
    """
    return CanonicalRecord(id=rid, text=text, label=label)


def test_clean_text_normalizes_whitespace_and_control_chars() -> None:
    """
    Checks that cleaning collapses spaces, trims, and strips control chars.

    Input:
    - None.

    Output:
    - None; asserts on clean_text results.

    Interacts with:
    - clean_text.
    """
    assert clean_text("  a\t\tb  ") == "a b"
    assert clean_text("a\x00b\x07c") == "abc"
    assert clean_text("p1\n\n\n\n\np2") == "p1\n\np2"


def test_filter_records_drops_short_and_low_alpha() -> None:
    """
    Checks the record heuristics: length bounds and letter ratio.

    Input:
    - None.

    Output:
    - None; asserts which records survive.

    Interacts with:
    - filter_records.
    """
    good = _record("1", "This is a perfectly reasonable paragraph of text to keep.")
    short = _record("2", "too short")
    numeric = _record("3", "1234 5678 9012 3456 7890 1234 5678 9012 3456 7890")
    kept = list(filter_records([good, short, numeric], min_chars=30))
    assert kept == [good]


def test_filter_pairs_drops_bad_lengths() -> None:
    """
    Checks the pair heuristics: instruction and response length bounds.

    Input:
    - None.

    Output:
    - None; asserts which pairs survive.

    Interacts with:
    - filter_pairs.
    """
    good = InstructionPair(
        instruction="What is photosynthesis?",
        response="A process converting light energy into chemical energy in plants.",
    )
    tiny = InstructionPair(instruction="Why?", response="Because it just is, ok.")
    kept = list(filter_pairs([good, tiny]))
    assert kept == [good]


def test_scrub_text_masks_common_pii() -> None:
    """
    Checks that emails, SSNs, cards, IPs, and phones get typed placeholders.

    Input:
    - None.

    Output:
    - None; asserts on scrub_text results.

    Interacts with:
    - scrub_text.
    """
    text = (
        "Mail bob@example.com, SSN 123-45-6789, card 4111 1111 1111 1111, "
        "server 192.168.1.10, call +1 555 123 4567."
    )
    scrubbed = scrub_text(text)
    assert "[EMAIL]" in scrubbed
    assert "[SSN]" in scrubbed
    assert "[CARD]" in scrubbed
    assert "[IP]" in scrubbed
    assert "[PHONE]" in scrubbed
    assert "bob@example.com" not in scrubbed


def test_chunk_records_respects_max_chars() -> None:
    """
    Checks that no chunk exceeds the budget and indexes are sequential.

    Input:
    - None.

    Output:
    - None; asserts on chunk sizes and ids.

    Interacts with:
    - chunk_records.
    """
    text = "\n\n".join(f"Paragraph {i} with some more words in it." for i in range(20))
    chunks = chunk_records([_record("r", text)], max_chars=120, overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 120 + 20 + 2 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_dedup_pairs_is_case_and_space_insensitive() -> None:
    """
    Checks exact dedup keys on the normalized instruction.

    Input:
    - None.

    Output:
    - None; asserts the duplicate is dropped.

    Interacts with:
    - dedup_pairs.
    """
    a = InstructionPair(instruction="What is rain?", response="Falling water.")
    b = InstructionPair(instruction="  what IS rain? ", response="Water that falls.")
    assert dedup_pairs([a, b]) == [a]


def test_near_dedup_drops_similar_texts() -> None:
    """
    Checks that shingle Jaccard catches near-identical items and keeps
    genuinely different ones.

    Input:
    - None.

    Output:
    - None; asserts on the kept list.

    Interacts with:
    - near_dedup.
    """
    base = "the water cycle moves water through evaporation condensation and rain"
    near = "the water cycle moves water through evaporation condensation and snow"
    different = "photosynthesis converts light energy into chemical energy in plants"
    kept = near_dedup([base, near, different], key=lambda s: s, threshold=0.6)
    assert kept == [base, different]


def test_near_dedup_lsh_path_matches_semantics_at_scale() -> None:
    """
    Checks the MinHash/LSH path (inputs above the pairwise limit): exact
    duplicates collapse, distinct items survive, output is deterministic.

    Input:
    - None.

    Output:
    - None; asserts on the kept list for 300 items with planted duplicates.

    Interacts with:
    - near_dedup.
    """
    uniques = [
        f"document number {i} talks about topic {i * 7} and detail {i * 13}"
        for i in range(250)
    ]
    items = list(uniques)
    for i in range(0, 250, 5):
        items.append(uniques[i])
    first = near_dedup(items, key=lambda s: s, threshold=0.9)
    second = near_dedup(items, key=lambda s: s, threshold=0.9)
    assert first == uniques
    assert first == second


def test_split_rows_is_deterministic_and_stratified() -> None:
    """
    Checks split sizing, determinism across calls, and per-label stratification.

    Input:
    - None.

    Output:
    - None; asserts on split contents.

    Interacts with:
    - split_rows.
    """
    rows = [{"text": f"t{i}", "label": "pos" if i % 2 == 0 else "neg"} for i in range(20)]
    first = split_rows(rows, test_size=0.2, seed=7, label_key="label")
    second = split_rows(rows, test_size=0.2, seed=7, label_key="label")
    assert first == second
    assert len(first["test"]) == 4
    test_pos = sum(1 for r in first["test"] if r["label"] == "pos")
    assert test_pos == 2


def test_split_rows_without_test_size_returns_single_train() -> None:
    """
    Checks that test_size 0 keeps everything in one train split.

    Input:
    - None.

    Output:
    - None; asserts the shape of the result.

    Interacts with:
    - split_rows.
    """
    rows = [{"text": "a"}, {"text": "b"}]
    assert split_rows(rows) == {"train": rows}


def test_balance_records_downsamples_to_minority() -> None:
    """
    Checks that every class ends at the minority class count.

    Input:
    - None.

    Output:
    - None; asserts per-label counts after balancing.

    Interacts with:
    - balance_records.
    """
    records = [_record(str(i), f"text {i}", "big") for i in range(6)]
    records += [_record(str(i + 10), f"text {i + 10}", "small") for i in range(2)]
    balanced = balance_records(records, seed=1)
    counts: dict[str, int] = {}
    for rec in balanced:
        assert rec.label is not None
        counts[rec.label] = counts.get(rec.label, 0) + 1
    assert counts == {"big": 2, "small": 2}
