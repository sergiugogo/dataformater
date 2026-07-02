from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from dataformater.application.config import (
    BalanceConfig,
    JudgeConfig,
    PipelineConfig,
    SourceConfig,
    SplitConfig,
)
from dataformater.application.generation import PairGenerator, QualityJudge
from dataformater.application.pipeline import (
    ClassifierDataPipeline,
    InstructionDataPipeline,
    PretrainingDataPipeline,
)
from dataformater.domain.models import CanonicalRecord
from dataformater.infrastructure.llm import StubLLM


class MemoryLoader:
    """A Loader that serves a fixed list of records, for tests."""

    def __init__(self, records: list[CanonicalRecord]):
        """
        Stores the records to serve.

        Input:
        - records: the CanonicalRecord list to yield from load.

        Output:
        - None.
        """
        self._records = records

    def load(self) -> Iterator[CanonicalRecord]:
        """
        Yields the stored records.

        Input:
        - None.

        Output:
        - An iterator over the stored CanonicalRecord list.
        """
        yield from self._records


class MemorySink:
    """A Sink that captures what was written, for tests."""

    def __init__(self) -> None:
        """
        Starts with nothing captured.

        Input:
        - None.

        Output:
        - None.
        """
        self.splits: dict[str, list[dict[str, Any]]] = {}

    def write(self, splits: Mapping[str, Sequence[dict[str, Any]]]) -> None:
        """
        Stores a copy of the written splits.

        Input:
        - splits: mapping of split name to rows.

        Output:
        - None; the copy lands on self.splits.
        """
        self.splits = {name: list(rows) for name, rows in splits.items()}


def _doc_records() -> list[CanonicalRecord]:
    """
    Builds two document records long enough to pass the default filters.

    Input:
    - None.

    Output:
    - A list of two CanonicalRecord.
    """
    return [
        CanonicalRecord(
            id="1",
            text=(
                "Photosynthesis is the process by which green plants convert "
                "light energy into chemical energy inside their chloroplasts."
            ),
        ),
        CanonicalRecord(
            id="2",
            text=(
                "The water cycle describes how water evaporates, condenses "
                "into clouds, falls as precipitation, and returns to the sea."
            ),
        ),
    ]


def _base_config() -> PipelineConfig:
    """
    Builds a PipelineConfig whose source/sink sections are unused by tests.

    Input:
    - None.

    Output:
    - A PipelineConfig with defaults; collaborators are injected directly.
    """
    return PipelineConfig(source=SourceConfig(type="csv"))


def test_instruction_pipeline_end_to_end_with_stub() -> None:
    """
    Runs the instruction pipeline offline and checks rows and counts.

    Input:
    - None.

    Output:
    - None; asserts chat-schema rows land in the sink.

    Interacts with:
    - InstructionDataPipeline.run with StubLLM, MemoryLoader, MemorySink.
    """
    cfg = _base_config()
    cfg.judge = JudgeConfig(enabled=True, min_score=0.5)
    sink = MemorySink()
    pipeline = InstructionDataPipeline(
        cfg=cfg,
        loader=MemoryLoader(_doc_records()),
        generator=PairGenerator(StubLLM(), styles=["qa"], pairs_per_chunk=1),
        judge=QualityJudge(StubLLM()),
        sink=sink,
    )
    result = pipeline.run()
    assert result.counts["kept"] > 0
    rows = sink.splits["train"]
    assert all("messages" in row for row in rows)
    assert rows[0]["messages"][0]["role"] == "user"
    assert rows[0]["messages"][1]["role"] == "assistant"


def test_classifier_pipeline_balances_and_splits() -> None:
    """
    Runs the classifier pipeline and checks balancing plus stratified split.

    Input:
    - None.

    Output:
    - None; asserts row schema and split presence.

    Interacts with:
    - ClassifierDataPipeline.run with MemoryLoader and MemorySink.
    """
    records = [
        CanonicalRecord(
            id=str(i),
            text=f"A sufficiently long positive review number {i} about a product.",
            label="positive",
        )
        for i in range(6)
    ] + [
        CanonicalRecord(
            id=str(i + 10),
            text=f"A sufficiently long negative review number {i} about a product.",
            label="negative",
        )
        for i in range(4)
    ]
    cfg = _base_config()
    cfg.task = "classifier"
    cfg.balance = BalanceConfig(enabled=True, seed=3)
    cfg.split = SplitConfig(test_size=0.25, seed=3)
    sink = MemorySink()
    result = ClassifierDataPipeline(
        cfg=cfg, loader=MemoryLoader(records), sink=sink
    ).run()
    assert result.counts["labeled"] == 8
    assert set(sink.splits) == {"train", "test"}
    all_rows = sink.splits["train"] + sink.splits["test"]
    assert all(set(row) == {"text", "label"} for row in all_rows)


def test_pretraining_pipeline_dedups_chunks() -> None:
    """
    Runs the pretraining pipeline over duplicated text and checks dedup.

    Input:
    - None.

    Output:
    - None; asserts duplicated content collapses to one text row.

    Interacts with:
    - PretrainingDataPipeline.run with MemoryLoader and MemorySink.
    """
    doc = _doc_records()[0]
    duplicate = CanonicalRecord(id="copy", text=doc.text)
    cfg = _base_config()
    cfg.task = "pretraining"
    sink = MemorySink()
    result = PretrainingDataPipeline(
        cfg=cfg, loader=MemoryLoader([doc, duplicate]), sink=sink
    ).run()
    assert result.counts["records"] == 2
    assert result.counts["kept"] == 1
    assert set(sink.splits["train"][0]) == {"text"}
