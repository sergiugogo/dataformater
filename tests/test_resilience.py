import json
from typing import Any

import pytest

from dataformater.application.config import PipelineConfig, SourceConfig
from dataformater.application.generation import PairGenerator
from dataformater.application.pipeline import InstructionDataPipeline
from dataformater.domain.models import CanonicalRecord
from dataformater.infrastructure.llm.litellm_client import _with_retries
from test_pipelines import MemoryLoader, MemorySink, _doc_records


class _Flaky:
    """A callable that fails a fixed number of times before succeeding."""

    def __init__(self, failures: int):
        """
        Stores how many failures to serve first.

        Input:
        - failures: number of calls that raise before the first success.

        Output:
        - None.
        """
        self.failures = failures
        self.calls = 0

    def __call__(self) -> str:
        """
        Fails until the failure budget is spent, then returns "ok".

        Input:
        - None.

        Output:
        - The string "ok" once failures are exhausted; raises before that.
        """
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("transient")
        return "ok"


class _FailingLLM:
    """A stub LLM that raises for prompts mentioning a poison word."""

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """
        Returns one valid pair, or raises when the poison word appears.

        Input:
        - prompt: the generation prompt; raises if it contains "water".
        - kwargs: ignored.

        Output:
        - A JSON array with one instruction/response item.
        """
        if "water" in prompt.lower():
            raise RuntimeError("provider exploded")
        return json.dumps(
            [
                {
                    "instruction": "What process do plants use to make energy?",
                    "response": "They use photosynthesis inside their chloroplasts.",
                }
            ]
        )


def test_with_retries_recovers_from_transient_failures() -> None:
    """
    Checks that the retry helper retries and then succeeds.

    Input:
    - None.

    Output:
    - None; asserts the result and the number of attempts.

    Interacts with:
    - _with_retries and _Flaky.
    """
    flaky = _Flaky(failures=2)
    assert _with_retries(flaky, retries=3, backoff=0.0) == "ok"
    assert flaky.calls == 3


def test_with_retries_reraises_when_exhausted() -> None:
    """
    Checks that the retry helper gives up after the retry budget.

    Input:
    - None.

    Output:
    - None; asserts the original exception escapes.

    Interacts with:
    - _with_retries and _Flaky.
    """
    flaky = _Flaky(failures=5)
    with pytest.raises(ConnectionError):
        _with_retries(flaky, retries=2, backoff=0.0)
    assert flaky.calls == 3


def test_instruction_pipeline_skips_failing_chunks() -> None:
    """
    Checks that one poisoned chunk is counted and skipped while the rest of
    the run completes and produces rows.

    Input:
    - None.

    Output:
    - None; asserts chunk_errors and that surviving pairs were written.

    Interacts with:
    - InstructionDataPipeline.run with _FailingLLM, MemoryLoader, MemorySink.
    """
    records: list[CanonicalRecord] = _doc_records()
    cfg = PipelineConfig(source=SourceConfig(type="csv"))
    sink = MemorySink()
    result = InstructionDataPipeline(
        cfg=cfg,
        loader=MemoryLoader(records),
        generator=PairGenerator(_FailingLLM(), styles=["qa"], pairs_per_chunk=1),
        sink=sink,
    ).run()
    assert result.counts["chunk_errors"] == 1
    assert result.counts["kept"] == 1
    assert len(sink.splits["train"]) == 1
