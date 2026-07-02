from __future__ import annotations

from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from .models import CanonicalRecord


@runtime_checkable
class Loader(Protocol):
    """Port for anything that turns a raw source into canonical records."""

    def load(self) -> Iterable[CanonicalRecord]:
        """
        Reads a source and yields normalized records.

        Input:
        - self: the concrete loader holding its own source configuration.

        Output:
        - An iterable of CanonicalRecord.

        Interacts with:
        - the task pipelines in application/pipeline.py: consume the records.
        """
        ...


@runtime_checkable
class LLM(Protocol):
    """Port for the single seam through which all model calls flow."""

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """
        Completes a single prompt with the underlying model.

        Input:
        - prompt: the full prompt string.
        - kwargs: optional per-call overrides (e.g. temperature, max_tokens).

        Output:
        - The model's text response.

        Interacts with:
        - PairGenerator.generate and QualityJudge.score: the callers.
        """
        ...


@runtime_checkable
class Sink(Protocol):
    """Port for anything that persists or publishes finished training rows."""

    def write(self, splits: Mapping[str, Sequence[dict[str, Any]]]) -> None:
        """
        Persists the finished rows, one group per named split.

        Input:
        - splits: mapping of split name (e.g. "train", "test") to its rows;
          each row is a plain dict already in its training schema.

        Output:
        - None.

        Interacts with:
        - the task pipelines in application/pipeline.py: call this at the end
          of a run.
        """
        ...
