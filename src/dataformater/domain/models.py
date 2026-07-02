from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CanonicalRecord:
    """The unified shape every source is normalized into."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    label: str | None = None


@dataclass
class Chunk:
    """A coherent slice of a record, sized for the LLM context window."""

    record_id: str
    index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cid(self) -> str:
        """
        Builds the stable identifier for this chunk.

        Input:
        - self: uses record_id and index.

        Output:
        - A string in the form "<record_id>:<index>".
        """
        return f"{self.record_id}:{self.index}"


@dataclass
class InstructionPair:
    """The training-ready unit for instruction fine-tuning."""

    instruction: str
    response: str
    source_chunk_id: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_chat(self) -> dict[str, Any]:
        """
        Renders the pair as a chat-formatted record for fine-tuning.

        Input:
        - self: uses instruction and response.

        Output:
        - A dict {"messages": [user turn, assistant turn]}, the common HF schema.

        Interacts with:
        - JsonlSink.write and HuggingFaceSink.write, which consume this shape.
        """
        return {
            "messages": [
                {"role": "user", "content": self.instruction},
                {"role": "assistant", "content": self.response},
            ]
        }
