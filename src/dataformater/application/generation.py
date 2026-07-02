from __future__ import annotations

from typing import Any

from ..domain.models import Chunk, InstructionPair
from ..domain.ports import LLM
from .parsing import extract_json

_STYLE_HINTS = {
    "qa": "natural question/answer pairs",
    "summarization": "a 'summarize the passage' instruction with a faithful summary",
    "explain": "an 'explain this concept' instruction with a clear explanation",
    "extraction": "an instruction to extract specific facts, with the extracted answer",
}

_GEN_TEMPLATE = """You create instruction-tuning data from a source passage.
Write {n} high-quality items of this style: {style_hint}.
Every item MUST be answerable using ONLY the passage. Do not invent facts.

Return ONLY a JSON array, each element exactly:
{{"instruction": "...", "response": "..."}}

Passage:
\"\"\"
{chunk}
\"\"\"
"""

_JUDGE_TEMPLATE = """Score one instruction-tuning item on two axes:
- groundedness: is the response fully supported by the passage?
- usefulness: is the instruction meaningful and clear?

Return ONLY JSON: {{"score": <float 0.0-1.0>}}.

Passage:
\"\"\"
{chunk}
\"\"\"
Instruction: {instruction}
Response: {response}
"""


class PairGenerator:
    """Generates instruction pairs from a chunk using an LLM."""

    def __init__(self, llm: LLM, *, styles: list[str], pairs_per_chunk: int = 3):
        """
        Stores the model seam and generation settings.

        Input:
        - llm: any object satisfying the LLM port.
        - styles: list of style keys to generate (e.g. qa, summarization).
        - pairs_per_chunk: how many items to request per style.

        Output:
        - None.
        """
        self._llm = llm
        self._styles = styles
        self._n = pairs_per_chunk

    def generate(self, chunk: Chunk) -> list[InstructionPair]:
        """
        Produces instruction pairs grounded in a single chunk.

        Input:
        - chunk: the Chunk to generate from; its text fills the prompt and its
          cid is recorded on each pair.

        Output:
        - A list of InstructionPair, one batch per configured style; empty
          instructions or responses are skipped.

        Interacts with:
        - LLM.generate: produces the raw completion per style.
        - extract_json and _coerce_items: parse the completion into items.
        """
        pairs: list[InstructionPair] = []
        for style in self._styles:
            prompt = _GEN_TEMPLATE.format(
                n=self._n,
                style_hint=_STYLE_HINTS.get(style, style),
                chunk=chunk.text,
            )
            raw = self._llm.generate(prompt)
            for item in _coerce_items(extract_json(raw)):
                instruction = str(item.get("instruction", "")).strip()
                response = str(item.get("response", "")).strip()
                if instruction and response:
                    pairs.append(
                        InstructionPair(
                            instruction=instruction,
                            response=response,
                            source_chunk_id=chunk.cid,
                            metadata={"style": style},
                        )
                    )
        return pairs


class QualityJudge:
    """Scores a generated pair for groundedness and usefulness using an LLM."""

    def __init__(self, llm: LLM):
        """
        Stores the model seam used for scoring.

        Input:
        - llm: any object satisfying the LLM port; typically a cheap model.

        Output:
        - None.
        """
        self._llm = llm

    def score(self, pair: InstructionPair, source_text: str) -> float:
        """
        Rates how well a pair is supported by its source passage.

        Input:
        - pair: the InstructionPair to evaluate.
        - source_text: the chunk text the pair was generated from.

        Output:
        - A float clamped to [0.0, 1.0]; 0.0 if the model output is unparseable.

        Interacts with:
        - LLM.generate: produces the raw score.
        - extract_json: parses the score out of the completion.
        """
        prompt = _JUDGE_TEMPLATE.format(
            chunk=source_text,
            instruction=pair.instruction,
            response=pair.response,
        )
        raw = self._llm.generate(prompt)
        try:
            value = float(extract_json(raw).get("score", 0.0))
        except (ValueError, AttributeError, TypeError):
            value = 0.0
        return max(0.0, min(1.0, value))


def _coerce_items(parsed: object) -> list[dict[str, Any]]:
    """
    Normalizes parsed JSON into a list of item dicts.

    Input:
    - parsed: the value returned by extract_json (list, dict, or other).

    Output:
    - A list of dicts: the list filtered to dicts, a single dict wrapped, or
      empty for anything else.
    """
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    return []
