from __future__ import annotations

import json
import re
from typing import Any

_PASSAGE = re.compile(r'"""\s*(.*?)\s*"""', re.DOTALL)


class StubLLM:
    """A dependency-free fake LLM so the pipeline can run offline (`--dry-run`)."""

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """
        Returns canned JSON matching what the caller expects.

        Input:
        - prompt: the prompt; inspected to decide whether a generation or a
          judge response is needed and to echo the passage back.
        - kwargs: ignored.

        Output:
        - For judge prompts, JSON {"score": 0.9}; otherwise a JSON array with one
          stub instruction/response item derived from the passage.

        Interacts with:
        - PairGenerator.generate and QualityJudge.score: the callers.
        """
        if '"score"' in prompt:
            return json.dumps({"score": 0.9})

        passage = _PASSAGE.search(prompt)
        snippet = (passage.group(1) if passage else prompt)[:120].replace("\n", " ")
        return json.dumps(
            [
                {
                    "instruction": f"What is this passage about? ({snippet}...)",
                    "response": f"[stub] A summary grounded in: {snippet}...",
                }
            ]
        )
