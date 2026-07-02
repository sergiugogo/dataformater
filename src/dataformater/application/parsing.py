from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_SPAN = re.compile(r"(\[.*\]|\{.*\})", re.DOTALL)


def extract_json(text: str) -> Any:
    """
    Pulls the first JSON value out of possibly-noisy model output.

    Input:
    - text: raw model output; may be bare JSON, fenced in markdown, or wrapped
      in prose.

    Output:
    - The parsed JSON value (list or dict).

    Interacts with:
    - PairGenerator.generate and QualityJudge.score: the callers.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = _FENCE.search(text)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    span = _SPAN.search(text)
    if span:
        return json.loads(span.group(1))

    raise ValueError(f"no JSON found in model output: {text[:200]!r}")
