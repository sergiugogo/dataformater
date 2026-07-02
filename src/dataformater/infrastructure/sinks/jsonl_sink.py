from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any


class JsonlSink:
    """Writes training rows as JSONL files, one file per split."""

    def __init__(self, path: str):
        """
        Stores the output path.

        Input:
        - path: destination .jsonl path. A lone "train" split writes exactly
          here; other split names go to siblings like dataset.test.jsonl.

        Output:
        - None.
        """
        self._path = path

    def _path_for(self, split: str, single: bool) -> str:
        """
        Resolves the file path for one split.

        Input:
        - split: the split name.
        - single: True when the only split is "train", which keeps the exact
          configured path for backward compatibility.

        Output:
        - The path to write this split to.
        """
        if single and split == "train":
            return self._path
        base, ext = os.path.splitext(self._path)
        return f"{base}.{split}{ext or '.jsonl'}"

    def write(self, splits: Mapping[str, Sequence[dict[str, Any]]]) -> None:
        """
        Serializes every split as one JSON object per line.

        Input:
        - splits: mapping of split name to its rows.

        Output:
        - None; writes one UTF-8 file per split, creating parent directories.

        Interacts with:
        - _path_for: resolves each split's file path.
        """
        single = set(splits) == {"train"}
        directory = os.path.dirname(self._path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        for split, rows in splits.items():
            with open(self._path_for(split, single), "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
