from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from ...domain.models import CanonicalRecord


class JsonlLoader:
    """Loads JSON-lines files into canonical records."""

    def __init__(
        self,
        path: str,
        text_field: str = "text",
        id_field: str | None = None,
        label_field: str | None = None,
        encoding: str = "utf-8",
    ):
        """
        Stores which fields map to which record parts.

        Input:
        - path: path to the .jsonl file.
        - text_field: field holding the record text.
        - id_field: optional field for the record id; line number used if absent.
        - label_field: optional field for the record label.
        - encoding: file text encoding.

        Output:
        - None.
        """
        self._path = path
        self._text_field = text_field
        self._id_field = id_field
        self._label_field = label_field
        self._encoding = encoding

    def load(self) -> Iterator[CanonicalRecord]:
        """
        Reads the file and yields one canonical record per non-empty line.

        Input:
        - self: uses the stored path and field mapping.

        Output:
        - An iterator of CanonicalRecord; lines that are blank, invalid JSON,
          or missing text are skipped. Non-text fields ride along in metadata.

        Interacts with:
        - the task pipelines in application/pipeline.py: consume the records.
        """
        with open(self._path, encoding=self._encoding) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj: dict[str, Any] = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(obj.get(self._text_field, "") or "")
                if not text.strip():
                    continue
                rid = str(obj[self._id_field]) if self._id_field and self._id_field in obj else str(i)
                label_val = obj.get(self._label_field) if self._label_field else None
                label = str(label_val) if label_val is not None else None
                metadata = {
                    k: v for k, v in obj.items() if k != self._text_field
                }
                yield CanonicalRecord(
                    id=rid, text=text, metadata=metadata, label=label
                )
