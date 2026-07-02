from __future__ import annotations

import csv
from collections.abc import Iterator

from ...domain.models import CanonicalRecord


class CsvLoader:
    """Loads CSV / Kaggle-tabular rows into canonical records."""

    def __init__(
        self,
        path: str,
        text_columns: list[str],
        id_column: str | None = None,
        label_column: str | None = None,
        encoding: str = "utf-8",
    ):
        """
        Stores which columns map to which record fields.

        Input:
        - path: path to the CSV file.
        - text_columns: columns concatenated (blank-line joined) into record text.
        - id_column: optional column for the record id; row index used if absent.
        - label_column: optional column for the record label.
        - encoding: file text encoding.

        Output:
        - None.
        """
        self._path = path
        self._text_columns = text_columns
        self._id_column = id_column
        self._label_column = label_column
        self._encoding = encoding

    def load(self) -> Iterator[CanonicalRecord]:
        """
        Reads the CSV and yields one canonical record per non-empty row.

        Input:
        - self: uses the stored path and column mapping.

        Output:
        - An iterator of CanonicalRecord; rows with empty text are skipped and
          non-text columns are carried in metadata.

        Interacts with:
        - InstructionDataPipeline.run: consumes the records.
        """
        with open(self._path, newline="", encoding=self._encoding) as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                text = "\n\n".join(
                    str(row[c]) for c in self._text_columns if row.get(c)
                )
                if not text.strip():
                    continue
                rid = str(row[self._id_column]) if self._id_column else str(i)
                label = row.get(self._label_column) if self._label_column else None
                metadata = {
                    k: v for k, v in row.items() if k not in self._text_columns
                }
                yield CanonicalRecord(
                    id=rid, text=text, metadata=metadata, label=label
                )
