from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ...domain.models import CanonicalRecord


class HuggingFaceLoader:
    """Loads a dataset from the Hugging Face Hub (needs the `hf` extra)."""

    def __init__(
        self,
        name: str,
        text_columns: list[str],
        split: str = "train",
        config: str | None = None,
        id_column: str | None = None,
        label_column: str | None = None,
    ):
        """
        Stores the dataset coordinates and column mapping.

        Input:
        - name: the Hub dataset id, e.g. "ag_news".
        - text_columns: columns concatenated (blank-line joined) into record text.
        - split: which split to load.
        - config: optional dataset configuration name.
        - id_column: optional column for the record id; row index used if absent.
        - label_column: optional column for the record label.

        Output:
        - None.
        """
        self._name = name
        self._text_columns = text_columns
        self._split = split
        self._config = config
        self._id_column = id_column
        self._label_column = label_column

    def load(self) -> Iterator[CanonicalRecord]:
        """
        Streams the dataset split and yields one canonical record per row.

        Input:
        - self: uses the stored coordinates and column mapping.

        Output:
        - An iterator of CanonicalRecord; rows with empty text are skipped and
          non-text columns ride along in metadata. Raises RuntimeError if the
          datasets library is not installed.

        Interacts with:
        - datasets.load_dataset: fetches the split.
        - the task pipelines in application/pipeline.py: consume the records.
        """
        try:
            from datasets import load_dataset  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceLoader needs datasets. Install with: pip install dataformater[hf]"
            ) from exc

        if self._config is not None:
            ds = load_dataset(self._name, self._config, split=self._split)
        else:
            ds = load_dataset(self._name, split=self._split)

        for i, row in enumerate(ds):
            row_dict: dict[str, Any] = dict(row)
            text = "\n\n".join(
                str(row_dict[c]) for c in self._text_columns if row_dict.get(c)
            )
            if not text.strip():
                continue
            rid = (
                str(row_dict[self._id_column])
                if self._id_column and self._id_column in row_dict
                else str(i)
            )
            label_val = (
                row_dict.get(self._label_column) if self._label_column else None
            )
            label = str(label_val) if label_val is not None else None
            metadata = {
                k: v for k, v in row_dict.items() if k not in self._text_columns
            }
            yield CanonicalRecord(id=rid, text=text, metadata=metadata, label=label)
