from __future__ import annotations

import os
from collections.abc import Iterator

from ...domain.models import CanonicalRecord
from .csv_loader import CsvLoader


class KaggleLoader:
    """Downloads a Kaggle dataset file and loads it as CSV (needs the `kaggle` extra)."""

    def __init__(
        self,
        dataset: str,
        file: str,
        text_columns: list[str],
        id_column: str | None = None,
        label_column: str | None = None,
        download_dir: str = ".kaggle_cache",
        encoding: str = "utf-8",
    ):
        """
        Stores the Kaggle coordinates and CSV column mapping.

        Input:
        - dataset: the Kaggle dataset slug, e.g. "owner/dataset-name".
        - file: the CSV filename inside the dataset to load after download.
        - text_columns: columns concatenated into record text.
        - id_column: optional column for the record id.
        - label_column: optional column for the record label.
        - download_dir: local cache directory for the unzipped download.
        - encoding: file text encoding.

        Output:
        - None.
        """
        self._dataset = dataset
        self._file = file
        self._text_columns = text_columns
        self._id_column = id_column
        self._label_column = label_column
        self._download_dir = download_dir
        self._encoding = encoding

    def load(self) -> Iterator[CanonicalRecord]:
        """
        Downloads the dataset (once, cached) and streams the CSV rows.

        Input:
        - self: uses the stored coordinates. Requires Kaggle API credentials
          (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY env vars).

        Output:
        - An iterator of CanonicalRecord from the downloaded CSV. Raises
          RuntimeError if the kaggle package is not installed.

        Interacts with:
        - kaggle.api.dataset_download_files: fetches and unzips the dataset.
        - CsvLoader.load: parses the downloaded file.
        """
        target = os.path.join(self._download_dir, self._file)
        if not os.path.exists(target):
            try:
                import kaggle  # pyright: ignore[reportMissingImports]
            except ImportError as exc:
                raise RuntimeError(
                    "KaggleLoader needs kaggle. Install with: pip install dataformater[kaggle]"
                ) from exc
            kaggle.api.dataset_download_files(
                self._dataset, path=self._download_dir, unzip=True
            )

        inner = CsvLoader(
            path=target,
            text_columns=self._text_columns,
            id_column=self._id_column,
            label_column=self._label_column,
            encoding=self._encoding,
        )
        yield from inner.load()
