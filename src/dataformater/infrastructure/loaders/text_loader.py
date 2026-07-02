from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ...domain.models import CanonicalRecord


class TextFolderLoader:
    """Loads plain-text and markdown files from a folder into canonical records."""

    def __init__(
        self,
        path: str,
        patterns: list[str] | None = None,
        encoding: str = "utf-8",
    ):
        """
        Stores the folder location and file patterns.

        Input:
        - path: the folder to scan.
        - patterns: glob patterns relative to the folder; defaults to all
          .txt and .md files recursively.
        - encoding: file text encoding.

        Output:
        - None.
        """
        self._path = Path(path)
        self._patterns = patterns or ["**/*.txt", "**/*.md"]
        self._encoding = encoding

    def load(self) -> Iterator[CanonicalRecord]:
        """
        Reads every matching file as one canonical record.

        Input:
        - self: uses the stored folder, patterns, and encoding.

        Output:
        - An iterator of CanonicalRecord in sorted path order; empty files are
          skipped. Record ids are paths relative to the folder.

        Interacts with:
        - the task pipelines in application/pipeline.py: consume the records.
        """
        files: set[Path] = set()
        for pattern in self._patterns:
            files.update(p for p in self._path.glob(pattern) if p.is_file())
        for p in sorted(files):
            text = p.read_text(encoding=self._encoding)
            if not text.strip():
                continue
            yield CanonicalRecord(
                id=str(p.relative_to(self._path)),
                text=text,
                metadata={"source": str(p)},
            )
