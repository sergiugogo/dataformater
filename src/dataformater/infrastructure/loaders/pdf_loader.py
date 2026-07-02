from __future__ import annotations

from collections.abc import Iterator

from ...domain.models import CanonicalRecord


class PdfLoader:
    """Loads PDF text into canonical records (needs the `pdf` extra)."""

    def __init__(self, path: str, mode: str = "page"):
        """
        Stores the file path and granularity.

        Input:
        - path: path to the PDF file.
        - mode: 'page' yields one record per page; 'document' yields one record
          for the whole file.

        Output:
        - None.
        """
        self._path = path
        self._mode = mode

    def load(self) -> Iterator[CanonicalRecord]:
        """
        Extracts text and yields canonical records per the configured mode.

        Input:
        - self: uses the stored path and mode.

        Output:
        - An iterator of CanonicalRecord; pages/documents with no text are
          skipped. Raises RuntimeError if PyMuPDF is not installed.

        Interacts with:
        - InstructionDataPipeline.run: consumes the records.
        """
        try:
            import fitz  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise RuntimeError(
                "PdfLoader needs PyMuPDF. Install with: pip install dataformater[pdf]"
            ) from exc

        doc = fitz.open(self._path)
        try:
            if self._mode == "document":
                text = "\n\n".join(page.get_text() for page in doc)
                if text.strip():
                    yield CanonicalRecord(
                        id=self._path,
                        text=text,
                        metadata={"source": self._path, "pages": doc.page_count},
                    )
            else:
                for number, page in enumerate(doc):
                    text = page.get_text()
                    if text.strip():
                        yield CanonicalRecord(
                            id=f"{self._path}#p{number}",
                            text=text,
                            metadata={"source": self._path, "page": number},
                        )
        finally:
            doc.close()
