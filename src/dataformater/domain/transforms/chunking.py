from __future__ import annotations

from collections.abc import Iterable

from ..models import CanonicalRecord, Chunk


def chunk_records(
    records: Iterable[CanonicalRecord],
    *,
    max_chars: int = 2000,
    overlap: int = 200,
) -> list[Chunk]:
    """
    Splits records into coherent, size-bounded chunks.

    Input:
    - records: iterable of CanonicalRecord to slice.
    - max_chars: hard upper bound on a chunk's length.
    - overlap: trailing characters repeated into the next chunk for continuity.

    Output:
    - A list of Chunk, indexed per record; record metadata is copied onto each.

    Interacts with:
    - _split: does the per-record paragraph packing.
    """
    chunks: list[Chunk] = []
    for rec in records:
        for i, text in enumerate(_split(rec.text, max_chars, overlap)):
            chunks.append(
                Chunk(record_id=rec.id, index=i, text=text, metadata=dict(rec.metadata))
            )
    return chunks


def _split(text: str, max_chars: int, overlap: int) -> list[str]:
    """
    Packs paragraphs into size-bounded text chunks.

    Input:
    - text: the source text, split on blank lines into paragraphs.
    - max_chars: upper bound per chunk; paragraphs larger than this are hard-split.
    - overlap: trailing characters of a finished chunk prepended to the next.

    Output:
    - A list of chunk strings.
    """
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]

    atoms: list[str] = []
    for p in paras:
        if len(p) <= max_chars:
            atoms.append(p)
        else:
            atoms.extend(p[i : i + max_chars] for i in range(0, len(p), max_chars))

    chunks: list[str] = []
    buf = ""
    for atom in atoms:
        if buf and len(buf) + 2 + len(atom) > max_chars:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = f"{tail}\n\n{atom}" if tail else atom
        else:
            buf = f"{buf}\n\n{atom}" if buf else atom
    if buf:
        chunks.append(buf)
    return chunks
