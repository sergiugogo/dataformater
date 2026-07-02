from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from typing import TypeVar

from ..models import InstructionPair

T = TypeVar("T")

_PAIRWISE_LIMIT = 200


def _normalize(text: str) -> str:
    """
    Builds the normalized form used for exact comparison.

    Input:
    - text: the text to normalize.

    Output:
    - The text lowercased with whitespace collapsed to single spaces.
    """
    return " ".join(text.split()).strip().lower()


def dedup_by_key(items: Iterable[T], *, key: Callable[[T], str]) -> list[T]:
    """
    Drops exact duplicates, keeping the first occurrence of each key.

    Input:
    - items: iterable of items to filter.
    - key: function mapping an item to its comparison string; the string is
      normalized (lowercase, collapsed whitespace) before comparing.

    Output:
    - A list of items in original order with duplicates removed.

    Interacts with:
    - _normalize: canonicalizes each key.
    """
    seen: set[str] = set()
    out: list[T] = []
    for item in items:
        k = _normalize(key(item))
        if k in seen:
            continue
        seen.add(k)
        out.append(item)
    return out


def dedup_pairs(pairs: Iterable[InstructionPair]) -> list[InstructionPair]:
    """
    Drops pairs whose normalized instruction was already seen.

    Input:
    - pairs: iterable of InstructionPair to filter.

    Output:
    - A list of pairs in original order with exact duplicates removed.

    Interacts with:
    - dedup_by_key: does the work, keyed on the instruction.
    """
    return dedup_by_key(pairs, key=lambda p: p.instruction)


def _shingles(text: str, size: int) -> set[str]:
    """
    Builds the set of word shingles for a text.

    Input:
    - text: the text to shingle; lowercased and split on whitespace.
    - size: words per shingle.

    Output:
    - The set of size-word shingles; a text shorter than one shingle yields a
      single shingle of the whole text.
    """
    words = text.lower().split()
    if len(words) < size:
        return {" ".join(words)}
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    """
    Computes Jaccard similarity between two shingle sets.

    Input:
    - a: first shingle set.
    - b: second shingle set.

    Output:
    - |a & b| / |a | b| in [0, 1]; 0.0 when both are empty.
    """
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _stable_hash(seed: int, shingle: str) -> int:
    """
    Hashes a shingle deterministically for one MinHash slot.

    Input:
    - seed: the slot index; mixed in as the blake2b salt so every slot is an
      independent hash family.
    - shingle: the shingle text.

    Output:
    - A 64-bit integer, stable across processes and runs (unlike builtin
      hash, which is randomized per process).
    """
    digest = hashlib.blake2b(
        shingle.encode("utf-8"), digest_size=8, salt=seed.to_bytes(2, "big")
    ).digest()
    return int.from_bytes(digest, "big")


def _minhash_signature(shingles: set[str], num_hashes: int) -> tuple[int, ...]:
    """
    Builds the MinHash signature of a shingle set.

    Input:
    - shingles: the non-empty shingle set.
    - num_hashes: signature length; more hashes, better similarity estimate.

    Output:
    - A tuple of num_hashes minimum hash values.

    Interacts with:
    - _stable_hash: the per-slot hash family.
    """
    return tuple(
        min(_stable_hash(seed, s) for s in shingles) for seed in range(num_hashes)
    )


def near_dedup(
    items: Iterable[T],
    *,
    key: Callable[[T], str],
    threshold: float = 0.9,
    shingle_size: int = 3,
    num_hashes: int = 64,
    bands: int = 16,
) -> list[T]:
    """
    Drops items whose text is a near-duplicate of an already kept item,
    using word-shingle Jaccard similarity. Small inputs are compared pairwise
    (exact); larger inputs use MinHash signatures with LSH banding to prune
    candidates, then verify each candidate with the exact Jaccard, so scale
    is near-linear. LSH pruning can rarely miss a pair sitting just at the
    threshold; verified drops are always true near-duplicates.

    Input:
    - items: iterable of items to filter.
    - key: function mapping an item to its comparison text.
    - threshold: similarity at or above which an item counts as a duplicate.
    - shingle_size: words per shingle.
    - num_hashes: MinHash signature length.
    - bands: LSH band count; must divide num_hashes.

    Output:
    - A list of items in original order; the first of each near-duplicate
      group is kept. Deterministic across runs.

    Interacts with:
    - _shingles and _jaccard: build and verify the similarity.
    - _minhash_signature: builds the LSH candidate index.
    """
    materialized = list(items)
    if len(materialized) <= _PAIRWISE_LIMIT:
        kept: list[T] = []
        kept_shingles: list[set[str]] = []
        for item in materialized:
            s = _shingles(key(item), shingle_size)
            if any(_jaccard(s, other) >= threshold for other in kept_shingles):
                continue
            kept.append(item)
            kept_shingles.append(s)
        return kept

    rows = max(1, num_hashes // bands)
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    kept = []
    kept_shingles = []
    for item in materialized:
        s = _shingles(key(item), shingle_size)
        sig = _minhash_signature(s, num_hashes)
        band_keys = [
            (b, sig[b * rows : (b + 1) * rows]) for b in range(bands)
        ]
        candidates: set[int] = set()
        for bk in band_keys:
            candidates.update(buckets.get(bk, ()))
        if any(_jaccard(s, kept_shingles[i]) >= threshold for i in candidates):
            continue
        index = len(kept)
        kept.append(item)
        kept_shingles.append(s)
        for bk in band_keys:
            buckets.setdefault(bk, []).append(index)
    return kept
