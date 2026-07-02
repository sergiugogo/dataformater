from __future__ import annotations

import random
from collections.abc import Iterable

from ..models import CanonicalRecord


def balance_records(
    records: Iterable[CanonicalRecord], *, seed: int = 42
) -> list[CanonicalRecord]:
    """
    Downsamples every class to the size of the smallest class.

    Input:
    - records: iterable of labeled CanonicalRecord; records without a label
      pass through untouched.
    - seed: seed for the sampling, so a rerun keeps the same records.

    Output:
    - A list of records in original relative order, with each label's count
      reduced to the minority class count.
    """
    items = list(records)
    labeled = [(i, r) for i, r in enumerate(items) if r.label is not None]
    if not labeled:
        return items

    groups: dict[str, list[int]] = {}
    for i, rec in labeled:
        assert rec.label is not None
        groups.setdefault(rec.label, []).append(i)

    smallest = min(len(v) for v in groups.values())
    rng = random.Random(seed)
    keep: set[int] = {i for i, r in enumerate(items) if r.label is None}
    for name in sorted(groups):
        indices = list(groups[name])
        rng.shuffle(indices)
        keep.update(indices[:smallest])

    return [r for i, r in enumerate(items) if i in keep]
