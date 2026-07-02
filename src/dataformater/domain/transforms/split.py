from __future__ import annotations

import random
from typing import Any


def split_rows(
    rows: list[dict[str, Any]],
    *,
    test_size: float = 0.0,
    seed: int = 42,
    label_key: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Splits rows into train/test deterministically, stratified when possible.

    Input:
    - rows: the finished training rows.
    - test_size: fraction sent to the test split; 0 or less means no split.
    - seed: seed for the shuffle, so a rerun gives the same split.
    - label_key: when set and present in every row, the split is stratified so
      each label keeps the same train/test proportion.

    Output:
    - A dict of split name to rows: {"train": [...]} or
      {"train": [...], "test": [...]}.
    """
    if test_size <= 0.0:
        return {"train": list(rows)}

    groups: dict[str, list[dict[str, Any]]]
    if label_key is not None and all(label_key in r for r in rows):
        groups = {}
        for row in rows:
            groups.setdefault(str(row[label_key]), []).append(row)
    else:
        groups = {"": list(rows)}

    rng = random.Random(seed)
    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for name in sorted(groups):
        group = list(groups[name])
        rng.shuffle(group)
        n_test = int(len(group) * test_size)
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    return {"train": train, "test": test}
