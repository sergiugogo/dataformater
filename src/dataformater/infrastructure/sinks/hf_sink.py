from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class HuggingFaceSink:
    """Publishes training rows as a dataset on the Hugging Face Hub (needs the `hf` extra)."""

    def __init__(self, repo_id: str, private: bool = True):
        """
        Stores the target repo and publish options.

        Input:
        - repo_id: target dataset repo, e.g. "username/dataset".
        - private: whether to create the repo as private.

        Output:
        - None.
        """
        self._repo_id = repo_id
        self._private = private

    def write(self, splits: Mapping[str, Sequence[dict[str, Any]]]) -> None:
        """
        Builds a DatasetDict from the splits and pushes it to the Hub.

        Input:
        - splits: mapping of split name to its rows.

        Output:
        - None; pushes all splits in one commit. Requires a logged-in HF token
          (HF_TOKEN or `huggingface-cli login`). Raises RuntimeError if the
          datasets library is not installed.

        Interacts with:
        - datasets.Dataset.from_list and DatasetDict.push_to_hub: perform the
          build and upload.
        """
        try:
            from datasets import (  # pyright: ignore[reportMissingImports]
                Dataset,
                DatasetDict,
            )
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceSink needs datasets. Install with: pip install dataformater[hf]"
            ) from exc

        dd = DatasetDict(
            {name: Dataset.from_list(list(rows)) for name, rows in splits.items()}
        )
        dd.push_to_hub(self._repo_id, private=self._private)
