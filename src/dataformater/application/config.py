from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SourceConfig:
    """Which loader to use and the params to construct it."""

    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class CleanConfig:
    """Toggle for the unicode/whitespace cleaning transform."""

    enabled: bool = True


@dataclass
class FilterConfig:
    """Thresholds for the heuristic quality filters (records and pairs)."""

    enabled: bool = True
    min_chars: int = 30
    max_chars: int = 1_000_000
    min_alpha_ratio: float = 0.5
    min_instruction_chars: int = 8
    min_response_chars: int = 20
    max_response_chars: int = 8000


@dataclass
class PiiConfig:
    """Toggle for the regex PII scrubbing transform."""

    enabled: bool = True


@dataclass
class ChunkConfig:
    """Sizing for the chunking transform."""

    max_chars: int = 2000
    overlap: int = 200


@dataclass
class GenerationConfig:
    """Model and styles used to generate instruction pairs."""

    model: str = "anthropic/claude-opus-4-8"
    styles: list[str] = field(default_factory=lambda: ["qa"])
    pairs_per_chunk: int = 3


@dataclass
class JudgeConfig:
    """Whether and how to score generated pairs for quality."""

    enabled: bool = False
    model: str = "anthropic/claude-haiku-4-5-20251001"
    min_score: float = 0.6


@dataclass
class DedupConfig:
    """Settings for exact and near-duplicate removal."""

    enabled: bool = True
    near: bool = False
    near_threshold: float = 0.9
    shingle_size: int = 3


@dataclass
class SplitConfig:
    """Train/test split settings."""

    test_size: float = 0.0
    seed: int = 42


@dataclass
class BalanceConfig:
    """Class-balancing settings for the classifier task."""

    enabled: bool = False
    seed: int = 42


@dataclass
class SinkConfig:
    """Which sink to use and the params to construct it."""

    type: str = "jsonl"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    """The full, reproducible description of one pipeline run."""

    source: SourceConfig
    task: str = "instruction"
    clean: CleanConfig = field(default_factory=CleanConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    pii: PiiConfig = field(default_factory=PiiConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    balance: BalanceConfig = field(default_factory=BalanceConfig)
    sink: SinkConfig = field(default_factory=SinkConfig)


def load_config(path: str) -> PipelineConfig:
    """
    Reads a YAML file into a typed PipelineConfig.

    Input:
    - path: filesystem path to a YAML config; must define a `source` section.
      All other sections are optional and fall back to defaults.

    Output:
    - A PipelineConfig describing one full run.

    Interacts with:
    - build_pipeline: consumes the returned config.
    """
    import yaml

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if "source" not in data:
        raise ValueError("config must define a `source` section")

    return PipelineConfig(
        source=SourceConfig(**data["source"]),
        task=data.get("task", "instruction"),
        clean=CleanConfig(**data.get("clean", {})),
        filters=FilterConfig(**data.get("filters", {})),
        pii=PiiConfig(**data.get("pii", {})),
        chunk=ChunkConfig(**data.get("chunk", {})),
        generation=GenerationConfig(**data.get("generation", {})),
        judge=JudgeConfig(**data.get("judge", {})),
        dedup=DedupConfig(**data.get("dedup", {})),
        split=SplitConfig(**data.get("split", {})),
        balance=BalanceConfig(**data.get("balance", {})),
        sink=SinkConfig(**data.get("sink", {})),
    )
