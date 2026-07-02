from __future__ import annotations

from ..application.config import PipelineConfig
from ..application.generation import PairGenerator, QualityJudge
from ..application.pipeline import (
    ClassifierDataPipeline,
    InstructionDataPipeline,
    PretrainingDataPipeline,
)
from ..domain.ports import LLM, Loader, Sink
from ..infrastructure.llm import LiteLLMClient, StubLLM
from ..infrastructure.loaders import (
    CsvLoader,
    HuggingFaceLoader,
    JsonlLoader,
    KaggleLoader,
    PdfLoader,
    TextFolderLoader,
)
from ..infrastructure.sinks import HuggingFaceSink, JsonlSink

Pipeline = InstructionDataPipeline | ClassifierDataPipeline | PretrainingDataPipeline

_LOADERS = {
    "csv": CsvLoader,
    "pdf": PdfLoader,
    "text": TextFolderLoader,
    "jsonl": JsonlLoader,
    "huggingface": HuggingFaceLoader,
    "kaggle": KaggleLoader,
}
_SINKS = {"jsonl": JsonlSink, "huggingface": HuggingFaceSink}
_TASKS = ("instruction", "classifier", "pretraining")


def build_loader(cfg: PipelineConfig) -> Loader:
    """
    Constructs the configured loader adapter.

    Input:
    - cfg: the run config; uses cfg.source.type and cfg.source.params.

    Output:
    - A Loader instance. Raises ValueError on an unknown source type.

    Interacts with:
    - build_pipeline: the default caller.
    - the Gradio UI: loads records directly for the source preview.
    """
    try:
        loader_cls = _LOADERS[cfg.source.type]
    except KeyError:
        raise ValueError(
            f"unknown source type {cfg.source.type!r}; "
            f"available: {sorted(_LOADERS)}"
        ) from None
    return loader_cls(**cfg.source.params)


def build_sink(cfg: PipelineConfig) -> Sink:
    """
    Constructs the configured sink adapter.

    Input:
    - cfg: the run config; uses cfg.sink.type and cfg.sink.params.

    Output:
    - A Sink instance. Raises ValueError on an unknown sink type.

    Interacts with:
    - build_pipeline: the default caller.
    - the Gradio UI: wraps this sink to capture rows for preview.
    """
    try:
        sink_cls = _SINKS[cfg.sink.type]
    except KeyError:
        raise ValueError(
            f"unknown sink type {cfg.sink.type!r}; available: {sorted(_SINKS)}"
        ) from None
    return sink_cls(**cfg.sink.params)


def _make_llm(model: str, dry_run: bool) -> LLM:
    """
    Selects the LLM adapter for a stage.

    Input:
    - model: the model string used when not in dry-run.
    - dry_run: when True, returns the dependency-free StubLLM.

    Output:
    - An object satisfying the LLM port.

    Interacts with:
    - build_pipeline: the caller.
    """
    return StubLLM() if dry_run else LiteLLMClient(model=model)


def build_pipeline(
    cfg: PipelineConfig,
    *,
    dry_run: bool = False,
    record_limit: int | None = None,
    sink: Sink | None = None,
) -> Pipeline:
    """
    Wires concrete adapters to the task's pipeline (composition root).

    Input:
    - cfg: the full run config; cfg.task selects the pipeline.
    - dry_run: route all LLM calls to the stub when True.
    - record_limit: optional cap on source records.
    - sink: optional pre-built sink that replaces the configured one; used by
      the UI to wrap the real sink with a preview capture.

    Output:
    - A ready-to-run pipeline for the configured task. Raises ValueError on an
      unknown task.

    Interacts with:
    - build_loader, build_sink, _make_llm, PairGenerator, QualityJudge, and
      the three pipeline classes.
    """
    loader = build_loader(cfg)
    if sink is None:
        sink = build_sink(cfg)

    if cfg.task == "instruction":
        generator = PairGenerator(
            _make_llm(cfg.generation.model, dry_run),
            styles=cfg.generation.styles,
            pairs_per_chunk=cfg.generation.pairs_per_chunk,
        )
        judge = None
        if cfg.judge.enabled:
            judge = QualityJudge(_make_llm(cfg.judge.model, dry_run))
        return InstructionDataPipeline(
            cfg=cfg,
            loader=loader,
            generator=generator,
            sink=sink,
            judge=judge,
            record_limit=record_limit,
        )
    if cfg.task == "classifier":
        return ClassifierDataPipeline(
            cfg=cfg, loader=loader, sink=sink, record_limit=record_limit
        )
    if cfg.task == "pretraining":
        return PretrainingDataPipeline(
            cfg=cfg, loader=loader, sink=sink, record_limit=record_limit
        )
    raise ValueError(f"unknown task {cfg.task!r}; available: {list(_TASKS)}")
