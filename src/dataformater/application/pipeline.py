from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import islice

from ..domain.models import CanonicalRecord, InstructionPair
from ..domain.ports import Loader, Sink
from ..domain.transforms import (
    balance_records,
    chunk_records,
    clean_records,
    dedup_by_key,
    dedup_pairs,
    filter_pairs,
    filter_records,
    near_dedup,
    scrub_records,
    split_rows,
)
from .config import PipelineConfig
from .formatters import chat_rows, classifier_rows, text_rows
from .generation import PairGenerator, QualityJudge

logger = logging.getLogger("dataformater")

Progress = Callable[[int, int, int], None]


@dataclass
class PipelineResult:
    """Ordered stage counts summarizing one pipeline run."""

    counts: dict[str, int]


def _tap(
    records: Iterator[CanonicalRecord], counts: dict[str, int], stage: str
) -> Iterator[CanonicalRecord]:
    """
    Counts records as they stream past, without materializing them.

    Input:
    - records: the record stream to observe.
    - counts: the shared counter dict, updated in place.
    - stage: the counter key to increment per record.

    Output:
    - A lazy iterator yielding the same records unchanged.
    """
    for rec in records:
        counts[stage] = counts.get(stage, 0) + 1
        yield rec


def _prepare_records(
    loader: Loader,
    cfg: PipelineConfig,
    record_limit: int | None,
    counts: dict[str, int],
) -> Iterator[CanonicalRecord]:
    """
    Builds the shared deterministic front of every pipeline as one lazy
    stream: load, limit, clean, filter, PII-scrub. Nothing is materialized
    here; each caller consumes the stream into whatever it needs.

    Input:
    - loader: the Loader port to read from.
    - cfg: the run config; clean, filters, and pii sections are honored.
    - record_limit: optional cap on source records.
    - counts: shared counter dict; gains "loaded" and "records" (survivors),
      filled as the stream is consumed.

    Output:
    - A lazy iterator of the surviving CanonicalRecord.

    Interacts with:
    - Loader.load, _tap, clean_records, filter_records, scrub_records.
    """
    records: Iterator[CanonicalRecord] = iter(loader.load())
    if record_limit is not None:
        records = islice(records, record_limit)
    records = _tap(records, counts, "loaded")
    if cfg.clean.enabled:
        records = clean_records(records)
    if cfg.filters.enabled:
        records = filter_records(
            records,
            min_chars=cfg.filters.min_chars,
            max_chars=cfg.filters.max_chars,
            min_alpha_ratio=cfg.filters.min_alpha_ratio,
        )
    if cfg.pii.enabled:
        records = scrub_records(records)
    return _tap(records, counts, "records")


def _log_prepared(counts: dict[str, int]) -> None:
    """
    Logs the outcome of the shared prepare stage.

    Input:
    - counts: the counter dict after the stream was consumed.

    Output:
    - None; emits one info line with loaded, kept, and dropped counts.
    """
    loaded = counts.get("loaded", 0)
    kept = counts.get("records", 0)
    logger.info(
        "prepare: loaded %d records, kept %d (dropped %d by clean/filter)",
        loaded,
        kept,
        loaded - kept,
    )


class InstructionDataPipeline:
    """Turns documents into instruction pairs: the only pipeline that uses an LLM."""

    def __init__(
        self,
        *,
        cfg: PipelineConfig,
        loader: Loader,
        generator: PairGenerator,
        sink: Sink,
        judge: QualityJudge | None = None,
        record_limit: int | None = None,
    ):
        """
        Stores the injected collaborators and run settings.

        Input:
        - cfg: the full run config.
        - loader: a Loader port; source of canonical records.
        - generator: the PairGenerator producing pairs per chunk.
        - sink: a Sink port; destination for the final rows.
        - judge: optional QualityJudge; when None, no LLM scoring happens.
        - record_limit: optional cap on source records.

        Output:
        - None.

        Interacts with:
        - build_pipeline: constructs and injects all collaborators.
        """
        self._cfg = cfg
        self._loader = loader
        self._generator = generator
        self._sink = sink
        self._judge = judge
        self._record_limit = record_limit

    def run(self, *, on_progress: Progress | None = None) -> PipelineResult:
        """
        Executes load -> clean/filter/scrub -> chunk -> generate ->
        heuristic filter -> judge -> dedup -> format -> split -> sink.
        A chunk whose LLM calls fail is logged, counted, and skipped; the
        run continues with the remaining chunks.

        Input:
        - on_progress: optional callback(done, total, kept) invoked per chunk.

        Output:
        - A PipelineResult with ordered stage counts, including chunk_errors.

        Interacts with:
        - _prepare_records, chunk_records, PairGenerator.generate,
          filter_pairs, QualityJudge.score, dedup_pairs, near_dedup,
          chat_rows, split_rows, Sink.write.
        """
        cfg = self._cfg
        counts: dict[str, int] = {}
        chunks = chunk_records(
            _prepare_records(self._loader, cfg, self._record_limit, counts),
            max_chars=cfg.chunk.max_chars,
            overlap=cfg.chunk.overlap,
        )
        _log_prepared(counts)

        all_pairs: list[InstructionPair] = []
        generated = 0
        errors = 0
        for idx, chunk in enumerate(chunks):
            try:
                pairs = self._generator.generate(chunk)
                generated += len(pairs)

                if cfg.filters.enabled:
                    pairs = list(
                        filter_pairs(
                            pairs,
                            min_instruction_chars=cfg.filters.min_instruction_chars,
                            min_response_chars=cfg.filters.min_response_chars,
                            max_response_chars=cfg.filters.max_response_chars,
                        )
                    )

                if self._judge is not None:
                    for pair in pairs:
                        pair.score = self._judge.score(pair, chunk.text)
                    pairs = [
                        p for p in pairs if (p.score or 0.0) >= cfg.judge.min_score
                    ]
            except Exception as exc:
                errors += 1
                logger.warning("chunk %s failed and was skipped: %s", chunk.cid, exc)
                pairs = []

            all_pairs.extend(pairs)
            if on_progress is not None:
                on_progress(idx + 1, len(chunks), len(all_pairs))

        if cfg.dedup.enabled:
            before = len(all_pairs)
            all_pairs = dedup_pairs(all_pairs)
            if cfg.dedup.near:
                all_pairs = near_dedup(
                    all_pairs,
                    key=lambda p: f"{p.instruction} {p.response}",
                    threshold=cfg.dedup.near_threshold,
                    shingle_size=cfg.dedup.shingle_size,
                )
            logger.info("dedup: %d pairs -> %d", before, len(all_pairs))

        rows = chat_rows(all_pairs)
        splits = split_rows(rows, test_size=cfg.split.test_size, seed=cfg.split.seed)
        self._sink.write(splits)

        counts.update(
            {
                "chunks": len(chunks),
                "generated": generated,
                "kept": len(all_pairs),
                "chunk_errors": errors,
            }
        )
        counts.update({name: len(items) for name, items in splits.items()})
        return PipelineResult(counts=counts)


class ClassifierDataPipeline:
    """Turns labeled records into {text, label} rows. Fully deterministic, no LLM."""

    def __init__(
        self,
        *,
        cfg: PipelineConfig,
        loader: Loader,
        sink: Sink,
        record_limit: int | None = None,
    ):
        """
        Stores the injected collaborators and run settings.

        Input:
        - cfg: the full run config.
        - loader: a Loader port; must produce records carrying labels.
        - sink: a Sink port; destination for the final rows.
        - record_limit: optional cap on source records.

        Output:
        - None.

        Interacts with:
        - build_pipeline: constructs and injects all collaborators.
        """
        self._cfg = cfg
        self._loader = loader
        self._sink = sink
        self._record_limit = record_limit

    def run(self, *, on_progress: Progress | None = None) -> PipelineResult:
        """
        Executes load -> clean/filter/scrub -> drop unlabeled -> dedup ->
        balance -> format -> stratified split -> sink.

        Input:
        - on_progress: accepted for interface uniformity; unused, the run is
          fast and single-pass.

        Output:
        - A PipelineResult with ordered stage counts.

        Interacts with:
        - _prepare_records, dedup_by_key, balance_records, classifier_rows,
          split_rows, Sink.write.
        """
        cfg = self._cfg
        counts: dict[str, int] = {}
        labeled = [
            r
            for r in _prepare_records(self._loader, cfg, self._record_limit, counts)
            if r.label is not None
        ]
        _log_prepared(counts)

        if cfg.dedup.enabled:
            labeled = dedup_by_key(labeled, key=lambda r: r.text)

        if cfg.balance.enabled:
            before = len(labeled)
            labeled = balance_records(labeled, seed=cfg.balance.seed)
            logger.info("balance: %d records -> %d", before, len(labeled))

        rows = classifier_rows(labeled)
        splits = split_rows(
            rows,
            test_size=cfg.split.test_size,
            seed=cfg.split.seed,
            label_key="label",
        )
        self._sink.write(splits)

        counts["labeled"] = len(labeled)
        counts.update({name: len(items) for name, items in splits.items()})
        return PipelineResult(counts=counts)


class PretrainingDataPipeline:
    """Turns raw corpora into clean, deduplicated text rows. No LLM."""

    def __init__(
        self,
        *,
        cfg: PipelineConfig,
        loader: Loader,
        sink: Sink,
        record_limit: int | None = None,
    ):
        """
        Stores the injected collaborators and run settings.

        Input:
        - cfg: the full run config.
        - loader: a Loader port; source of raw text records.
        - sink: a Sink port; destination for the final rows.
        - record_limit: optional cap on source records.

        Output:
        - None.

        Interacts with:
        - build_pipeline: constructs and injects all collaborators.
        """
        self._cfg = cfg
        self._loader = loader
        self._sink = sink
        self._record_limit = record_limit

    def run(self, *, on_progress: Progress | None = None) -> PipelineResult:
        """
        Executes load -> clean/filter/scrub -> chunk -> dedup -> format ->
        split -> sink.

        Input:
        - on_progress: accepted for interface uniformity; unused, the run is
          fast and single-pass.

        Output:
        - A PipelineResult with ordered stage counts.

        Interacts with:
        - _prepare_records, chunk_records, dedup_by_key, near_dedup,
          text_rows, split_rows, Sink.write.
        """
        cfg = self._cfg
        counts: dict[str, int] = {}
        chunks = chunk_records(
            _prepare_records(self._loader, cfg, self._record_limit, counts),
            max_chars=cfg.chunk.max_chars,
            overlap=cfg.chunk.overlap,
        )
        _log_prepared(counts)

        kept = chunks
        if cfg.dedup.enabled:
            kept = dedup_by_key(kept, key=lambda c: c.text)
            if cfg.dedup.near:
                kept = near_dedup(
                    kept,
                    key=lambda c: c.text,
                    threshold=cfg.dedup.near_threshold,
                    shingle_size=cfg.dedup.shingle_size,
                )
            logger.info("dedup: %d chunks -> %d", len(chunks), len(kept))

        rows = text_rows(kept)
        splits = split_rows(rows, test_size=cfg.split.test_size, seed=cfg.split.seed)
        self._sink.write(splits)

        counts.update({"chunks": len(chunks), "kept": len(kept)})
        counts.update({name: len(items) for name, items in splits.items()})
        return PipelineResult(counts=counts)
