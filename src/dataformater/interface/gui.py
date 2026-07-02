try:
    import gradio as gr  # pyright: ignore[reportMissingImports]
except ImportError as exc:
    raise RuntimeError(
        "The desktop UI needs gradio. Install with: pip install dataformater[ui]"
    ) from exc

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from ..application.analysis import (
    DatasetStats,
    stats_from_records,
    stats_from_rows,
)
from ..application.config import (
    BalanceConfig,
    ChunkConfig,
    CleanConfig,
    DedupConfig,
    FilterConfig,
    GenerationConfig,
    JudgeConfig,
    PiiConfig,
    PipelineConfig,
    SinkConfig,
    SourceConfig,
    SplitConfig,
)
from ..domain.ports import Sink
from .container import build_loader, build_pipeline, build_sink

_PREVIEW_ROWS = 10

_SURFACE = "#fcfcfb"
_SERIES = "#2a78d6"
_GRID = "#e1e0d9"
_BASELINE = "#c3c2b7"
_MUTED = "#898781"
_INK = "#0b0b0b"


class CapturingSink:
    """Wraps the real sink and keeps a copy of the splits for the UI preview."""

    def __init__(self, inner: Sink):
        """
        Stores the wrapped sink.

        Input:
        - inner: the real Sink that persists the rows.

        Output:
        - None.
        """
        self._inner = inner
        self.splits: dict[str, list[dict[str, Any]]] = {}

    def write(self, splits: Mapping[str, Sequence[dict[str, Any]]]) -> None:
        """
        Captures a copy of the splits, then writes through to the real sink.

        Input:
        - splits: mapping of split name to its rows.

        Output:
        - None; the copy lands on self.splits.

        Interacts with:
        - the wrapped Sink.write: performs the real persistence.
        """
        self.splits = {name: list(rows) for name, rows in splits.items()}
        self._inner.write(splits)


def _style_axes(ax: Any) -> None:
    """
    Applies the shared chart chrome: recessive y-grid, muted ink, baseline
    as the only visible spine.

    Input:
    - ax: a matplotlib Axes, styled in place.

    Output:
    - None.
    """
    from matplotlib.ticker import MaxNLocator  # pyright: ignore[reportMissingImports]

    ax.set_facecolor(_SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(_BASELINE)
    ax.tick_params(colors=_MUTED, labelsize=9)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)


def _length_figure(stats: DatasetStats, title: str) -> Any:
    """
    Builds the text-length histogram for one dataset stage. Single series,
    one hue, so the title carries identity and no legend is needed.

    Input:
    - stats: the DatasetStats holding char_lengths.
    - title: chart title naming the stage.

    Output:
    - A matplotlib Figure, or None when there is no data.

    Interacts with:
    - _style_axes: applies the shared chrome.
    """
    if not stats.char_lengths:
        return None
    import matplotlib  # pyright: ignore[reportMissingImports]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

    fig, ax = plt.subplots(figsize=(6, 3.2), facecolor=_SURFACE)
    bins = min(30, max(5, int(len(stats.char_lengths) ** 0.5) + 1))
    ax.hist(
        stats.char_lengths,
        bins=bins,
        color=_SERIES,
        edgecolor=_SURFACE,
        linewidth=1.0,
    )
    _style_axes(ax)
    ax.set_title(title, color=_INK, fontsize=11, loc="left")
    ax.set_xlabel("characters per item", color=_MUTED, fontsize=9)
    ax.set_ylabel("items", color=_MUTED, fontsize=9)
    fig.tight_layout()
    return fig


def _label_figure(stats: DatasetStats, title: str) -> Any:
    """
    Builds the label-distribution bar chart for one dataset stage. One
    measure across categories, so a single hue with direct value labels.

    Input:
    - stats: the DatasetStats holding label_counts.
    - title: chart title naming the stage.

    Output:
    - A matplotlib Figure, or None when the dataset carries no labels.

    Interacts with:
    - _style_axes: applies the shared chrome.
    """
    if not stats.label_counts:
        return None
    import matplotlib  # pyright: ignore[reportMissingImports]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

    labels = sorted(stats.label_counts)
    values = [stats.label_counts[k] for k in labels]
    fig, ax = plt.subplots(figsize=(6, 3.2), facecolor=_SURFACE)
    bars = ax.bar(
        labels, values, width=0.55, color=_SERIES, edgecolor=_SURFACE, linewidth=2.0
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom",
            color=_INK,
            fontsize=9,
        )
    _style_axes(ax)
    ax.set_title(title, color=_INK, fontsize=11, loc="left")
    ax.set_ylabel("items", color=_MUTED, fontsize=9)
    fig.tight_layout()
    return fig


def _samples_frame(stats: DatasetStats) -> Any:
    """
    Builds the sample-rows table for one dataset stage.

    Input:
    - stats: the DatasetStats holding samples.

    Output:
    - A pandas DataFrame (gradio ships pandas), empty when no samples.
    """
    import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]

    return pd.DataFrame(stats.samples)


def _stats_summary(stats: DatasetStats, heading: str, extra: str = "") -> str:
    """
    Renders one stage's headline numbers as markdown.

    Input:
    - stats: the DatasetStats to summarize.
    - heading: the section heading.
    - extra: optional extra markdown appended after the bullets.

    Output:
    - A markdown string with item count, average length, and label classes.
    """
    lines = [
        f"### {heading}",
        f"- **Items:** {stats.count}",
        f"- **Avg length:** {stats.avg_chars:.0f} chars ({stats.avg_words:.0f} words)",
    ]
    if stats.label_counts:
        lines.append(f"- **Classes:** {len(stats.label_counts)}")
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def _stage_view(
    stats: DatasetStats, heading: str, stage: str, extra: str = ""
) -> tuple[str, Any, Any, Any]:
    """
    Builds the full four-output view (summary, two charts, samples table)
    for one dataset stage, so before and after render identically.

    Input:
    - stats: the DatasetStats of the stage.
    - heading: the stage heading for the summary markdown.
    - stage: the short stage word used in chart titles ("before"/"after").
    - extra: optional extra markdown for the summary.

    Output:
    - (summary markdown, length figure, label figure, samples DataFrame).

    Interacts with:
    - _stats_summary, _length_figure, _label_figure, _samples_frame.
    """
    return (
        _stats_summary(stats, heading, extra),
        _length_figure(stats, f"Text length: {stage}"),
        _label_figure(stats, f"Label distribution: {stage}"),
        _samples_frame(stats),
    )


def _text_list(raw: str) -> list[str]:
    """
    Parses a comma-separated field into a clean list.

    Input:
    - raw: user input like "title, body".

    Output:
    - A list of non-empty trimmed strings.
    """
    return [part.strip() for part in raw.split(",") if part.strip()]


def _source_params(
    source_type: str,
    path: str,
    kaggle_file: str,
    text_columns: str,
    label_column: str,
    hf_split: str,
    pdf_mode: str,
) -> dict[str, Any]:
    """
    Maps the form fields onto the constructor params of the chosen loader.

    Input:
    - source_type: one of the loader registry keys.
    - path: file/folder path, HF dataset id, or Kaggle slug depending on type.
    - kaggle_file: CSV filename inside a Kaggle dataset.
    - text_columns: comma-separated text columns (or JSONL text field).
    - label_column: optional label column/field.
    - hf_split: dataset split for the huggingface loader.
    - pdf_mode: "page" or "document" for the pdf loader.

    Output:
    - The params dict for the loader, matching interface/container registries.

    Interacts with:
    - _text_list: parses the column list.
    """
    cols = _text_list(text_columns)
    label = label_column.strip() or None
    params: dict[str, Any]
    if source_type == "csv":
        params = {"path": path, "text_columns": cols}
        if label:
            params["label_column"] = label
    elif source_type == "pdf":
        params = {"path": path, "mode": pdf_mode}
    elif source_type == "text":
        params = {"path": path}
    elif source_type == "jsonl":
        params = {"path": path, "text_field": cols[0] if cols else "text"}
        if label:
            params["label_field"] = label
    elif source_type == "huggingface":
        params = {"name": path, "text_columns": cols, "split": hf_split}
        if label:
            params["label_column"] = label
    else:
        params = {"dataset": path, "file": kaggle_file, "text_columns": cols}
        if label:
            params["label_column"] = label
    return params


def _make_config(
    task: str,
    source_type: str,
    path: str,
    kaggle_file: str,
    text_columns: str,
    label_column: str,
    hf_split: str,
    pdf_mode: str,
    clean_enabled: bool,
    filters_enabled: bool,
    pii_enabled: bool,
    max_chars: float,
    overlap: float,
    gen_model: str,
    styles: list[str],
    pairs_per_chunk: float,
    judge_enabled: bool,
    judge_model: str,
    min_score: float,
    dedup_enabled: bool,
    near_dedup: bool,
    balance_enabled: bool,
    test_size: float,
    sink_type: str,
    sink_path: str,
    hf_private: bool,
) -> PipelineConfig:
    """
    Builds a full PipelineConfig from the form values.

    Input:
    - the raw values of every form control, in layout order; numeric controls
      arrive as floats and are cast where the config wants ints.

    Output:
    - A PipelineConfig equivalent to what a YAML file would produce.

    Interacts with:
    - _source_params: maps the source section.
    """
    if sink_type == "jsonl":
        sink_params: dict[str, Any] = {"path": sink_path}
    else:
        sink_params = {"repo_id": sink_path, "private": hf_private}
    return PipelineConfig(
        source=SourceConfig(
            type=source_type,
            params=_source_params(
                source_type, path, kaggle_file, text_columns,
                label_column, hf_split, pdf_mode,
            ),
        ),
        task=task,
        clean=CleanConfig(enabled=clean_enabled),
        filters=FilterConfig(enabled=filters_enabled),
        pii=PiiConfig(enabled=pii_enabled),
        chunk=ChunkConfig(max_chars=int(max_chars), overlap=int(overlap)),
        generation=GenerationConfig(
            model=gen_model,
            styles=list(styles) or ["qa"],
            pairs_per_chunk=int(pairs_per_chunk),
        ),
        judge=JudgeConfig(
            enabled=judge_enabled, model=judge_model, min_score=min_score
        ),
        dedup=DedupConfig(enabled=dedup_enabled, near=near_dedup),
        split=SplitConfig(test_size=test_size),
        balance=BalanceConfig(enabled=balance_enabled),
        sink=SinkConfig(type=sink_type, params=sink_params),
    )


def _config_yaml(cfg: PipelineConfig) -> str:
    """
    Renders a config as the equivalent YAML, so a UI run stays reproducible
    from the CLI.

    Input:
    - cfg: the PipelineConfig to render.

    Output:
    - A YAML string in the same shape load_config reads.
    """
    return yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False)


def _preview_source(
    source_type: str,
    path: str,
    kaggle_file: str,
    text_columns: str,
    label_column: str,
    hf_split: str,
    pdf_mode: str,
    record_limit: float,
) -> tuple[str, Any, Any, Any]:
    """
    Pulls the configured source untouched and renders the before view.

    Input:
    - the source form fields (see _source_params), then:
    - record_limit: cap on records; 0 means no cap.

    Output:
    - (summary markdown, length figure, label figure, samples table); on
      failure the markdown carries the error and the rest are empty.

    Interacts with:
    - _source_params, build_loader, stats_from_records, _stage_view.
    """
    try:
        cfg = PipelineConfig(
            source=SourceConfig(
                type=source_type,
                params=_source_params(
                    source_type, path, kaggle_file, text_columns,
                    label_column, hf_split, pdf_mode,
                ),
            )
        )
        records = list(build_loader(cfg).load())
        if record_limit > 0:
            records = records[: int(record_limit)]
        stats = stats_from_records(records)
    except Exception as exc:
        return f"**Error:** {exc}", None, None, None
    return _stage_view(stats, "Source (before)", "before")


def _run(
    task: str,
    source_type: str,
    path: str,
    kaggle_file: str,
    text_columns: str,
    label_column: str,
    hf_split: str,
    pdf_mode: str,
    clean_enabled: bool,
    filters_enabled: bool,
    pii_enabled: bool,
    max_chars: float,
    overlap: float,
    gen_model: str,
    styles: list[str],
    pairs_per_chunk: float,
    judge_enabled: bool,
    judge_model: str,
    min_score: float,
    dedup_enabled: bool,
    near_dedup: bool,
    balance_enabled: bool,
    test_size: float,
    sink_type: str,
    sink_path: str,
    hf_private: bool,
    dry_run: bool,
    record_limit: float,
    progress: Any = gr.Progress(),
) -> tuple[str, dict[str, Any], str, str, Any, Any, Any]:
    """
    Runs the configured pipeline and returns the results panel plus the
    after view, whose charts mirror the source preview one-to-one.

    Input:
    - the form values (see _make_config), then:
    - dry_run: route LLM calls to the offline stub.
    - record_limit: cap on source records; 0 means no cap.
    - progress: Gradio progress tracker, injected by the framework.

    Output:
    - (summary text, preview dict, config YAML, after markdown, after length
      figure, after label figure, after samples table); on failure the
      summary carries the error and the views are empty.

    Interacts with:
    - _make_config, _config_yaml, build_sink, build_pipeline, CapturingSink,
      stats_from_rows, _stage_view, and the selected pipeline's run method.
    """
    cfg = _make_config(
        task, source_type, path, kaggle_file, text_columns, label_column,
        hf_split, pdf_mode, clean_enabled, filters_enabled, pii_enabled,
        max_chars, overlap, gen_model, styles, pairs_per_chunk,
        judge_enabled, judge_model, min_score, dedup_enabled, near_dedup,
        balance_enabled, test_size, sink_type, sink_path, hf_private,
    )
    config_yaml = _config_yaml(cfg)
    try:
        capture = CapturingSink(build_sink(cfg))
        limit = int(record_limit) if record_limit > 0 else None
        pipeline = build_pipeline(
            cfg, dry_run=dry_run, record_limit=limit, sink=capture
        )

        def on_progress(done: int, total: int, kept: int) -> None:
            """
            Forwards pipeline progress to the Gradio progress bar.

            Input:
            - done: chunks processed so far.
            - total: total chunk count.
            - kept: pairs kept so far.

            Output:
            - None.
            """
            progress(done / total, desc=f"chunk {done}/{total}, kept {kept}")

        result = pipeline.run(on_progress=on_progress)
    except Exception as exc:
        return f"Error: {exc}", {}, config_yaml, "", None, None, None

    summary = " | ".join(f"{k}: {v}" for k, v in result.counts.items())
    destination = f"{cfg.sink.type} -> {sink_path}" + (" [DRY RUN]" if dry_run else "")
    preview = {
        name: rows[:_PREVIEW_ROWS] for name, rows in capture.splits.items()
    }
    all_rows = [row for split in capture.splits.values() for row in split]
    split_line = ", ".join(f"{k}: {len(v)}" for k, v in capture.splits.items())
    after_view = _stage_view(
        stats_from_rows(all_rows),
        "Transformed (after)",
        "after",
        f"- **Splits:** {split_line}",
    )
    return (f"Done ({destination}). {summary}", preview, config_yaml, *after_view)


def build_app() -> Any:
    """
    Builds the Gradio Blocks application.

    Input:
    - None.

    Output:
    - The gr.Blocks app, ready to launch.

    Interacts with:
    - _run: the Run button handler.
    """
    with gr.Blocks(title="dataformater") as app:
        gr.Markdown("# dataformater\nTurn any source into training-ready data.")

        with gr.Row():
            with gr.Column(scale=1):
                task = gr.Radio(
                    ["instruction", "classifier", "pretraining"],
                    value="instruction",
                    label="Training target",
                )

                gr.Markdown("### Source")
                source_type = gr.Dropdown(
                    ["csv", "pdf", "text", "jsonl", "huggingface", "kaggle"],
                    value="csv",
                    label="Source type",
                )
                path = gr.Textbox(
                    label="Path / dataset id",
                    placeholder="data/sample.csv, owner/kaggle-slug, or HF dataset id",
                )
                kaggle_file = gr.Textbox(
                    label="File inside Kaggle dataset", visible=False
                )
                text_columns = gr.Textbox(
                    label="Text columns (comma-separated)", value="text"
                )
                label_column = gr.Textbox(label="Label column (optional)")
                hf_split = gr.Textbox(label="HF split", value="train", visible=False)
                pdf_mode = gr.Radio(
                    ["page", "document"], value="page",
                    label="PDF granularity", visible=False,
                )

                gr.Markdown("### Processing (traditional, no LLM)")
                clean_enabled = gr.Checkbox(True, label="Clean unicode/whitespace")
                filters_enabled = gr.Checkbox(True, label="Heuristic quality filters")
                pii_enabled = gr.Checkbox(True, label="Scrub PII (regex)")
                dedup_enabled = gr.Checkbox(True, label="Exact dedup")
                near_dedup = gr.Checkbox(False, label="Near-duplicate dedup (shingle Jaccard)")

                with gr.Group(visible=True) as chunk_group:
                    max_chars = gr.Number(2000, label="Chunk max chars", precision=0)
                    overlap = gr.Number(200, label="Chunk overlap", precision=0)

                with gr.Group(visible=True) as instruction_group:
                    gr.Markdown("### Generation (LLM)")
                    gen_model = gr.Textbox(
                        "anthropic/claude-opus-4-8", label="Generation model"
                    )
                    styles = gr.CheckboxGroup(
                        ["qa", "summarization", "explain", "extraction"],
                        value=["qa"],
                        label="Pair styles",
                    )
                    pairs_per_chunk = gr.Number(3, label="Pairs per chunk", precision=0)
                    judge_enabled = gr.Checkbox(False, label="LLM quality judge")
                    judge_model = gr.Textbox(
                        "anthropic/claude-haiku-4-5-20251001", label="Judge model"
                    )
                    min_score = gr.Slider(0.0, 1.0, value=0.6, label="Min judge score")

                with gr.Group(visible=False) as classifier_group:
                    balance_enabled = gr.Checkbox(False, label="Balance classes")

                test_size = gr.Slider(0.0, 0.5, value=0.0, label="Test split fraction")

                gr.Markdown("### Destination")
                sink_type = gr.Dropdown(
                    ["jsonl", "huggingface"], value="jsonl", label="Sink"
                )
                sink_path = gr.Textbox(
                    "out/dataset.jsonl", label="Output path / HF repo id"
                )
                hf_private = gr.Checkbox(True, label="Private HF repo", visible=False)

            with gr.Column(scale=1):
                gr.Markdown("### Run")
                dry_run = gr.Checkbox(
                    True, label="Dry run (offline stub LLM, no API key, no cost)"
                )
                record_limit = gr.Number(
                    0, label="Record limit (0 = all)", precision=0
                )
                preview_btn = gr.Button("Preview source", variant="secondary")
                run_btn = gr.Button("Run pipeline", variant="primary")
                summary = gr.Textbox(label="Result", interactive=False)
                preview = gr.JSON(label=f"Preview (first {_PREVIEW_ROWS} rows per split)")
                config_yaml = gr.Code(
                    label="Equivalent YAML (save as config/*.yaml for the CLI)",
                    language="yaml",
                )

        gr.Markdown("## Dataset views")
        with gr.Row():
            with gr.Column():
                before_md = gr.Markdown("### Source (before)\nPress Preview source.")
                before_len = gr.Plot(label="Text length", format="png")
                before_labels = gr.Plot(label="Labels", format="png")
                before_samples = gr.Dataframe(label="Sample records", wrap=True)
            with gr.Column():
                after_md = gr.Markdown("### Transformed (after)\nRun the pipeline.")
                after_len = gr.Plot(label="Text length", format="png")
                after_labels = gr.Plot(label="Labels", format="png")
                after_samples = gr.Dataframe(label="Sample rows", wrap=True)

        def on_task_change(value: str) -> tuple[Any, Any, Any]:
            """
            Shows only the sections relevant to the chosen task.

            Input:
            - value: the selected task.

            Output:
            - Visibility updates for the instruction, classifier, and chunk
              groups, in that order.
            """
            return (
                gr.update(visible=value == "instruction"),
                gr.update(visible=value == "classifier"),
                gr.update(visible=value in ("instruction", "pretraining")),
            )

        def on_source_change(value: str) -> tuple[Any, Any, Any, Any, Any]:
            """
            Shows only the source fields relevant to the chosen loader.

            Input:
            - value: the selected source type.

            Output:
            - Visibility updates for kaggle_file, hf_split, pdf_mode,
              text_columns, and label_column, in that order.
            """
            tabular = value in ("csv", "jsonl", "huggingface", "kaggle")
            return (
                gr.update(visible=value == "kaggle"),
                gr.update(visible=value == "huggingface"),
                gr.update(visible=value == "pdf"),
                gr.update(visible=tabular),
                gr.update(visible=tabular),
            )

        def on_sink_change(value: str) -> Any:
            """
            Shows the private-repo toggle only for the Hugging Face sink.

            Input:
            - value: the selected sink type.

            Output:
            - A visibility update for hf_private.
            """
            return gr.update(visible=value == "huggingface")

        task.change(
            on_task_change, [task], [instruction_group, classifier_group, chunk_group]
        )
        source_type.change(
            on_source_change,
            [source_type],
            [kaggle_file, hf_split, pdf_mode, text_columns, label_column],
        )
        sink_type.change(on_sink_change, [sink_type], [hf_private])

        preview_btn.click(
            _preview_source,
            inputs=[
                source_type, path, kaggle_file, text_columns, label_column,
                hf_split, pdf_mode, record_limit,
            ],
            outputs=[before_md, before_len, before_labels, before_samples],
        )
        run_btn.click(
            _run,
            inputs=[
                task, source_type, path, kaggle_file, text_columns,
                label_column, hf_split, pdf_mode, clean_enabled,
                filters_enabled, pii_enabled, max_chars, overlap, gen_model,
                styles, pairs_per_chunk, judge_enabled, judge_model,
                min_score, dedup_enabled, near_dedup, balance_enabled,
                test_size, sink_type, sink_path, hf_private, dry_run,
                record_limit,
            ],
            outputs=[
                summary, preview, config_yaml,
                after_md, after_len, after_labels, after_samples,
            ],
        )

    return app


def launch_ui(port: int | None = None) -> None:
    """
    Builds and launches the UI in the default browser.

    Input:
    - port: optional fixed server port; Gradio picks one when None.

    Output:
    - None; blocks until the server is closed.

    Interacts with:
    - build_app: constructs the Blocks application.
    """
    build_app().launch(server_port=port, inbrowser=True, show_api=False)
