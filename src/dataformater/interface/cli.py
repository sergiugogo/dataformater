from __future__ import annotations

import argparse
import logging
import sys

from ..application.config import load_config
from .container import build_pipeline


def main(argv: list[str] | None = None) -> int:
    """
    Parses command-line arguments and dispatches to a command.

    Input:
    - argv: optional argument list; defaults to sys.argv when None.

    Output:
    - A process exit code (0 on success).

    Interacts with:
    - _run: handles the `run` command.
    - _ui: handles the `ui` command.
    """
    parser = argparse.ArgumentParser(
        prog="dataformater",
        description="Turn any source into training-ready instruction data.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a pipeline from a config file")
    run.add_argument("-c", "--config", required=True, help="path to a YAML config")
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="use a stub LLM (no API key, no cost) to test the wiring",
    )
    run.add_argument(
        "--limit", type=int, default=None, help="cap number of source records"
    )
    run.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="log per-stage counts (loaded, dropped, deduped) to stderr",
    )

    ui = sub.add_parser("ui", help="launch the desktop interface in the browser")
    ui.add_argument(
        "--port", type=int, default=None, help="fixed server port (default: auto)"
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        return _run(args)
    if args.command == "ui":
        return _ui(args)
    return 1


def _ui(args: argparse.Namespace) -> int:
    """
    Executes the `ui` command: launch the Gradio interface.

    Input:
    - args: parsed argparse namespace with the optional port.

    Output:
    - A process exit code (0 when the server exits cleanly).

    Interacts with:
    - gui.launch_ui: builds and serves the app; imported lazily so the core
      CLI works without the ui extra installed.
    """
    from .gui import launch_ui

    launch_ui(port=args.port)
    return 0


def _run(args: argparse.Namespace) -> int:
    """
    Executes the `run` command: load config, wire the pipeline, run it.

    Input:
    - args: parsed argparse namespace with config, dry_run, and limit.

    Output:
    - A process exit code (0 on success). Progress and summary go to stderr.

    Interacts with:
    - load_config, build_pipeline, InstructionDataPipeline.run.
    """

    def progress(done: int, total: int, kept: int) -> None:
        """
        Prints per-chunk progress to stderr.

        Input:
        - done: chunks processed so far.
        - total: total chunk count.
        - kept: pairs kept so far.

        Output:
        - None.
        """
        print(f"  chunk {done}/{total} -> {kept} pairs kept", file=sys.stderr)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    cfg = load_config(args.config)
    pipeline = build_pipeline(cfg, dry_run=args.dry_run, record_limit=args.limit)

    print(
        f"Running pipeline: task={cfg.task} source={cfg.source.type} "
        f"-> sink={cfg.sink.type}" + (" [DRY RUN]" if args.dry_run else ""),
        file=sys.stderr,
    )
    result = pipeline.run(on_progress=progress)
    summary = " ".join(f"{k}={v}" for k, v in result.counts.items())
    print(f"Done. {summary}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
