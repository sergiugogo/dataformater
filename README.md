# dataformater

Turn **any source** (CSV, PDF, Kaggle, Hugging Face, JSONL, text folders) into
**training-ready data** for the model you want to build, then push it to the
Hugging Face Hub.

Three training targets, one config key apart:

| `task:` | Output rows | LLM used? |
|---------|-------------|-----------|
| `instruction` | chat-formatted `{"messages": [...]}` for fine-tuning | yes: pair generation, optional quality judge |
| `classifier` | `{"text": ..., "label": ...}` with balancing and stratified split | no |
| `pretraining` | clean, deduplicated `{"text": ...}` shards | no |

## Philosophy: traditional first, LLM last

Every stage that can be deterministic is deterministic: unicode/whitespace
cleaning, heuristic quality filters, regex PII scrubbing, exact dedup, and
near-duplicate dedup (MinHash/LSH candidate pruning verified with word-shingle
Jaccard), stratified splitting, class balancing. The LLM appears in exactly one
place (instruction-pair generation plus an optional judge), behind a single
pluggable seam, so runs are cheap, reproducible, and testable offline.

Built to behave like a data tool, not a demo: the record stream is processed
lazily (sources are never fully materialized up front), LLM calls retry with
exponential backoff, a failing chunk is logged and skipped instead of killing
the run, and `run -v` logs per-stage counts (loaded, dropped, deduped) so you
can see exactly what happened to your data.

```
source -> load -> clean -> filter -> scrub PII -> [task-specific middle] -> dedup -> split -> sink
```

## Architecture (layered + dependency inversion)

Dependencies point inward. Inner layers never import outer ones.

| Layer | Package | Responsibility |
|-------|---------|----------------|
| Interface | `interface/` | CLI + composition root (wires adapters to ports) |
| Application | `application/` | Task pipelines, pair generator, quality judge, formatters, config |
| Domain | `domain/` | Pure entities, ports (interfaces), pure transforms |
| Infrastructure | `infrastructure/` | Adapters: loaders, LiteLLM client, sinks |

The domain defines the `LLM`, `Loader`, and `Sink` interfaces; infrastructure
implements them. Adding a loader or sink means one adapter class plus one
registry line in `interface/container.py`.

## Quick start

```bash
pip install -e .            # core (classifier + pretraining tasks work out of the box)
pip install -e ".[all]"     # + litellm, pymupdf, datasets, kaggle

# Instruction data, fully offline with a stub LLM (no API key, no cost):
dataformater run -c config/example.yaml --dry-run

# Classifier and pretraining tasks never call an LLM:
dataformater run -c config/classifier.yaml
dataformater run -c config/pretraining.yaml

# Real instruction run: set a provider key, drop --dry-run
export ANTHROPIC_API_KEY=...     # or OPENAI_API_KEY, etc. (LiteLLM picks it up)
dataformater run -c config/example.yaml
```

## Desktop interface

```bash
pip install -e ".[ui]"
dataformater ui
```

Opens a local app in your browser: configure the whole pipeline with forms
(no YAML needed), **preview any source before transformation** with text-length
and label-distribution charts plus sample records, run the pipeline, and see
the **same charts for the transformed dataset** side by side. Every UI run also
shows the equivalent YAML, so you can save it and reproduce the run from the
CLI.

## Sources and destinations

Loaders: `csv`, `pdf`, `text` (folder of .txt/.md), `jsonl`, `huggingface`,
`kaggle`. Sinks: `jsonl` (one file per split), `huggingface`
(`push_to_hub`, all splits in one commit).

## Configuration

Everything about a run lives in one YAML file: task, source, cleaning,
filters, PII, chunking, generation, judge, dedup, split, balance, sink. See
`config/example.yaml`, `config/classifier.yaml`, `config/pretraining.yaml`.
Use a strong model for `generation` and a cheap one for `judge`.

## Tests

```bash
pip install -e ".[dev]"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
```

## Extending

- **New source?** Add a loader in `infrastructure/loaders/`, register it in
  `interface/container.py`.
- **New destination?** Add a sink the same way.
- **New training target?** Add a pipeline in `application/pipeline.py` and a
  formatter in `application/formatters.py`.
- **New LLM backend?** Implement `generate(prompt) -> str`; nothing else changes.

## Roadmap

- [ ] NER-based PII scrubbing (spaCy/Presidio) behind the same transform seam
- [ ] Embedding-pairs task (anchor/positive/negative)
- [ ] Dataset card auto-generation on push
- [ ] Language detection filter
- [ ] Checkpoint/resume for long LLM generation runs

## License

MIT, see [LICENSE](LICENSE).
