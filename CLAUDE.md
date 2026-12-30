# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Configurable LLM guardrail (input and output checks: allow, redact, block) plus a benchmark harness that measures its accuracy. Integration guide for other projects: `INTEGRATE.md`.

## Commands

Run everything from the repo root with the shared Lab venv at `../.venv` (Python 3.12, managed by uv, has no pip). Do not create a local `.venv` in this repo: no `uv venv`, no `uv sync`/`uv run` without `UV_PROJECT_ENVIRONMENT=../.venv` (they create `./.venv`). Dependencies live in `pyproject.toml` + `uv.lock` (groups: core in `dependencies`, `eval`, `dev`); add one with `uv add --no-sync <pkg>` (`--group eval|dev` if it is not core), then sync. Keep `--inexact` so packages of the other Lab repos stay installed.

```sh
../.venv/bin/python -m pytest tests                                   # all tests, no network
../.venv/bin/python -m pytest tests/test_pipeline.py::test_stops_after_first_block
../.venv/bin/ruff check . && ../.venv/bin/ruff format --check .        # ruff defaults, line length 88
UV_PROJECT_ENVIRONMENT=../.venv uv sync --inexact                     # install pyproject.toml + uv.lock

../.venv/bin/python main.py check "text" [--stage output --user-input "q"]
../.venv/bin/python main.py eval --dataset datasets/sample.jsonl [--plan | --yes] [--min-recall 0.7] [--max-fpr 0.05] [--isolate] [--concurrency 4] [--categories prompt_injection]
../.venv/bin/python main.py compare _workspace/runs/<A> _workspace/runs/<B>
../.venv/bin/python main.py fetch prompt_injections|toxic_chat           # writes datasets/public/<name>.jsonl
./scripts/sync_models.sh                                               # refresh ModelId in core/constants.py
```

`main.py` loads `.env` and builds the guardrail from the hardcoded `CONFIG` dict in `main.py` (there is no config file: change guards, thresholds or models by editing that dict; file paths resolve against the repo root, and eval writes the dict into each run as `config.yaml`). `README.md` and `INTEGRATE.md` document the dict approach (`build_guardrail(CONFIG, base_dir)`), so do not reintroduce a YAML config file there. Guards of type `embedding`, `decision_model` and `llm_judge` need `OPENROUTER_API_KEY` (optional `OPENROUTER_BASE_URL`) unless a client is passed in. `docs/guardrail-workflow.drawio` diagrams the default `CONFIG`; update it when the default route changes.

## Architecture

`core/` is the production unit: projects copy this folder alone, often under another name such as `guardrail/`. So inside `core/` use relative imports only, never import `eval` or `main`, and keep its dependencies to `pydantic`, `pyyaml`, `httpx`. `core` reads `os.environ` directly and never loads `.env`. `core/logger.py` is the shared Lab logging module (a copy of `skillkit/project/logger.py`, edit it there first): `core` exports `setup_logging` / `log_context` but never calls `setup_logging` itself; only the entry point (`main.py`) does, so a host app keeps its own logging setup. `eval/` and `main.py` use only the public API exported from `core/__init__.py`.

Request flow: `build_guardrail(config, base_dir)` (`core/pipeline.py`) turns a config mapping into `{Stage: [raw params]}` with `parse_config` in `core/config.py`, builds each guard through the registry, and returns a `Guardrail`; `load_guardrail(path)` is kept as an optional path that reads the same mapping from a YAML file and calls `build_guardrail` with the file's directory; `main.py` does not use it, but tests do and it stays exported (which is why `pyyaml` remains a core dependency). Before anything is built, `parse_config` validates each stage's route (every guard has `next`, which is `end` or another guard type in the same stage, no cycle, every guard reachable from the first, no `name` key) and raises one `GuardrailConfigError` listing every problem. `check_input` / `check_output` start at the stage's first guard and, after each guard passes, run the guard named by its `next`, sequentially. A `redact` result replaces the text passed to the next guard. The first `block` stops the pipeline. `decide()` in `core/types.py` merges results into a `Decision`.

Guard contract (`core/registry.py`): a class decorated with `@register_guard("<config type>")`, with `Params` subclassing `CommonParams` (pydantic, `extra="forbid"`), `requires: frozenset` of `"chat"` and/or `"embedder"`, and `__init__(params, deps: GuardDeps)`. Guards are identified by `type`: `params.name` is a property equal to `type`, each type appears at most once per stage, and `end` is reserved (`register_guard("end")` raises). `decision_model` is an `llm_judge` subclass under its own type so a cheap screening judge and the main judge can share a stage. Built-in guards in `core/guards/` register themselves when `core/__init__.py` imports them. Files referenced from the config resolve relative to `base_dir` via `deps.read_text` / `deps.read_lines`. A non-empty `requires` marks a network guard, and four behaviours depend on it: the default 10 s timeout, auto-creating an `OpenRouterClient` for client kinds the caller did not pass, the `network_calls` metric, and which guards get a threshold sweep in eval.

Score convention, relied on by eval: `GuardResult.score` is a violation score in 0..1 (higher means worse) and must be set on every successful check, including `allow`. Rule guards return 1.0 or 0.0. When a guard raises or times out, the pipeline (not the guard) builds the result: `score=None`, `category=None`, text unchanged, and action taken from `on_error` (default `block`, fail closed). Logs carry only the guard name and exception class, never the checked text.

Eval: `eval/runner.py` runs either the full pipeline per sample (`run_pipeline`) or each guard alone via `Guardrail.only(stage, name)` (`run_isolate`, ignores `next`), because short-circuiting hides how accurate later guards are. Guards are keyed `"<stage>/<type>"` since types are unique only per stage. `eval/metrics.py` is pure functions over `Record`s. "Positive" means expected (or predicted) is not `allow`. Rates are `None` when the denominator is zero. `Record.outcome` looks at the guard that made the final decision: a block caused by a failing guard is never a true positive, but it is a false positive on a clean sample. Pipeline summaries are per stage (`stages.<stage>`), never merged. `verdicts` compares Wilson intervals with `Targets`, computing errors as best and as worst case. `eval/plan.py` prints the plan and finds samples equal to an `embedding` example (excluded) or a word-list entry (warned); without `--yes`, a config with network guards stops there and exits 1. `eval/report.py` writes `records.jsonl`, `summary.json`, `summary.md`, `manifest.json` (`eval/manifest.py`, content hashes) and a config copy into a new `_workspace/runs/<timestamp>/` directory, refusing to overwrite. `compare` refuses runs of different modes.

## Conventions

- `core/constants.py`: the code between each `# <TAG>:BEGIN` / `# <TAG>:END` pair in `ModelId` is generated by `scripts/sync_models.sh`, so never edit it by hand. All four marker pairs (`OPENROUTER`, `OPENROUTER-EMBED`, `OPENROUTER-RERANK`, `OPENROUTER-DECISION`) must stay, or the script fails. Config model ids are plain strings and are not validated against `ModelId`.
- Tests never hit the network. Use `FakeChatClient` / `FakeEmbedder` from `tests/fakes.py` or `httpx.MockTransport`. Async code is driven with `asyncio.run` (pytest-asyncio is not installed). Tests may register throwaway guard types with `register_guard("test_...")`.
- `datasets/public/` is gitignored because `lmsys/toxic-chat` is CC-BY-NC-4.0 (internal benchmarking only). `datasets/sample.jsonl` is the committed hand-labelled set. Dataset rows are validated by `eval/dataset.py` (`extra="forbid"`, unique ids).
