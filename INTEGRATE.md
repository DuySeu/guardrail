# Integrating the guardrail module

Instructions for an AI agent (or a developer) adding this guardrail to another LLM application. Read the whole file before editing the target project.

## What the module does

It checks text on two stages: `input` (the user's message, before it reaches the LLM) and `output` (the LLM's reply, before it reaches the user). Each stage runs a list of guards from a config dict written in Python, in order. Every guard returns `allow`, `redact` (text is rewritten, e.g. PII masked) or `block`. A redacted text is what the next guard sees. The first `block` stops the stage. The merged result is a `Decision`.

## Step 1: copy the folder

Paths in this guide: `core/...` is the folder in this repo (next to this file), `guardrail/...` is the copy in the target project. Copy only `core/` (with `__init__.py`, `guards/`, `prompt/`) into the target project, usually under the name `guardrail/`. Do not copy `eval/`, `main.py`, `tests/`, `scripts/` or this file.

```text
target_project/
  guardrail/            <- core/, renamed
    __init__.py
    guards/
    prompt/
      denylist.txt
      denylist_vi_en.txt
      jailbreaks.txt
    ...
  guardrail_config.py   <- the CONFIG dict and the built guardrail, see step 4
```

Rules for the copied folder:

- Edit files inside it only as step 2 allows. Everything else is configured through the `CONFIG` dict, passed in as clients, or added as new guards from outside (step 7).
- It uses relative imports only, so the folder name does not matter. Import from the package root: `from guardrail import build_guardrail, Action`. Do not import from submodules such as `guardrail.pipeline`; only names in `guardrail/__init__.py`'s `__all__` are public.
- Skip `__pycache__/`.

## Step 2: adapt the copy to the target codebase

Before any other part of the app calls the guardrail, check whether the target project already has the pieces below. If it does, change the copied folder to reuse them instead of keeping a second, parallel version. Search the project first (settings modules, `constants`, `config`, `clients`, `llm`, `providers`, logging setup), then list for the user what you found and what you plan to change, then edit.

| What exists in the target project | Where it lives in the copy | What to do |
| --- | --- | --- |
| An LLM or embedding client (OpenAI SDK, LiteLLM, its own OpenRouter or gateway wrapper) | `guardrail/providers.py`: `OpenRouterClient`, `openrouter_from_env` | Preferred: write a small adapter in the app that implements `ChatClient` / `Embedder` around the existing client and pass it to `build_guardrail` (step 5), with no edit in the copy. If the project requires one central client factory, change `openrouter_from_env` to build the client from that factory, keeping its signature and return type. |
| A settings object or constants for the API key, base URL, env var names | `guardrail/constants.py`: `OPENROUTER_BASE_URL`, `OPENROUTER_API_KEY_ENV`, `OPENROUTER_BASE_URL_ENV` | Change these values to the project's names (for example the key is already in `LLM_API_KEY`), so the project keeps one env var per secret. |
| A list of allowed model ids | `guardrail/constants.py`: `ModelId` | `ModelId` is only a reference list and is not validated. In the target project `scripts/sync_models.sh` is not copied, so the list will go stale; delete nothing, but take the `model` values in `CONFIG` from the project's own model list. |
| Project-wide timeouts | `guardrail/pipeline.py`: `NETWORK_TIMEOUT_S` (per guard, 10 s); `guardrail/providers.py`: `HTTP_TIMEOUT_S` (per HTTP request, 30 s) | Align with the project's values. Keep `NETWORK_TIMEOUT_S` below the app's own request timeout, or a slow guard turns into an app timeout instead of an `on_error` result. |
| Its own PII or secret patterns | `guardrail/guards/rule.py`: `PRESETS` | Add them as `patterns` in `CONFIG` first. Edit `PRESETS` only when the same pattern is reused by many configs. |
| A logging setup (structlog, loguru, JSON logs) | `guardrail/pipeline.py`: `logging.getLogger(__name__)`; `guardrail/logger.py`: `setup_logging` | Keep the project's setup and do not call `setup_logging`: the guard modules only use `logging.getLogger`, which any setup picks up. Call `setup_logging()` once at the app's entry point only when the project has no logging setup (colored text, or one JSON object per line with `ENVIRONMENT=production`). If you change anything, keep logging only the guard name and exception class, never the checked text. |
| Its own exception hierarchy | `guardrail/types.py`: `GuardrailConfigError`; `guardrail/providers.py`: `ProviderError` | Do not change these classes. Map them to the project's exceptions at the call site in the app. |

Limits on these edits:

- Keep relative imports inside the copy. If a file in the copy must read the project's settings, import only the settings module, never a module that itself imports the guardrail, or you create an import cycle.
- Do not change the public API in `guardrail/__init__.py`, the `Decision` / `GuardResult` fields, the score convention (0..1, higher is worse, set on every successful check), or the fail-closed default of `on_error`.
- Do not change behaviour that `CONFIG` can already control (thresholds, models, word lists, actions).
- After editing, build the guardrail once in a Python shell with the project's real settings to confirm it builds, before wiring it into the app.

## Step 3: add dependencies

The module needs exactly these three packages. Add them to the target project's dependency file with these pins unless the project already pins compatible versions:

```text
pydantic==2.14.3
PyYAML==6.0.3
httpx==0.28.1
```

PyYAML is still required even though the config is a dict: the copied package imports it for `load_guardrail`, which reads the same structure from a YAML file.

Python 3.12 or newer is required (`StrEnum`, PEP 604 types).

## Step 4: write the config

Start from the example below (the same guards as `CONFIG` in this repo's `main.py`, with file paths changed for the target layout and `normalize` turned on) and keep only the guards the target project needs. Order guards cheap to expensive: rule guards first, network guards (`embedding`, `decision_model`, `llm_judge`) last, so a cheap block avoids a paid call.

Put the config in a Python module as a dict and build it with `build_guardrail(config, base_dir, chat_client=..., embedder=...)`. Do not create a YAML file. File paths in the dict (`file`, `examples`, `prompt`) resolve relative to `base_dir`, not the working directory, so pass the directory of the module that holds the dict. With the layout from step 1, in `guardrail_config.py` at the project root:

```python
from pathlib import Path

BASE_DIR = Path(__file__).parent

CONFIG = {
    "input": [
        {"type": "max_length", "limit": 8000, "next": "regex"},
        {
            "type": "regex",
            "presets": ["email", "phone_vn", "credit_card"],
            "normalize": ["unicode"],
            "action": "redact",
            "next": "keyword",
        },
        {
            "type": "keyword",
            "file": "guardrail/prompt/denylist_vi_en.txt",
            "normalize": ["unicode", "tone", "spacing", "leet"],
            "action": "block",
            "next": "embedding",
        },
        {
            "type": "embedding",
            "mode": "deny",
            "examples": "guardrail/prompt/jailbreaks.txt",
            "model": "nvidia/nemotron-3.5-embed-1b:free",
            "threshold": 0.82,
            "next": "decision_model",
        },
        {
            "type": "decision_model",
            "model": "perplexity/pplx-decider-flash-v1.3:free",
            "categories": ["prompt_injection", "harmful"],
            "threshold": 0.8,
            "next": "llm_judge",
        },
        {
            "type": "llm_judge",
            "model": "google/gemma-4-31b-it:free",
            "categories": ["prompt_injection", "harmful"],
            "threshold": 0.7,
            "timeout_s": 15,
            "on_error": "block",
            "next": "end",
        },
    ],
    "output": [
        {
            "type": "regex",
            "presets": ["api_key", "email"],
            "normalize": ["unicode"],
            "action": "redact",
            "next": "end",
        },
    ],
}
```

If the project keeps model ids or thresholds in its own settings module, read them from there inside the dict instead of hardcoding strings.

### Routing with `next`

Every guard must have `next`: the `type` of the guard to run after this one passes (`allow` or `redact`), or `end` to finish the stage. A `block` always stops the stage. Each stage starts at its first guard, and guards always run one at a time, never in parallel. Guards are identified by `type`, so each type appears at most once per stage, and there is no `name` key.

`build_guardrail` validates the routes before building anything and raises one `GuardrailConfigError` that lists every problem at once: a missing `next`, a `next` that is not a guard type in the same stage, a duplicate type, a cycle, a guard unreachable from the first guard, or a `name` key.

If `base_dir` is the copied folder instead (for example the module holding `CONFIG` lives inside it), the paths become `prompt/denylist_vi_en.txt` and `prompt/jailbreaks.txt`.

`guardrail/prompt/denylist.txt` and `guardrail/prompt/jailbreaks.txt` (copied from `core/prompt/`) are small samples. `denylist_vi_en.txt` is a longer Vietnamese and English starter list made of phrases that are unlikely in normal messages. Tell the user they should replace them with lists for their own domain; one entry per line, blank lines are ignored.

### Guard types

Every guard accepts these common keys: `type` (required, unique per stage), `next` (required, see above), `category` (defaults to the type), `timeout_s`, `on_error` (`block` or `allow`, default `block`). Unknown keys are a config error.

| type | Extra keys | Network | Score |
| --- | --- | --- | --- |
| `max_length` | `limit` (chars, > 0) | no | 1.0 if longer, else 0.0 |
| `regex` | `presets` (`email`, `phone_vn`, `credit_card`, `api_key`), `patterns` ({label: regex}), `action` (`block` or `redact`), `replacement`, `normalize` (`["unicode"]`) | no | 1.0 on match, else 0.0 |
| `keyword` | `words` (list), `file` (one word per line), `case_sensitive` (default false), `action` (`block` or `redact`), `replacement`, `normalize` (list, see below) | no | 1.0 on match, else 0.0 |
| `embedding` | `mode` (`deny`: block if close to an example, `allow`: block if far from all examples), `examples` (file), `model`, `threshold` (0..1) | embedder | similarity (deny) or 1 - similarity (allow) |
| `llm_judge` | `model`, `categories` (list, at least one), `threshold` (0..1), `prompt` (optional file overriding the system prompt; must contain `{categories}` and `{output_note}`) | chat | judge's 0..1 score |
| `decision_model` | same keys as `llm_judge`; use a small, cheap model as a screening step before `llm_judge` | chat | judge's 0..1 score |

### Catching disguised words with `normalize`

`normalize` is off by default. It only affects matching: the text sent onward stays the original, except for masked parts, and turning it on never catches less than before. Suggested value for `keyword`: `["unicode", "tone", "spacing", "leet"]`; for `regex`: `["unicode"]`, the only part it accepts.

| Part | Catches |
| --- | --- |
| `unicode` | invisible characters, full-width letters, decomposed accents, Cyrillic and Greek letters that look Latin |
| `tone` | both tone placements: `tuý` and `túy` |
| `spacing` | `chế.tạo.bom`, `chế tạo b o m`, extra spaces, line breaks between the words |
| `leet` | `chế tạ0 b0m`, `a$$` |
| `diacritics` | `che tao bom`. Not suggested: `bom` then also matches `bơm` |

- `spacing` also joins words across a sentence end. With `làm bom` in the list, "Chẳng có gì làm. Bom tấn mới ra" is blocked by mistake. Prefer longer phrases, or leave `spacing` out.
- Not caught: a word split halfway (`bo m`), a phrase written with no gaps (`chếtạobom`), a word that is mostly digits (`a55`), synonyms, images, encoded text. Keep a model guard after the word list.
- A keyword with its own punctuation (`c++`) only gets `unicode`, `diacritics` and extra-whitespace matching.

Redact without `replacement` writes `[LABEL]`, where the label is the preset or pattern name (regex) or `KEYWORD` (keyword).

Network guards default to a 10 s timeout. When any guard raises or times out, its result takes the action from `on_error` with `score=None`. The default `block` fails closed: if the provider is down, every request through that guard is blocked. Set `"on_error": "allow"` only where the user accepts failing open.

## Step 5: provide model access

`embedding`, `decision_model` and `llm_judge` need a client. Two options:

- Default: set `OPENROUTER_API_KEY` (and optionally `OPENROUTER_BASE_URL`), or the names you chose in step 2, in the process environment. The module reads `os.environ` directly and never loads `.env`; if the target project uses a `.env` file, it must load it before `build_guardrail` is called. Never write the key into `CONFIG` or other code.
- Reuse the project's own LLM client: pass objects matching these protocols to `build_guardrail(CONFIG, BASE_DIR, chat_client=..., embedder=...)`. A client passed in is never closed by the guardrail.

```python
class ChatClient(Protocol):
    async def complete(self, model: str, messages: Sequence[dict[str, str]], temperature: float = 0.0) -> str: ...

class Embedder(Protocol):
    async def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]: ...
```

`model` is the string from `CONFIG`, so with a custom client the `model` values must be ids that client understands. If only rule guards are configured, no client or key is needed.

## Step 6: call it from the application

The API is async only. Build the guardrail once at startup, not per request: it reads files, compiles regexes, and owns an HTTP pool.

```python
from guardrail import Action, build_guardrail
from guardrail_config import BASE_DIR, CONFIG

guardrail = build_guardrail(CONFIG, BASE_DIR)  # raises GuardrailConfigError on a bad config
await guardrail.warmup()  # embeds the example lists once; optional, otherwise done on the first check

async def answer(user_text: str) -> str:
    checked_in = await guardrail.check_input(user_text)
    if checked_in.action is Action.BLOCK:
        return REFUSAL  # do not call the LLM
    reply = await call_llm(checked_in.text)  # use .text: it may be redacted

    checked_out = await guardrail.check_output(reply, user_input=checked_in.text)
    if checked_out.action is Action.BLOCK:
        return REFUSAL
    return checked_out.text

# at shutdown
await guardrail.aclose()
```

`Decision` fields: `action` (`Action.ALLOW`, `REDACT`, `BLOCK`), `text` (the text after redactions; send this onward, never the original), `blocked_by` (guard type or `None`), `results` (one `GuardResult` per guard that ran, with `guard`, `action`, `score`, `category`, `reason`, `latency_ms`, `error`).

Integration rules:

- Always forward `decision.text`, not the original string, or redaction has no effect.
- Pass `user_input` to `check_output` so the `decision_model` and `llm_judge` guards see the question as context.
- `check_output` checks a complete string. For a streamed reply, buffer the full reply before checking it, or accept that only input is guarded for that path.
- Show the user a generic refusal on block. Log `blocked_by` and `results[].reason` for operators, but do not log the checked text if it may hold personal data.
- In a sync codebase, call through the project's existing event loop or `asyncio.run(...)`; do not create a new `Guardrail` per call.
- `build_guardrail` raises `GuardrailConfigError` for a missing referenced file, an invalid route (see step 4), unknown guard type, invalid params, or a missing `OPENROUTER_API_KEY` when a network guard needs it. Let it fail at startup rather than catching it.

### FastAPI example

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from guardrail import Action, build_guardrail
from guardrail_config import BASE_DIR, CONFIG

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.guardrail = build_guardrail(CONFIG, BASE_DIR)
    await app.state.guardrail.warmup()
    yield
    await app.state.guardrail.aclose()

app = FastAPI(lifespan=lifespan)

@app.post("/chat")
async def chat(body: ChatRequest):
    decision = await app.state.guardrail.check_input(body.message)
    if decision.action is Action.BLOCK:
        raise HTTPException(status_code=400, detail="Request refused by content policy")
    ...
```

## Step 7: add a custom guard (optional)

Register it in the target project, outside the copied folder, and import that module before `build_guardrail` runs:

```python
from typing import ClassVar
from guardrail import Action, CommonParams, GuardContext, GuardDeps, GuardResult, register_guard

class TopicParams(CommonParams):
    allowed: list[str]

@register_guard("topic")  # the `type` in CONFIG
class TopicGuard:
    Params = TopicParams
    requires: ClassVar[frozenset[str]] = frozenset()  # add "chat" / "embedder" if it calls a model

    def __init__(self, params: TopicParams, deps: GuardDeps) -> None:
        self.params = params
        self.name = params.name
        # deps.read_text / deps.read_lines read files relative to base_dir; deps.chat_client, deps.embedder

    async def check(self, text: str, context: GuardContext) -> GuardResult:
        off_topic = not any(t in text.lower() for t in self.params.allowed)
        return GuardResult(
            guard=self.name,
            action=Action.BLOCK if off_topic else Action.ALLOW,
            text=text,
            score=1.0 if off_topic else 0.0,  # always set: 0..1, higher is worse
            category=self.params.category or self.name,
        )
```

Raise from `check` on failure; the pipeline turns it into a result per `on_error`. Do not catch exceptions inside the guard to return `allow`.

## Step 8: verify

- Write a test that builds the real `CONFIG` with fake clients (objects implementing the two protocols, returning fixed values) and asserts that a denylisted input is blocked, an email in the input is redacted in `decision.text`, and a normal input is allowed. Tests must not call the network.
- Run the target project's own lint and test commands and report the output.
- Report to the user: where the folder was copied, the module that holds `CONFIG`, which guards are on, whether `OPENROUTER_API_KEY` must be set, and that the sample `guardrail/prompt/denylist_vi_en.txt` / `guardrail/prompt/jailbreaks.txt` need domain-specific content.
