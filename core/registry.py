from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .providers import ChatClient, Embedder
from .types import GuardContext, GuardrailConfigError, GuardResult

# Reserved `next` value that ends a stage; no guard type may use it
END = "end"

_REGISTRY: dict[str, type[Guard]] = {}


@dataclass(frozen=True)
class GuardDeps:
    base_dir: Path
    chat_client: ChatClient | None = None
    embedder: Embedder | None = None

    # Read a file referenced from the YAML, relative to the YAML's directory
    def read_text(self, relative: str) -> str:
        path = self.base_dir / relative
        if not path.is_file():
            raise GuardrailConfigError(f"file not found: {path}")
        return path.read_text(encoding="utf-8")

    # Read non-blank, stripped lines of a referenced file
    def read_lines(self, relative: str) -> list[str]:
        return [line.strip() for line in self.read_text(relative).splitlines() if line.strip()]


# Parameters every guard accepts; each guard's Params subclasses this
class CommonParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    next: str | None = None
    category: str | None = None
    timeout_s: float | None = Field(default=None, gt=0)
    on_error: Literal["block", "allow"] = "block"

    # Guards are identified by their type, unique within a stage
    @property
    def name(self) -> str:
        return self.type


class Guard(Protocol):
    Params: ClassVar[type[CommonParams]]
    requires: ClassVar[frozenset[str]]
    name: str
    params: CommonParams

    def __init__(self, params: Any, deps: GuardDeps) -> None: ...

    async def check(self, text: str, context: GuardContext) -> GuardResult: ...


# Register a guard class under the YAML `type` name
def register_guard(type_name: str) -> Callable[[type[Guard]], type[Guard]]:
    if type_name == END:
        raise ValueError(f"'{END}' is reserved for next and cannot be a guard type")

    def decorator(cls: type[Guard]) -> type[Guard]:
        _REGISTRY[type_name] = cls
        return cls

    return decorator


# Look up the class registered for a YAML `type`
def guard_class(type_name: str) -> type[Guard]:
    if type_name not in _REGISTRY:
        raise GuardrailConfigError(f"unknown guard type '{type_name}'")
    return _REGISTRY[type_name]


# Validate raw YAML params and build the guard
def build_guard(type_name: str, raw_params: Mapping[str, Any], deps: GuardDeps) -> Guard:
    cls = guard_class(type_name)
    try:
        params = cls.Params.model_validate({**raw_params, "type": type_name})
    except ValidationError as exc:
        raise GuardrailConfigError(f"guard '{type_name}': {exc}") from exc
    return cls(params, deps)
