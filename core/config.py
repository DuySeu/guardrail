from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .registry import END
from .types import GuardrailConfigError, Stage


# Read a YAML config file into its raw mapping
def read_config(path: Path) -> Any:
    if not path.is_file():
        raise GuardrailConfigError(f"config not found: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise GuardrailConfigError(f"invalid YAML in {path}: {exc}") from exc


# Turn a raw config into {stage: [raw guard params]}, refusing any invalid guard route
def parse_config(raw: Any) -> dict[Stage, list[dict[str, Any]]]:
    if not isinstance(raw, Mapping):
        raise GuardrailConfigError("config top level must be a mapping")

    unknown = set(raw) - {s.value for s in Stage}
    if unknown:
        raise GuardrailConfigError(f"unknown top-level keys: {sorted(unknown)}")

    stages: dict[Stage, list[dict[str, Any]]] = {}
    errors: list[str] = []
    for stage in Stage:
        entries = raw.get(stage.value) or []
        if not isinstance(entries, list):
            raise GuardrailConfigError(f"'{stage}' must be a list of guards")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance(entry.get("type"), str):
                raise GuardrailConfigError(f"{stage}[{index}] must be a mapping with a 'type'")
        errors += _route_errors(stage, entries)
        stages[stage] = entries

    # Report every routing problem at once, before any guard or client is built
    if errors:
        raise GuardrailConfigError("invalid guard routing:\n- " + "\n- ".join(errors))
    return stages


# Check one stage's route: unique types, a valid next on each, no cycle, all reachable
def _route_errors(stage: Stage, entries: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    by_type: dict[str, dict[str, Any]] = {}
    for entry in entries:
        guard = entry["type"]
        if "name" in entry:
            errors.append(f"{stage}/{guard}: 'name' is not supported, guards are identified by type")
        if guard in by_type:
            errors.append(f"{stage}/{guard}: duplicate guard type")
        by_type.setdefault(guard, entry)

    for guard, entry in by_type.items():
        target = entry.get("next")
        if target is None:
            errors.append(f"{stage}/{guard}: missing 'next'")
        elif not isinstance(target, str):
            errors.append(f"{stage}/{guard}: next must be a guard type or '{END}'")
        elif target != END and target not in by_type:
            errors.append(f"{stage}/{guard}: next '{target}' is not a guard in this stage")
    # A broken next already explains why later guards are unreachable
    if not entries or errors:
        return errors

    # Each guard has one successor, so the route from the first guard is a single chain
    order: list[str] = []
    current = entries[0]["type"]
    while current != END and current in by_type:
        if current in order:
            loop = [*order[order.index(current) :], current]
            errors.append(f"{stage}/{order[-1]}: cycle {' -> '.join(loop)}")
            return errors
        order.append(current)
        current = by_type[current].get("next")
    errors += [f"{stage}/{g}: unreachable from the first guard" for g in by_type if g not in order]
    return errors
