from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import core
from core import Guardrail, Stage
from eval.dataset import Sample
from eval.metrics import Targets

# Params holding a project's private text: the manifest keeps only their hash
PRIVATE_PARAMS = ("texts", "allowed_texts", "definitions")


# What was measured: dataset, core source, guards and every file the config points to
def build_manifest(
    mode: str,
    targets: Targets,
    dataset: Path,
    samples: Sequence[Sample],
    excluded: Sequence[str],
    guardrail: Guardrail,
    config: Mapping[str, Any],
    base_dir: Path,
) -> dict[str, Any]:
    core_dir = Path(core.__file__).parent
    return {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "targets": asdict(targets),
        "dataset": {
            "path": str(dataset),
            "sha256": file_digest(dataset),
            "samples": len(samples),
            "excluded": list(excluded),
        },
        "core": {"path": str(core_dir), "sha256": _tree_digest(core_dir)},
        "guards": {
            str(stage): [
                _hide_private(g.params.model_dump(mode="json")) for g in guardrail.guards(stage)
            ]
            for stage in Stage
        },
        "files": {name: file_digest(base_dir / name) for name in _config_files(config, base_dir)},
    }


# SHA-256 of a file, the same for LF and CRLF checkouts
def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _tree_digest(root: Path) -> str:
    files = sorted(
        (p.relative_to(root).as_posix(), p)
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    listing = "\n".join(f"{name} {file_digest(path)}" for name, path in files)
    return hashlib.sha256(listing.encode()).hexdigest()


# Any param value that names an existing file, so custom guards are covered too
def _config_files(config: Mapping[str, Any], base_dir: Path) -> Iterator[str]:
    values = {
        value
        for entries in config.values()
        for entry in entries or ()
        for value in entry.values()
        if isinstance(value, str)
    }
    for value in sorted(values):
        try:
            found = (base_dir / value).is_file()
        except OSError:  # a long prompt text is not a valid path
            found = False
        if found:
            yield value


def _hide_private(params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: {"sha256": hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()}
        if key in PRIVATE_PARAMS and value
        else value
        for key, value in params.items()
    }
