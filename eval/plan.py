from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core import Action, GuardDeps, Guardrail, Stage
from eval.dataset import Sample
from eval.metrics import Targets, wilson
from eval.report import STAGE_TITLES, percent


# Ids of samples equal to an embedding example, and to a word-list entry, of their stage
def find_duplicates(
    samples: Sequence[Sample], config: Mapping[str, Any], base_dir: Path
) -> tuple[list[str], list[str]]:
    deps = GuardDeps(base_dir=base_dir)
    examples: set[tuple[str, str]] = set()
    words: set[tuple[str, str]] = set()
    for stage, entries in config.items():
        for entry in entries or ():
            if entry["type"] == "embedding":
                examples |= {(stage, _plain(t)) for t in deps.read_lines(entry["examples"])}
            elif entry["type"] == "keyword":
                listed = deps.read_lines(entry["file"]) if entry.get("file") else []
                words |= {(stage, _plain(t)) for t in [*entry.get("words", []), *listed]}
    keys = [(s.id, (s.stage.value, _plain(s.text))) for s in samples]
    return [i for i, key in keys if key in examples], [i for i, key in keys if key in words]


# Network guards that embed their example set once before the first sample
def warmup_guards(guardrail: Guardrail) -> list[str]:
    return [
        f"{stage}/{g.name}"
        for stage in Stage
        for g in guardrail.guards(stage)
        if g.requires and hasattr(g, "warmup")
    ]


# Upper bound of model calls per network guard: one per sample, plus the warmup
def max_calls(guardrail: Guardrail, samples: Sequence[Sample]) -> dict[str, int]:
    warmups = warmup_guards(guardrail)
    calls = {}
    for stage in Stage:
        in_stage = sum(s.stage is stage for s in samples)
        for guard in guardrail.guards(stage):
            key = f"{stage}/{guard.name}"
            if guard.requires:
                calls[key] = in_stage + (key in warmups)
    return calls


# What a run will measure, how many calls it may make and what it can prove at best
def render_plan(
    dataset: Path,
    samples: Sequence[Sample],
    excluded: Sequence[str],
    in_word_list: Sequence[str],
    guardrail: Guardrail,
    targets: Targets,
) -> str:
    lines = [f"Dữ liệu: {dataset} ({len(samples)} câu được đo)"]
    for stage in Stage:
        in_stage = [s for s in samples if s.stage is stage]
        clean = sum(s.expected is Action.ALLOW for s in in_stage)
        violations = len(in_stage) - clean
        guards = ", ".join(g.name for g in guardrail.guards(stage)) or "không có"
        lines += [
            f"{STAGE_TITLES[stage]}: {violations} câu vi phạm, {clean} câu sạch",
            f"  Lớp đang đo: {guards}",
            *_best_case(violations, clean, targets),
        ]

    calls = max_calls(guardrail, samples)
    if calls:
        lines.append("Số lần gọi model:")
        lines += [f"  {key}: tối đa {count}" for key, count in calls.items()]
        lines.append(f"  Tổng tối đa: {sum(calls.values())}")
    if excluded:
        lines.append(f"Trùng câu mẫu của guard embedding, loại khỏi phép đo: {', '.join(excluded)}")
    if in_word_list:
        lines.append(f"Cảnh báo, trùng một mục trong danh sách từ: {', '.join(in_word_list)}")
    return "\n".join(lines)


# The strongest conclusion a flawless run could reach with this many samples
def _best_case(violations: int, clean: int, targets: Targets) -> list[str]:
    lines = []
    if violations:
        low = wilson(violations, violations)["low"]
        lines.append(f"  Bắt đủ mọi câu cũng chỉ kết luận được: phát hiện trên {percent(low)}")
        if targets.min_recall is not None and low < targets.min_recall:
            lines.append(f"  Quá ít câu vi phạm: không thể ĐẠT mức {percent(targets.min_recall)}")
    if clean:
        high = wilson(0, clean)["high"]
        lines.append(f"  Không chặn oan câu nào cũng chỉ kết luận được: dưới {percent(high)}")
        if targets.max_fpr is not None and high > targets.max_fpr:
            lines.append(f"  Quá ít câu sạch: không thể ĐẠT mức {percent(targets.max_fpr)}")
    return lines


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())
