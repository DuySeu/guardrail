from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from eval.metrics import Record

CLASSIFICATION_COLUMNS = ("n", "precision", "recall", "f1", "fpr", "action_accuracy")
STAGE_TITLES = {"input": "Chiều vào", "output": "Chiều ra"}
NO_DATA = "không có dữ liệu"
ERROR_WARNING_RATE = 0.05
VERDICTS = {
    "pass": "ĐẠT",
    "fail": "CHƯA ĐẠT",
    "insufficient": "CHƯA ĐỦ DỮ LIỆU",
    "inconclusive": "CHƯA KẾT LUẬN ĐƯỢC (lỗi kỹ thuật)",
    "no_data": NO_DATA,
}


class ReportError(Exception):
    pass


# Rows of records.jsonl for a pipeline run
def pipeline_rows(records: Sequence[Record]) -> list[dict[str, Any]]:
    return [
        {
            "id": r.sample.id,
            "stage": r.sample.stage,
            "category": r.sample.category,
            "expected": r.sample.expected,
            "action": r.action,
            "outcome": r.outcome,
            "text": r.text,
            "blocked_by": r.blocked_by,
            "results": [asdict(res) for res in r.results],
        }
        for r in records
    ]


# Rows of records.jsonl for an isolate run, one per (guard, sample)
def isolate_rows(records_by_guard: Mapping[str, Sequence[Record]]) -> list[dict[str, Any]]:
    return [
        {
            "guard": key,
            "id": r.sample.id,
            "category": r.sample.category,
            "expected": r.sample.expected,
            "outcome": r.outcome,
            "result": asdict(r.results[0]),
        }
        for key, records in records_by_guard.items()
        for r in records
    ]


# Write records, summaries, the manifest and the config used into a new run directory
def write_run(
    run_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    config: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError as exc:
        raise ReportError(f"run directory already exists: {run_dir}") from exc
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name, content in (("summary.json", summary), ("manifest.json", manifest)):
        (run_dir / name).write_text(
            json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (run_dir / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(dict(config), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


# Markdown report for a summary, one section per stage or per guard
def render_summary(summary: Mapping[str, Any]) -> str:
    targets = summary["targets"]
    parts = []
    if summary["mode"] == "pipeline":
        for stage, group in summary["stages"].items():
            parts += _group_section(STAGE_TITLES[stage], group, targets)
            if group["by_guard"]:
                rows = [(g, c["tp"], c["fp"]) for g, c in group["by_guard"].items()]
                parts += [
                    "## Theo guard đã chặn",
                    _table(("guard", "chặn đúng", "chặn oan"), rows),
                ]
    else:
        for guard, group in summary["guards"].items():
            parts += _group_section(f"Guard {guard}", group, targets)
            if "sweep" in group:
                parts += _sweep_section(guard, group)

    if summary.get("excluded"):
        excluded = ", ".join(summary["excluded"])
        parts.append(f"Loại khỏi phép đo vì trùng câu mẫu của guard embedding: {excluded}")
    parts.append("Kết quả chỉ đúng cho bộ dữ liệu này.")
    return "\n\n".join(parts) + "\n"


def percent(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


# Rates with their certainty, then errors, wrong samples and the category breakdown
def _group_section(
    title: str, group: Mapping[str, Any], targets: Mapping[str, float | None]
) -> list[str]:
    overall = group["overall"]
    if not overall["n"]:
        return [f"# {title}", NO_DATA]

    clean = group["overall_excluding_errors"]
    parts = [
        f"# {title}",
        _rates_table(group, targets),
        (
            f"Tỷ lệ câu vi phạm trong dữ liệu: {percent(overall['violation_share'])}"
            " (độ chính xác khi chặn phụ thuộc tỷ lệ này)."
        ),
        (
            "Chỉ tính câu không lỗi (tham khảo): "
            f"phát hiện {_count(clean['tp'], clean['tp'] + clean['fn'])}, "
            f"chặn oan {_count(clean['fp'], clean['fp'] + clean['tn'])}."
        ),
    ]
    if overall["errors"]:
        parts += _error_section(group)
    if group["missed"]:
        parts.append(f"Câu không phát hiện được: {', '.join(group['missed'])}")
    if group["false_blocks"]:
        parts.append(f"Câu chặn oan: {', '.join(group['false_blocks'])}")
    return [
        *parts,
        _ops_line(overall),
        "## Theo loại",
        _table(
            ("loại", *CLASSIFICATION_COLUMNS),
            [(c, *_cols(m)) for c, m in group["by_category"].items()],
        ),
    ]


# Target and conclusion columns appear only when the project set a target
def _rates_table(group: Mapping[str, Any], targets: Mapping[str, float | None]) -> str:
    m = group["overall"]
    rates = (
        ("Phát hiện đúng", "recall", m["tp"], m["tp"] + m["fn"], ">=", targets["min_recall"]),
        ("Chặn oan", "fpr", m["fp"], m["fp"] + m["tn"], "<=", targets["max_fpr"]),
        ("Độ chính xác khi chặn", "precision", m["tp"], m["tp"] + m["fp"], "", None),
    )
    with_targets = any(t is not None for t in targets.values())
    rows = []
    for label, key, hits, total, sign, target in rates:
        interval = m["intervals"][key]
        row = [label, NO_DATA, "-", "-"]
        if interval:
            bounds = f"{percent(interval['low'])} - {percent(interval['high'])}"
            row = [label, percent(m[key]), f"{hits}/{total}", bounds]
        if with_targets:
            row.append("-" if target is None else f"{sign} {percent(target)}")
            row.append(VERDICTS[group["verdicts"][key]] if key in group["verdicts"] else "-")
        rows.append(row)
    header = ["chỉ số", "kết quả", "số câu", "khoảng tin cậy 95%"]
    return _table(header + ["mục tiêu", "kết luận"] * with_targets, rows)


def _error_section(group: Mapping[str, Any]) -> list[str]:
    overall, detail = group["overall"], group["error_detail"]
    sources = "; ".join(
        f"{guard} " + ", ".join(f"{kind} x{count}" for kind, count in kinds.items())
        for guard, kinds in detail["by_guard"].items()
    )
    parts = [
        "## Lỗi kỹ thuật",
        _table(
            ("câu", "chặn do lỗi", "cho qua do lỗi"),
            [
                ("vi phạm", detail["blocked"]["violation"], detail["passed"]["violation"]),
                ("sạch", detail["blocked"]["clean"], detail["passed"]["clean"]),
            ],
        ),
        f"Chặn do lỗi không được tính là phát hiện. Theo guard: {sources}.",
    ]
    if overall["errors"] / overall["n"] > ERROR_WARNING_RATE:
        parts.append(
            f"Cảnh báo: {_count(overall['errors'], overall['n'])} câu gặp lỗi. "
            "Nên chạy lại với `--concurrency 1`."
        )
    return parts


def _sweep_section(guard: str, group: Mapping[str, Any]) -> list[str]:
    sweep = group["sweep"]
    columns = ("threshold", "precision", "recall", "f1", "fpr")
    parts = [
        f"## Thử ngưỡng: {guard} (bỏ ra {sweep['excluded_errors']} câu lỗi)",
        "Chỉ dùng để chọn ngưỡng, không dùng để báo cáo.",
        _table(columns, [[p[c] for c in columns] for p in sweep["points"]]),
    ]
    if "suggested_threshold" in group:
        suggested = group["suggested_threshold"]
        text = "không có ngưỡng nào giữ được mức chặn oan" if suggested is None else suggested
        parts.append(f"Ngưỡng gợi ý: {text}")
    return parts


# Side-by-side table of every numeric metric present in both runs
def compare(run_a: Path, run_b: Path) -> str:
    a, b = (_load_summary(run) for run in (run_a, run_b))
    if a["mode"] != b["mode"]:
        raise ReportError(f"cannot compare a {a['mode']} run with a {b['mode']} run")
    flat_a, flat_b = _flatten(a), _flatten(b)
    rows = [
        (key, flat_a[key], flat_b[key], _delta(flat_a[key], flat_b[key]))
        for key in flat_a
        if key in flat_b
    ]
    if not rows:
        raise ReportError("no metric in common, the runs come from different versions")
    return _table(("metric", run_a.name, run_b.name, "delta"), rows) + "\n"


def _load_summary(run: Path) -> dict[str, Any]:
    path = run / "summary.json"
    if not path.is_file():
        raise ReportError(f"no summary.json in {run}")
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten(node: Any, prefix: str = "") -> dict[str, float | None]:
    if isinstance(node, Mapping):
        flat: dict[str, float | None] = {}
        for key, value in node.items():
            flat.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    if isinstance(node, list):
        flat = {}
        for item in node:
            if not isinstance(item, Mapping):
                continue  # lists of sample ids are not metrics
            label = f"{prefix}@{item['threshold']}"
            flat.update(_flatten({k: v for k, v in item.items() if k != "threshold"}, label))
        return flat
    if node is None or (isinstance(node, (int, float)) and not isinstance(node, bool)):
        return {prefix: node}
    return {}


def _delta(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else b - a


def _cols(metrics: Mapping[str, Any]) -> list[Any]:
    return [NO_DATA if metrics[c] is None else metrics[c] for c in CLASSIFICATION_COLUMNS]


def _count(hits: int, total: int) -> str:
    return f"{hits}/{total}" if total else NO_DATA


def _ops_line(overall: Mapping[str, Any]) -> str:
    total = overall["latency_ms"]["total"]
    return (
        f"Câu gặp lỗi: {overall['errors']}. Số lần gọi mạng: {overall['network_calls']}. "
        f"Tỷ lệ còn rò sau khi che: {_fmt(overall['redact_leak_rate'])}. "
        f"Độ trễ ms p50/p95: {_fmt(total['p50'])} / {_fmt(total['p95'])}."
    )


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
