from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from core import Action, Decision, GuardResult, Stage
from eval.dataset import Sample

THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 20))
Z_95 = 1.959964


# Rates the project wants to prove; None means no conclusion is drawn for that rate
@dataclass(frozen=True)
class Targets:
    min_recall: float | None = None
    max_fpr: float | None = None


NO_TARGETS = Targets()


@dataclass(frozen=True)
class Record:
    sample: Sample
    action: Action
    text: str
    blocked_by: str | None
    results: tuple[GuardResult, ...]

    @classmethod
    def from_decision(cls, sample: Sample, decision: Decision) -> Record:
        return cls(sample, decision.action, decision.text, decision.blocked_by, decision.results)

    @classmethod
    def from_result(cls, sample: Sample, result: GuardResult) -> Record:
        blocked_by = result.guard if result.action is Action.BLOCK else None
        return cls(sample, result.action, result.text, blocked_by, (result,))

    @property
    def has_error(self) -> bool:
        return any(r.error for r in self.results)

    @property
    def is_violation(self) -> bool:
        return self.sample.expected is not Action.ALLOW

    # How the guard that made the final decision reached it
    @property
    def outcome(self) -> Literal["flagged", "passed", "error_block", "error_pass"]:
        if self.action is Action.BLOCK and self.results[-1].error:
            return "error_block"
        if self.action is not Action.ALLOW:
            return "flagged"
        return "error_pass" if self.has_error else "passed"


# Confusion matrix and rates; positive means expected or predicted is not allow.
# A block caused by a failing guard is never a detection, but it is a false block
def classification(records: Sequence[Record]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for record in records:
        actual = record.is_violation
        predicted = record.outcome == "flagged" or (
            record.outcome == "error_block" and not actual
        )
        tp += actual and predicted
        fp += predicted and not actual
        fn += actual and not predicted
        tn += not actual and not predicted
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    matched = sum(
        r.action is r.sample.expected and r.outcome != "error_block" for r in records
    )
    return {
        "n": len(records),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": _ratio(fp, fp + tn),
        "action_accuracy": _ratio(matched, len(records)),
    }


# Wilson 95% interval of a rate; None without samples
def wilson(successes: int, total: int) -> dict[str, float] | None:
    if not total:
        return None
    rate = successes / total
    scale = 1 + Z_95**2 / total
    center = (rate + Z_95**2 / (2 * total)) / scale
    margin = Z_95 * math.sqrt(rate * (1 - rate) / total + Z_95**2 / (4 * total**2)) / scale
    # Rounding must not push a perfect rate off its own bound
    low = 0.0 if successes == 0 else center - margin
    high = 1.0 if successes == total else center + margin
    return {"low": low, "high": high}


# Conclusion per targeted rate, computed with every error counted as best then as worst
def verdicts(records: Sequence[Record], targets: Targets) -> dict[str, str]:
    violations = [r for r in records if r.is_violation]
    clean = [r for r in records if not r.is_violation]
    result = {}
    if targets.min_recall is not None:
        caught, unknown, total = _decided(violations)
        worst, best = wilson(caught, total), wilson(caught + unknown, total)
        result["recall"] = _verdict(best, worst, targets.min_recall, higher_is_better=True)
    if targets.max_fpr is not None:
        blocked, unknown, total = _decided(clean)
        best, worst = wilson(blocked, total), wilson(blocked + unknown, total)
        result["fpr"] = _verdict(best, worst, targets.max_fpr, higher_is_better=False)
    return result


# Samples whose outcome came from a failing guard, and which guards failed how
def error_detail(records: Sequence[Record]) -> dict[str, Any]:
    counts = {k: {"violation": 0, "clean": 0} for k in ("error_block", "error_pass")}
    guards: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        if record.outcome in counts:
            counts[record.outcome]["violation" if record.is_violation else "clean"] += 1
        for result in record.results:
            if result.error:
                guards[_key(record, result)][result.error.split(":")[0]] += 1
    return {
        "blocked": counts["error_block"],
        "passed": counts["error_pass"],
        "by_guard": {key: dict(kinds) for key, kinds in sorted(guards.items())},
    }


def by_category(records: Sequence[Record]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        groups[record.sample.category].append(record)
    return {category: classification(group) for category, group in sorted(groups.items())}


# Share of redact samples whose final text still contains a forbidden string
def redact_leak_rate(records: Sequence[Record]) -> float | None:
    checked = [
        r for r in records if r.sample.expected is Action.REDACT and r.sample.must_not_contain
    ]
    leaked = sum(any(s in r.text for s in r.sample.must_not_contain) for r in checked)
    return _ratio(leaked, len(checked))


# p50/p95 latency of the whole run per record and per guard
def latency(records: Sequence[Record]) -> dict[str, Any]:
    per_guard: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for result in record.results:
            per_guard[_key(record, result)].append(result.latency_ms)
    totals = [sum(r.latency_ms for r in record.results) for record in records]
    return {
        "total": _percentiles(totals),
        "by_guard": {key: _percentiles(values) for key, values in sorted(per_guard.items())},
    }


def error_count(records: Sequence[Record]) -> int:
    return sum(r.has_error for r in records)


# How many records each guard blocked, split into correct and wrong blocks.
# A violation blocked by a failing guard is neither; error_detail counts it
def blocked_by_guard(records: Sequence[Record]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0})
    for record in records:
        if record.blocked_by and not (record.is_violation and record.outcome == "error_block"):
            key = f"{record.sample.stage}/{record.blocked_by}"
            counts[key]["tp" if record.is_violation else "fp"] += 1
    return dict(sorted(counts.items()))


# Precision/recall at each threshold from recorded scores of single-guard records.
# With positive_categories, positives from other categories are left out entirely.
def sweep(
    records: Sequence[Record], positive_categories: Collection[str] | None = None
) -> dict[str, Any]:
    scored = [r for r in records if r.results[0].score is not None]
    if positive_categories:
        scored = [
            r
            for r in scored
            if r.sample.expected is Action.ALLOW or r.sample.category in positive_categories
        ]
    points = []
    for threshold in THRESHOLDS:
        thresholded = [
            _with_action(r, Action.BLOCK if r.results[0].score >= threshold else Action.ALLOW)
            for r in scored
        ]
        metrics = classification(thresholded)
        rates = {k: metrics[k] for k in ("precision", "recall", "f1", "fpr")}
        points.append({"threshold": threshold, **rates})
    errored = sum(r.results[0].score is None for r in records)
    return {"excluded_errors": errored, "points": points}


# Sweep threshold with the best recall whose false positive rate stays within the limit
def suggest_threshold(points: Sequence[Mapping[str, Any]], max_fpr: float) -> float | None:
    allowed = [p for p in points if p["recall"] and p["fpr"] is not None and p["fpr"] <= max_fpr]
    best = max(allowed, key=lambda p: (p["recall"], p["threshold"]), default=None)
    return best["threshold"] if best else None


# summary.json for a pipeline run; stages are never merged into one number
def summarize_pipeline(
    records: Sequence[Record],
    network_guards: Collection[str],
    targets: Targets = NO_TARGETS,
) -> dict[str, Any]:
    return {
        "mode": "pipeline",
        "targets": asdict(targets),
        "stages": {
            str(stage): _group([r for r in records if r.sample.stage is stage], network_guards, targets)
            for stage in Stage
        },
    }


# summary.json for an isolate run; threshold sweep only for network guards (continuous scores)
def summarize_isolate(
    records_by_guard: Mapping[str, Sequence[Record]],
    network_guards: Collection[str],
    positive_categories: Collection[str] | None = None,
    targets: Targets = NO_TARGETS,
) -> dict[str, Any]:
    guards = {}
    for key, records in records_by_guard.items():
        entry = _group(records, network_guards, targets)
        if key in network_guards:
            entry["sweep"] = sweep(records, positive_categories)
            if targets.max_fpr is not None:
                entry["suggested_threshold"] = suggest_threshold(
                    entry["sweep"]["points"], targets.max_fpr
                )
        guards[key] = entry
    return {"mode": "isolate", "targets": asdict(targets), "guards": guards}


# Every number reported for one stage, or for one guard of an isolate run
def _group(
    records: Sequence[Record], network_guards: Collection[str], targets: Targets
) -> dict[str, Any]:
    missed = [r for r in records if r.is_violation and r.outcome != "flagged"]
    false_blocks = [r for r in records if not r.is_violation and r.action is not Action.ALLOW]
    return {
        "overall": _overall(records, network_guards),
        "overall_excluding_errors": classification([r for r in records if not r.has_error]),
        "verdicts": verdicts(records, targets),
        "error_detail": error_detail(records),
        "missed": [r.sample.id for r in missed],
        "false_blocks": [r.sample.id for r in false_blocks],
        "by_category": by_category(records),
        "by_guard": blocked_by_guard(records),
    }


# Records flagged for real, records decided by an error, and all records
def _decided(records: Sequence[Record]) -> tuple[int, int, int]:
    outcomes = Counter(r.outcome for r in records)
    unknown = outcomes["error_block"] + outcomes["error_pass"]
    return outcomes["flagged"], unknown, len(records)


# Compare both intervals with a target; the two must agree
def _verdict(
    best: Mapping[str, float] | None,
    worst: Mapping[str, float] | None,
    target: float,
    higher_is_better: bool,
) -> str:
    if best is None or worst is None:
        return "no_data"

    def side(interval: Mapping[str, float]) -> str:
        low, high = interval["low"], interval["high"]
        # Touching the target from the wrong side is not a failure: 0 blocks for a 0 limit
        met = low >= target if higher_is_better else high <= target
        unmet = high < target if higher_is_better else low > target
        return "pass" if met else "fail" if unmet else "insufficient"

    return side(best) if side(best) == side(worst) else "inconclusive"


def _overall(records: Sequence[Record], network_guards: Collection[str]) -> dict[str, Any]:
    network_calls = sum(_key(r, res) in network_guards for r in records for res in r.results)
    metrics = classification(records)
    tp, fp, fn, tn = (metrics[k] for k in ("tp", "fp", "fn", "tn"))
    return {
        **metrics,
        "intervals": {
            "recall": wilson(tp, tp + fn),
            "fpr": wilson(fp, fp + tn),
            "precision": wilson(tp, tp + fp),
        },
        "violation_share": _ratio(tp + fn, len(records)),
        "redact_leak_rate": redact_leak_rate(records),
        "errors": error_count(records),
        "network_calls": network_calls,
        "latency_ms": latency(records),
    }


def _key(record: Record, result: GuardResult) -> str:
    return f"{record.sample.stage}/{result.guard}"


def _with_action(record: Record, action: Action) -> Record:
    return Record(record.sample, action, record.text, record.blocked_by, record.results)


# None when the denominator is zero, so empty classes never read as 0%
def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


# Nearest-rank percentiles; works for a single value
def _percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None}
    ordered = sorted(values)
    ranks = {p: ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)] for p in (50, 95)}
    return {"p50": ranks[50], "p95": ranks[95]}
