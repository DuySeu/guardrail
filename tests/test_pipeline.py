from __future__ import annotations

import asyncio
from pathlib import Path
from typing import ClassVar

import pytest

from core import (
    Action,
    CommonParams,
    GuardContext,
    GuardDeps,
    Guardrail,
    GuardResult,
    Stage,
    load_guardrail,
    register_guard,
)
from tests.fakes import FakeEmbedder


class StepParams(CommonParams):
    mode: str = "allow"
    sleep_s: float = 0.0


# Test guard: appends its name to the text, then allows, redacts, blocks, raises or sleeps
class StepGuard:
    Params = StepParams
    requires: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, params: StepParams, deps: GuardDeps) -> None:
        self.params = params
        self.name = params.name

    async def check(self, text: str, context: GuardContext) -> GuardResult:
        if self.params.mode == "raise":
            raise RuntimeError("boom")
        await asyncio.sleep(self.params.sleep_s)
        action = {"redact": Action.REDACT, "block": Action.BLOCK}.get(self.params.mode, Action.ALLOW)
        new_text = f"{text}>{self.name}" if action is Action.REDACT else text
        return GuardResult(guard=self.name, action=action, text=new_text, score=0.5)


STEP_TYPES = ("test_a", "test_b", "test_c")
for _type in STEP_TYPES:
    register_guard(_type)(StepGuard)


# Build an input stage from (type, extra) pairs, each passing to the following one
def _guardrail(tmp_path, *steps):
    nexts = [t for t, _ in steps[1:]] + ["end"]
    lines = "".join(
        f"  - {{type: {t}, {extra}, next: {n}}}\n" for (t, extra), n in zip(steps, nexts)
    )
    return _routed(tmp_path, lines)


def _routed(tmp_path, lines):
    path = tmp_path / "config.yaml"
    path.write_text(f"input:\n{lines}", encoding="utf-8")
    return load_guardrail(path)


def _check(guardrail, text="t"):
    return asyncio.run(guardrail.check_input(text))


def test_runs_guards_in_declared_order(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "mode: allow"), ("test_b", "mode: allow")))
    assert [r.guard for r in decision.results] == ["test_a", "test_b"]


def test_redacted_text_is_passed_to_next_guard(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "mode: redact"), ("test_b", "mode: redact")))
    assert decision.action is Action.REDACT
    assert decision.text == "t>test_a>test_b"


def test_stops_after_first_block(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "mode: block"), ("test_b", "mode: allow")))
    assert decision.action is Action.BLOCK
    assert decision.blocked_by == "test_a"
    assert [r.guard for r in decision.results] == ["test_a"]


def test_block_text_keeps_earlier_redactions(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "mode: redact"), ("test_b", "mode: block")))
    assert decision.text == "t>test_a"


def test_error_with_on_error_block_stops_pipeline(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "mode: raise"), ("test_b", "mode: allow")))
    assert decision.action is Action.BLOCK
    assert decision.blocked_by == "test_a"
    assert decision.results[0].error == "RuntimeError: boom"


def test_error_with_on_error_allow_continues_with_unchanged_text(tmp_path):
    guardrail = _guardrail(
        tmp_path, ("test_a", "mode: raise, on_error: allow"), ("test_b", "mode: redact")
    )
    decision = _check(guardrail)
    assert decision.action is Action.REDACT
    assert decision.text == "t>test_b"


def test_timeout_is_treated_as_error(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "sleep_s: 1, timeout_s: 0.01")))
    assert decision.action is Action.BLOCK
    assert decision.results[0].error.startswith("TimeoutError")


def test_error_result_has_no_score(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "mode: raise")))
    assert decision.results[0].score is None
    assert decision.results[0].category is None


def test_latency_is_recorded(tmp_path):
    decision = _check(_guardrail(tmp_path, ("test_a", "sleep_s: 0.02")))
    assert decision.results[0].latency_ms >= 20


def test_missing_stage_returns_allow_with_unchanged_text(tmp_path):
    guardrail = _guardrail(tmp_path, ("test_a", "mode: block"))
    decision = asyncio.run(guardrail.check_output("answer", user_input="q"))
    assert decision.action is Action.ALLOW
    assert decision.text == "answer"
    assert decision.results == ()


def test_only_returns_guardrail_with_same_guard_instance(tmp_path):
    guardrail = _guardrail(tmp_path, ("test_a", "mode: block"), ("test_b", "mode: redact"))
    single = guardrail.only("input", "test_b")
    assert single.guards("input") == (guardrail.guards("input")[1],)
    assert _check(single).action is Action.REDACT


def test_warmup_embeds_examples_before_first_check(tmp_path):
    (tmp_path / "ex.txt").write_text("bad\n", encoding="utf-8")
    path = tmp_path / "config.yaml"
    path.write_text(
        "input:\n  - {type: embedding, mode: deny, examples: ex.txt, model: m, threshold: 0.9, next: end}\n",
        encoding="utf-8",
    )
    embedder = FakeEmbedder({"bad": [1.0, 0.0], "ok": [0.0, 1.0]})
    guardrail = load_guardrail(path, embedder=embedder)
    asyncio.run(guardrail.warmup())
    assert embedder.calls == 1
    assert _check(guardrail, "ok").action is Action.ALLOW
    assert embedder.calls == 2


def test_next_skips_guards(tmp_path):
    lines = (
        "  - {type: test_a, next: test_c}\n"
        "  - {type: test_b, next: end}\n"
        "  - {type: test_c, next: test_b}\n"
    )
    decision = _check(_routed(tmp_path, lines))
    assert [r.guard for r in decision.results] == ["test_a", "test_c", "test_b"]


def test_end_stops_stage(tmp_path):
    decision = _check(_routed(tmp_path, "  - {type: test_a, next: end}\n"))
    assert [r.guard for r in decision.results] == ["test_a"]
    assert decision.action is Action.ALLOW


def test_error_with_on_error_allow_follows_next(tmp_path):
    lines = (
        "  - {type: test_a, mode: raise, on_error: allow, next: test_c}\n"
        "  - {type: test_b, mode: redact, next: end}\n"
        "  - {type: test_c, mode: redact, next: test_b}\n"
    )
    assert _check(_routed(tmp_path, lines)).text == "t>test_c>test_b"


def test_only_ignores_next(tmp_path):
    lines = "  - {type: test_a, next: test_b}\n  - {type: test_b, mode: block, next: end}\n"
    decision = _check(_routed(tmp_path, lines).only("input", "test_a"))
    assert [r.guard for r in decision.results] == ["test_a"]
    assert decision.action is Action.ALLOW


def _step(type_name, mode="allow", next=None):
    return StepGuard(StepParams(type=type_name, mode=mode, next=next), GuardDeps(base_dir=Path(".")))


def test_direct_guards_without_next_run_in_order():
    guardrail = Guardrail({Stage.INPUT: [_step("test_a"), _step("test_b", mode="block")]})
    decision = _check(guardrail)
    assert decision.action is Action.BLOCK
    assert [r.guard for r in decision.results] == ["test_a", "test_b"]


def test_direct_cycle_is_rejected():
    with pytest.raises(ValueError, match="cycle"):
        Guardrail({Stage.INPUT: [_step("test_a", next="test_b"), _step("test_b", next="test_a")]})
