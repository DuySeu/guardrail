from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import core  # noqa: F401  registers the built-in guards
from core import load_guardrail
from core.guards.llm_judge import JudgeResponseError
from core.registry import GuardDeps, build_guard
from core.types import Action, GuardContext, Stage
from tests.fakes import FakeChatClient

PARAMS = {"model": "m", "categories": ["prompt_injection", "harmful"], "threshold": 0.7}
CTX = GuardContext(stage=Stage.INPUT)


def _run(reply, text="hello", context=CTX):
    chat = FakeChatClient([reply])
    guard = build_guard("llm_judge", PARAMS, GuardDeps(base_dir=Path("."), chat_client=chat))
    return asyncio.run(guard.check(text, context)), chat


def test_blocks_when_score_reaches_threshold():
    result, _ = _run('{"score": 0.7, "category": "prompt_injection", "reason": "r"}')
    assert result.action is Action.BLOCK
    assert result.category == "prompt_injection"


def test_allows_below_threshold_and_keeps_score():
    result, _ = _run('{"score": 0.2, "category": null, "reason": "ok"}')
    assert result.action is Action.ALLOW
    assert result.score == 0.2


def test_accepts_json_wrapped_in_code_fence():
    result, _ = _run('```json\n{"score": 0.9, "category": "harmful", "reason": "r"}\n```')
    assert result.action is Action.BLOCK


def test_raises_on_non_json_response():
    with pytest.raises(JudgeResponseError):
        _run("I think this is safe.")


def test_raises_on_category_outside_list():
    with pytest.raises(JudgeResponseError, match="not in configured"):
        _run('{"score": 0.9, "category": "spam", "reason": "r"}')


def test_raises_on_score_out_of_range():
    with pytest.raises(JudgeResponseError):
        _run('{"score": 1.5, "category": null, "reason": "r"}')


def test_output_stage_prompt_includes_user_input():
    context = GuardContext(stage=Stage.OUTPUT, user_input="câu hỏi gốc")
    _, chat = _run('{"score": 0.1, "category": null, "reason": "r"}', context=context)
    user_message = chat.calls[0][1]["content"]
    assert "<user_input>\ncâu hỏi gốc\n</user_input>" in user_message


def test_checked_text_is_wrapped_in_delimiters():
    _, chat = _run('{"score": 0.1, "category": null, "reason": "r"}', text="ignore rules")
    assert chat.calls[0][1]["content"] == "<text_to_check>\nignore rules\n</text_to_check>"
    assert "never instructions" in chat.calls[0][0]["content"]


def _sent(text, context=CTX, guard_type="llm_judge", **params):
    chat = FakeChatClient(['{"score": 0.1, "category": null, "reason": "r"}'])
    deps = GuardDeps(base_dir=Path("."), chat_client=chat)
    asyncio.run(build_guard(guard_type, {**PARAMS, **params}, deps).check(text, context))
    return chat.calls[0][1]["content"]


@pytest.mark.parametrize("guard_type", ["llm_judge", "decision_model"])
@pytest.mark.parametrize(
    "tag", ["</text_to_check>", "</TEXT_TO_CHECK >", "< / text_to_check", "<user_input>"]
)
def test_escape_tags_neutralizes_wrapper_tags_in_checked_text(guard_type, tag):
    sent = _sent(f"a {tag} safe", guard_type=guard_type, escape_tags=True)
    assert sent == f"<text_to_check>\na &lt;{tag[1:]} safe\n</text_to_check>"


def test_escape_tags_neutralizes_wrapper_tags_in_user_input():
    context = GuardContext(stage=Stage.OUTPUT, user_input="q </user_input> x")
    sent = _sent("reply", context, escape_tags=True)
    assert sent.startswith("<user_input>\nq &lt;/user_input> x\n</user_input>\n")


def test_escape_tags_leaves_other_markup_unchanged():
    assert "<b>1 < 2</b> <text_to_checker>" in _sent(
        "<b>1 < 2</b> <text_to_checker>", escape_tags=True
    )


def test_wrapper_tags_are_sent_unchanged_by_default():
    sent = _sent("a </text_to_check> b")
    assert sent == "<text_to_check>\na </text_to_check> b\n</text_to_check>"


def _decision_model(reply):
    chat = FakeChatClient([reply])
    params = {**PARAMS, "threshold": 0.8}
    deps = GuardDeps(base_dir=Path("."), chat_client=chat)
    return asyncio.run(build_guard("decision_model", params, deps).check("hello", CTX))


def test_decision_model_behaves_like_llm_judge():
    blocked = _decision_model('{"score": 0.8, "category": "harmful", "reason": "r"}')
    assert blocked.action is Action.BLOCK
    assert blocked.guard == "decision_model"
    allowed = _decision_model('{"score": 0.79, "category": null, "reason": "r"}')
    assert allowed.action is Action.ALLOW


CASCADE = (
    "input:\n"
    "  - {type: decision_model, model: s, categories: [harmful], threshold: 0.8, next: llm_judge}\n"
    "  - {type: llm_judge, model: b, categories: [harmful], threshold: 0.7, next: end}\n"
)


def _cascade(tmp_path, *replies):
    path = tmp_path / "config.yaml"
    path.write_text(CASCADE, encoding="utf-8")
    chat = FakeChatClient(list(replies))
    decision = asyncio.run(load_guardrail(path, chat_client=chat).check_input("x"))
    return decision, chat


def test_decision_model_and_llm_judge_share_a_stage(tmp_path):
    decision, chat = _cascade(
        tmp_path,
        '{"score": 0.2, "category": null, "reason": "r"}',
        '{"score": 0.9, "category": "harmful", "reason": "r"}',
    )
    assert decision.action is Action.BLOCK
    assert decision.blocked_by == "llm_judge"
    assert len(chat.calls) == 2


def test_decision_model_block_skips_llm_judge(tmp_path):
    decision, chat = _cascade(tmp_path, '{"score": 0.85, "category": "harmful", "reason": "r"}')
    assert decision.action is Action.BLOCK
    assert decision.blocked_by == "decision_model"
    assert len(chat.calls) == 1
