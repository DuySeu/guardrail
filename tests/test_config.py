from __future__ import annotations

import asyncio

import pytest

from core import Action, GuardrailConfigError, build_guardrail, load_guardrail
from tests.fakes import FakeChatClient, FakeEmbedder

JUDGE = "  - {type: llm_judge, model: m, categories: [x], threshold: 0.5, next: end}\n"
JUDGE_THEN_EMBEDDING = (
    "  - {type: llm_judge, model: m, categories: [x], threshold: 0.5, next: embedding}\n"
    "  - {type: embedding, mode: deny, examples: ex.txt, model: m, threshold: 0.5, next: end}\n"
)


def _write(tmp_path, body):
    path = tmp_path / "config.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def _route_error(tmp_path, body):
    with pytest.raises(GuardrailConfigError) as exc:
        load_guardrail(_write(tmp_path, body))
    return str(exc.value)


def test_rejects_unknown_top_level_key(tmp_path):
    with pytest.raises(GuardrailConfigError, match="unknown top-level"):
        load_guardrail(_write(tmp_path, "inputs: []\n"))


def test_rejects_unregistered_type(tmp_path):
    with pytest.raises(GuardrailConfigError, match="unknown guard type"):
        load_guardrail(_write(tmp_path, "input:\n  - {type: nope, next: end}\n"))


def test_rejects_entry_without_type(tmp_path):
    with pytest.raises(GuardrailConfigError, match="'type'"):
        load_guardrail(_write(tmp_path, "input:\n  - {limit: 3}\n"))


def test_rejects_duplicate_types_in_stage(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3, next: max_length}\n"
        "  - {type: max_length, limit: 5, next: end}\n"
    )
    assert "input/max_length: duplicate guard type" in _route_error(tmp_path, body)


def test_allows_same_type_in_different_stages(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3, next: end}\n"
        "output:\n  - {type: max_length, limit: 3, next: end}\n"
    )
    load_guardrail(_write(tmp_path, body))


def test_rejects_missing_referenced_file(tmp_path):
    with pytest.raises(GuardrailConfigError, match="file not found"):
        load_guardrail(_write(tmp_path, "input:\n  - {type: keyword, file: nope.txt, next: end}\n"))


def test_rejects_missing_api_key_when_client_not_passed(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(GuardrailConfigError, match="OPENROUTER_API_KEY"):
        load_guardrail(_write(tmp_path, f"input:\n{JUDGE}"))


def test_rejects_missing_api_key_when_only_other_client_passed(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / "ex.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(GuardrailConfigError, match="OPENROUTER_API_KEY"):
        load_guardrail(
            _write(tmp_path, f"input:\n{JUDGE_THEN_EMBEDDING}"), chat_client=FakeChatClient([])
        )


def test_accepts_missing_api_key_when_needed_clients_are_passed(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    load_guardrail(_write(tmp_path, f"input:\n{JUDGE}"), chat_client=FakeChatClient([]))


def test_rule_only_config_needs_no_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    load_guardrail(_write(tmp_path, "input:\n  - {type: max_length, limit: 3, next: end}\n"))


def test_resolves_paths_relative_to_yaml_file(tmp_path):
    sub = tmp_path / "conf"
    sub.mkdir()
    (sub / "deny.txt").write_text("cấm\n", encoding="utf-8")
    body = "input:\n  - {type: keyword, file: deny.txt, next: end}\n"
    guardrail = load_guardrail(_write(sub, body))
    decision = asyncio.run(guardrail.check_input("từ cấm"))
    assert decision.action is Action.BLOCK


def test_empty_config_allows_everything(tmp_path):
    guardrail = load_guardrail(_write(tmp_path, ""), embedder=FakeEmbedder({}))
    assert asyncio.run(guardrail.check_input("x")).action is Action.ALLOW


def test_rejects_missing_next(tmp_path):
    body = "input:\n  - {type: max_length, limit: 3}\n"
    assert "input/max_length: missing 'next'" in _route_error(tmp_path, body)


def test_broken_next_is_not_also_reported_as_unreachable(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3}\n"
        "  - {type: keyword, words: [x], next: end}\n"
    )
    assert "unreachable" not in _route_error(tmp_path, body)


def test_rejects_unknown_next(tmp_path):
    body = "input:\n  - {type: max_length, limit: 3, next: regex}\n"
    assert "next 'regex' is not a guard in this stage" in _route_error(tmp_path, body)


def test_rejects_next_to_other_stage(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3, next: regex}\n"
        "output:\n  - {type: regex, presets: [email], next: end}\n"
    )
    assert "input/max_length: next 'regex'" in _route_error(tmp_path, body)


def test_rejects_self_cycle(tmp_path):
    body = "input:\n  - {type: max_length, limit: 3, next: max_length}\n"
    assert "cycle max_length -> max_length" in _route_error(tmp_path, body)


def test_rejects_two_step_cycle(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3, next: keyword}\n"
        "  - {type: keyword, words: [x], next: max_length}\n"
    )
    assert "cycle max_length -> keyword -> max_length" in _route_error(tmp_path, body)


def test_rejects_unreachable_after_end(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3, next: end}\n"
        "  - {type: keyword, words: [x], next: end}\n"
    )
    assert "input/keyword: unreachable" in _route_error(tmp_path, body)


def test_rejects_name_field(tmp_path):
    body = "input:\n  - {type: max_length, name: a, limit: 3, next: end}\n"
    assert "'name' is not supported" in _route_error(tmp_path, body)


def test_reports_errors_of_all_stages_at_once(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3}\n"
        "output:\n  - {type: max_length, limit: 3}\n"
    )
    message = _route_error(tmp_path, body)
    assert "input/max_length: missing" in message
    assert "output/max_length: missing" in message


def test_route_error_creates_no_client(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    body = "input:\n  - {type: llm_judge, model: m, categories: [x], threshold: 0.5}\n"
    assert "missing 'next'" in _route_error(tmp_path, body)


def test_accepts_valid_route(tmp_path):
    body = (
        "input:\n  - {type: max_length, limit: 3, next: keyword}\n"
        "  - {type: keyword, words: [x], next: end}\n"
    )
    guardrail = load_guardrail(_write(tmp_path, body))
    assert asyncio.run(guardrail.check_input("x")).action is Action.BLOCK


def test_rejects_list_next(tmp_path):
    body = "input:\n  - {type: max_length, limit: 3, next: [end]}\n"
    assert "input/max_length: next must be a guard type or 'end'" in _route_error(tmp_path, body)


def test_end_is_case_sensitive(tmp_path):
    body = "input:\n  - {type: max_length, limit: 3, next: End}\n"
    assert "next 'End' is not a guard in this stage" in _route_error(tmp_path, body)


def test_build_guardrail_from_dict_resolves_paths_from_base_dir(tmp_path):
    (tmp_path / "deny.txt").write_text("cấm\n", encoding="utf-8")
    config = {"input": [{"type": "keyword", "file": "deny.txt", "next": "end"}]}
    guardrail = build_guardrail(config, tmp_path)
    assert asyncio.run(guardrail.check_input("từ cấm")).action is Action.BLOCK


def test_build_guardrail_validates_routes(tmp_path):
    with pytest.raises(GuardrailConfigError, match="missing 'next'"):
        build_guardrail({"input": [{"type": "max_length", "limit": 3}]}, tmp_path)
