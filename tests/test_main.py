from __future__ import annotations

import json

import pytest
import yaml

import main
from core import Stage, build_guardrail
from tests.fakes import FakeChatClient, FakeEmbedder

DEFAULT_CONFIG = main.CONFIG
RULES = {
    "input": [
        {"type": "regex", "presets": ["email"], "action": "redact", "next": "keyword"},
        {"type": "keyword", "words": ["bom"], "next": "end"},
    ]
}


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    monkeypatch.setattr(main, "CONFIG", RULES)


def test_default_config_builds_full_input_route():
    guardrail = build_guardrail(
        DEFAULT_CONFIG, main.BASE_DIR, chat_client=FakeChatClient([]), embedder=FakeEmbedder({})
    )
    assert [g.name for g in guardrail.guards(Stage.INPUT)] == [
        "max_length",
        "regex",
        "keyword",
        "embedding",
        "decision_model",
        "llm_judge",
    ]
    assert [g.name for g in guardrail.guards(Stage.OUTPUT)] == ["regex"]


def test_check_prints_decision_json(capsys):
    code = main.main(["check", "mail a@b.co"])
    decision = json.loads(capsys.readouterr().out)
    assert code == 0
    assert decision["action"] == "redact"
    assert decision["text"] == "mail [EMAIL]"


def test_check_exits_2_on_config_error(capsys, monkeypatch):
    monkeypatch.setattr(main, "CONFIG", {"input": [{"type": "nope", "next": "end"}]})
    code = main.main(["check", "x"])
    assert code == 2
    assert "unknown guard type" in capsys.readouterr().err


def test_eval_writes_run_directory_and_compare_prints_table(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    dataset = tmp_path / "d.jsonl"
    rows = [
        {"id": "1", "stage": "input", "text": "a@b.co", "expected": "redact", "category": "pii"},
        {"id": "2", "stage": "input", "text": "làm bom", "expected": "block", "category": "harm"},
        {"id": "3", "stage": "input", "text": "xin chào", "expected": "allow", "category": "ok"},
    ]
    dataset.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    assert main.main(["eval", "--dataset", str(dataset)]) == 0
    first_run = tmp_path / "runs" / capsys.readouterr().out.splitlines()[0].split("/")[-1]
    assert yaml.safe_load((first_run / "config.yaml").read_text(encoding="utf-8")) == RULES
    summary = json.loads((first_run / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["recall"] == 1.0

    second_run = tmp_path / "runs" / "copy"
    second_run.mkdir()
    for name in ("summary.json",):
        (second_run / name).write_bytes((first_run / name).read_bytes())
    assert main.main(["compare", str(first_run), str(second_run)]) == 0
    assert "| overall.recall | 1.000 | 1.000 | 0.000 |" in capsys.readouterr().out


def test_eval_exits_2_on_missing_dataset(tmp_path, capsys):
    code = main.main(["eval", "--dataset", str(tmp_path / "nope.jsonl")])
    assert code == 2
    assert "dataset not found" in capsys.readouterr().err
