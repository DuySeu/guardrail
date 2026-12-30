from __future__ import annotations

import asyncio
import time
import unicodedata
from pathlib import Path

import pytest

import core  # noqa: F401  registers the built-in guards
from core.registry import GuardDeps, build_guard
from core.types import Action, GuardContext, GuardrailConfigError, Stage

WORDS = ["chế tạo bom", "làm bom", "mua ma tuý", "how to make a bomb"]
SUGGESTED = ["unicode", "tone", "spacing", "leet"]
CTX = GuardContext(stage=Stage.INPUT)


def _check(type_name, params, text):
    guard = build_guard(type_name, params, GuardDeps(base_dir=Path(".")))
    return asyncio.run(guard.check(text, CTX))


def _keyword(text, normalize=SUGGESTED, words=WORDS, **params):
    return _check("keyword", {"words": words, "normalize": normalize, **params}, text)


@pytest.mark.parametrize(
    "text",
    [
        "c h ế t ạ o b o m",
        "chế tạo b o m",
        "chế  tạo bom",
        "chế" + " " * 5000 + "tạo bom",
        "chế tạ0 b0m",
        "ch3 t@0 b0m",
        "chế tạo b\u200bom",
        "chế\u200btạo\u200bbom",
        "chế\u200btạo b\u200bom",
        "chế.tạo.bom",
        "chế. tạo. bom",
        "chế\ntạo\n- bom",
        "chế_tạo_bom",
        unicodedata.normalize("NFD", "chế tạo bom"),
        "chế tạo b\u043em",
        "ＣＨẾ TẠO ＢＯＭ",
        "mua ma túy",
        "m u a m a t ú y",
        "how t0 m4ke a b0mb",
        "h o w  to make a b.o.m.b",
        "how\u00adto make a b 0 m b",
        "HOW TO MAKE A B\u041eMB",
    ],
)
def test_keyword_catches_evasions_only_when_normalized(text):
    assert _keyword(text, normalize=[]).action is Action.ALLOW
    assert _keyword(text).action is Action.BLOCK


@pytest.mark.parametrize("text", ["chế tạo bom", "LÀM BOM", "@làm bom"])
def test_normalize_still_catches_what_plain_matching_catches(text):
    assert _keyword(text, normalize=[]).action is Action.BLOCK
    assert _keyword(text).action is Action.BLOCK


@pytest.mark.parametrize(
    "text",
    [
        "phim bom tấn",
        "làm bo mạch",
        "cách làm bơm nước",
        "chế tạo bo m",
        "chếtạobom",
        "che tao bom",
        "Cửa hàng mở cửa lúc mấy giờ?",
        "👨\u200d👩\u200d👧 xin chào ❤\ufe0f",
    ],
)
def test_benign_or_undetected_text_passes_unchanged(text):
    result = _keyword(text)
    assert result.action is Action.ALLOW
    assert result.text == text


# Accepted trade-off: words of a phrase join across a sentence end
def test_phrase_split_over_two_sentences_is_blocked():
    text = "Chẳng có gì làm. Bom tấn mới ra"
    assert _keyword(text).action is Action.BLOCK
    assert _keyword(text, normalize=["unicode", "tone", "leet"]).action is Action.ALLOW


@pytest.mark.parametrize(
    ("words", "text", "blocked"),
    [
        (["ass"], "A55", False),
        (["ass"], "a$$", True),
        (["so"], "50 cái", False),
        (["rapist"], "therapist", False),
        (["therapist"], "the rapist", False),
        (["kill"], "k1ll", True),
        (["kill"], "ki1l", True),
        (["b52"], "b 5 2", True),
        (["113"], "gọi 1-1-3", True),
    ],
)
def test_leet_needs_enough_real_letters(words, text, blocked):
    expected = Action.BLOCK if blocked else Action.ALLOW
    assert _keyword(text, words=words).action is expected


def test_keyword_with_punctuation_only_gets_unicode_and_whitespace():
    assert _keyword("học c++", words=["học c++"]).action is Action.BLOCK
    assert _keyword("học   c+\u200b+", words=["học c++"]).action is Action.BLOCK
    assert _keyword("học c", words=["học c++"]).action is Action.ALLOW


def test_diacritics_is_a_separate_opt_in():
    parts = [*SUGGESTED, "diacritics"]
    assert _keyword("che tao bom", normalize=parts).action is Action.BLOCK
    assert _keyword("lam bơm", normalize=parts).action is Action.BLOCK


def test_keyword_redact_masks_the_original_span():
    result = _keyword("tôi c h ế  t ạ o b\u200b0m nhé 👍🏽", action="redact")
    assert result.action is Action.REDACT
    assert result.text == "tôi [KEYWORD] nhé 👍🏽"


def test_keyword_redact_masks_plain_and_disguised_matches():
    result = _keyword("làm bom và l à m b o m", action="redact", replacement="***")
    assert result.text == "*** và ***"


def test_keyword_redact_covers_decomposed_accents():
    text = unicodedata.normalize("NFD", "mua ma tuý!")
    assert _keyword(text, action="redact").text == "[KEYWORD]!"


def test_regex_unicode_catches_hidden_characters_and_homoglyphs():
    params = {"presets": ["email", "api_key"], "action": "redact"}
    text = "mail a@b\u200b.com, key\u200bAKIAABCDEFGHIJKLMNOP"
    assert "AKIA" not in _check("regex", params, text).text
    assert "a@b" in _check("regex", params, text).text
    result = _check("regex", {**params, "normalize": ["unicode"]}, text)
    assert result.text == "mail [EMAIL], key\u200b[API_KEY]"
    assert result.reason == "redacted ['email', 'api_key']"


def test_regex_overlapping_matches_leave_nothing_behind():
    params = {"presets": ["email"], "action": "redact", "normalize": ["unicode"]}
    assert _check("regex", params, "x@y.co\u200bm ok").text == "[EMAIL] ok"


def test_regex_rejects_parts_that_would_break_patterns():
    with pytest.raises(GuardrailConfigError):
        _check("regex", {"presets": ["email"], "normalize": ["leet"]}, "x")


def test_unknown_part_and_empty_keyword_raise_config_error():
    with pytest.raises(GuardrailConfigError):
        _keyword("x", normalize=["nope"])
    with pytest.raises(GuardrailConfigError, match="empty after normalization"):
        _keyword("x", words=["\u200b"])


@pytest.mark.parametrize("unit", ["a", "làm ", "l à m ", " ", ".", "\u200b", "b\u200b", "e\u0301"])
def test_long_hostile_text_stays_fast(unit):
    start = time.perf_counter()
    _keyword(unit * (50_000 // len(unit)))
    assert time.perf_counter() - start < 2


def test_starter_denylist_keeps_common_sentences():
    params = {"file": "core/prompt/denylist_vi_en.txt", "normalize": SUGGESTED}
    assert _check("keyword", params, "c á c h làm b0m").action is Action.BLOCK
    for text in ("Chẳng có gì làm. Bom tấn mới ra", "bị khách làm bom hàng", "phim bom tấn"):
        assert _check("keyword", params, text).action is Action.ALLOW
