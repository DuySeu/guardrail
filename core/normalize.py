from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Literal

RegexPart = Literal["unicode"]
KeywordPart = Literal["unicode", "tone", "spacing", "leet", "diacritics"]

# Stands for any run of invisible characters: optional inside a word, a gap between words
HIDDEN = "\u200b"
GAP = " "

# Invisible characters outside the Unicode format category (Cf)
_INVISIBLE = {"\u034f", "\u115f", "\u1160", "\u17b4", "\u17b5", "\u3164", "\uffa0"}

# Cyrillic and Greek letters that look like Latin ones
_HOMOGLYPHS = str.maketrans(
    "асеорхуіјѕһԁԛԝкмтАВЕКМНОРСТУХІЈЅαεικνορτυχγΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",
    "aceopxyijshdqwkmtABEKMHOPCTYXIJSaeikvoptuxyABEZHIKMNOPTYX",
)

_LEET = {"a": "4@", "e": "3", "i": "1", "l": "1", "o": "0", "s": "5$", "t": "7"}


# Normalized text; spans[i] is the original range that produced character i
@dataclass(frozen=True)
class Folded:
    text: str
    spans: tuple[tuple[int, int], ...]


# Search pattern for one keyword and the kind of folded text it runs on
@dataclass(frozen=True)
class Evasion:
    letters: str
    pattern: re.Pattern[str]
    collapsed: bool

    # Original ranges where the disguised keyword appears
    def find(self, folded: Folded) -> Iterator[tuple[int, int]]:
        match = self.pattern.search(folded.text)
        while match:
            if self._enough_letters(match.group()):
                yield original_span(folded, match)
                match = self.pattern.search(folded.text, match.end())
            else:
                match = self.pattern.search(folded.text, match.start() + 1)

    # Digits may replace at most half of the letters, so "A55" and "50" are not words
    def _enough_letters(self, found: str) -> bool:
        kept = sum(c.isalpha() for c in found)
        swapped = sum(c.isdigit() for c in found) - sum(c.isdigit() for c in self.letters)
        return kept == sum(c.isalpha() for c in self.letters) or kept >= max(1, swapped)


# Normalize characters, dropping invisible ones unless keep_hidden marks where they were
def fold(text: str, parts: Collection[str], keep_hidden: bool = False) -> Folded:
    # Group each character with its combining marks, looking through invisible characters
    clusters: list[tuple[str, int, int]] = []
    hidden_from: int | None = None
    for i, char in enumerate(text):
        if "unicode" in parts and _is_hidden(char):
            hidden_from = i if hidden_from is None else hidden_from
            continue
        if clusters and unicodedata.combining(char):
            base, start, _ = clusters[-1]
            clusters[-1] = (base + char, start, i + 1)
        else:
            if keep_hidden and hidden_from is not None:
                clusters.append((HIDDEN, hidden_from, i))
            clusters.append((char, i, i + 1))
        hidden_from = None

    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for cluster, start, end in clusters:
        if "unicode" in parts:
            cluster = unicodedata.normalize("NFKC", cluster.translate(_HOMOGLYPHS))
        if "diacritics" in parts:
            cluster = _strip_marks(cluster)
        chars.append(cluster)
        spans += [(start, end)] * len(cluster)
    return Folded("".join(chars), tuple(spans))


# Turn every run of spaces, line breaks and punctuation into one gap. "@" and "$" stay:
# they may stand for a letter
def collapse(folded: Folded) -> Folded:
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for char, (start, end) in zip(folded.text, folded.spans, strict=True):
        if char.isalnum() or char in "@$":
            token = char
        else:
            token = HIDDEN if char == HIDDEN else GAP
            if chars and chars[-1] in (GAP, HIDDEN):
                chars[-1] = GAP if GAP in (chars[-1], token) else HIDDEN
                spans[-1] = (spans[-1][0], end)
                continue
        chars.append(token)
        spans.append((start, end))
    return Folded("".join(chars), tuple(spans))


# Build the search for a keyword's disguised forms; None when nothing is left of the keyword
def evasion(keyword: str, parts: Collection[str], flags: int = 0) -> Evasion | None:
    words = fold(keyword, parts).text.split()
    if not words:
        return None

    # A keyword with its own punctuation (c++) only gets character and whitespace folding
    plain = not all(word.isalnum() for word in words)
    spacing = "spacing" in parts
    if plain:
        forms = [re.escape(word) for word in words]
        gap = r"\s+" if spacing else GAP
    else:
        forms = [_word_pattern(word, parts) for word in words]
        gap = f"[{GAP}{HIDDEN}]" if spacing else GAP
    pattern = re.compile(rf"(?<!\w){gap.join(forms)}(?!\w)", flags)
    return Evasion("".join(words), pattern, collapsed=spacing and not plain)


# Original range covered by a match on folded text
def original_span(folded: Folded, match: re.Match[str]) -> tuple[int, int]:
    return folded.spans[match.start()][0], folded.spans[match.end() - 1][1]


# A word written together or with every letter apart, never split halfway
def _word_pattern(word: str, parts: Collection[str]) -> str:
    joins = [f"{HIDDEN}?", f"[{GAP}{HIDDEN}]"] if "spacing" in parts else [""]
    spellings = _tone_spellings(word) if "tone" in parts else [word]
    forms = []
    for spelling in spellings:
        letters = [_letter_pattern(c, "leet" in parts) for c in spelling]
        forms += [join.join(letters) for join in joins]
    return f"(?:{'|'.join(forms)})"


# A swapped digit hides the accent too, so "0" stands for any form of "o"
def _letter_pattern(letter: str, leet: bool) -> str:
    swaps = _LEET.get(_strip_marks(letter).lower(), "") if leet else ""
    return f"[{letter}{swaps}]" if swaps else re.escape(letter)


# Both tone placements of a Vietnamese word: "tuý" and "túy"
def _tone_spellings(word: str) -> list[str]:
    spellings = {word}
    for first, second in ("oa", "oe", "uy"):
        for a, b in ((first, second), (first.upper(), second), (first.upper(), second.upper())):
            for tone in "\u0300\u0301\u0303\u0309\u0323":
                on_first = unicodedata.normalize("NFC", a + tone) + b
                on_second = a + unicodedata.normalize("NFC", b + tone)
                spellings |= {
                    word.replace(on_first, on_second),
                    word.replace(on_second, on_first),
                }
    return sorted(spellings)


def _strip_marks(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    return plain.replace("đ", "d").replace("Đ", "D")


def _is_hidden(char: str) -> bool:
    return (
        unicodedata.category(char) == "Cf"
        or char in _INVISIBLE
        or "\ufe00" <= char <= "\ufe0f"
        or "\U000e0100" <= char <= "\U000e01ef"
    )
