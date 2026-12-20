"""Offline recognition of explicit monetary expressions from Unicode CLDR."""

from __future__ import annotations

import re
from collections import defaultdict

from babel.numbers import get_currency_name, get_currency_symbol

from .book import normalize_for_search, search_key
from .resources import CURRENCIES, CURRENCY_CODES

# Extraction tolerances and evidence requirements.
_COMPOUND_CURRENCY_WORD_COUNT = 2



def _key(text: str) -> str:
    # Dotted symbols must retain distinct Arabic hamzas. Prose can use loose spelling.
    if "." in text:
        return re.sub(r"[.\s]", "", search_key(text))
    return normalize_for_search(text)


def _currency_index() -> tuple[dict[str, str], str, set[str]]:
    spellings: dict[str, set[str]] = defaultdict(set)
    stems = set()
    for code in CURRENCIES:
        for language in ("ar", "en"):
            for count in (None, 1, 2):
                name = get_currency_name(code, count=count, locale=language)
                if name != code:
                    spellings[name].add(code)
                if language == "ar" and " " in name:
                    noun, adjective = name.split(" ", 1)
                    stems.add(normalize_for_search(noun))
                    if adjective.endswith("ي"):
                        spellings[f"{noun}ات {adjective}ة"].add(code)
        symbol = search_key(get_currency_symbol(code, locale="ar"))
        if re.fullmatch(r"[ء-ي]\.[ء-ي]\.", symbol):
            spellings[symbol].add(code)
            # Printed bilingual tables also use the initials in either reading order.
            words = get_currency_name(code, locale="en").split()
            if len(words) == _COMPOUND_CURRENCY_WORD_COUNT:
                a, b = (word[0] for word in words)
                spellings[f"{a}.{b}."].add(code)
                spellings[f"{b}.{a}."].add(code)

    by_key: dict[str, set[str]] = defaultdict(set)
    for label, codes in spellings.items():
        by_key[_key(label)].update(codes)
    index = {key: next(iter(codes)) for key, codes in by_key.items() if len(codes) == 1}
    alternatives = set()
    for label in spellings:
        if _key(label) not in index:
            continue
        if re.fullmatch(r"[A-Zء-ي]\.[A-Zء-ي]\.", label):
            alternatives.add(label[0] + r"\.\s*" + label[2] + r"\.?")
        else:
            for text in (label, normalize_for_search(label)):
                pattern = re.escape(text).replace(r"\ ", r"\s+")
                # Match vocalized Arabic without changing passage offsets or folding
                # the distinct hamzas used in printed currency symbols.
                alternatives.add(re.sub("[ء-ي]", lambda m: m[0] + "[ـً-ْ]*", pattern))
    # Keep ISO codes case sensitive. Ordinary words can have the same letters.
    pattern = "|".join(sorted(alternatives, key=lambda s: (-len(s), s)))
    return index, rf"(?:(?-i:{CURRENCY_CODES})|(?i:{pattern}))", stems


_INDEX, CURRENCY_PATTERN, ARABIC_CURRENCY_NOUNS = _currency_index()
MENTION = re.compile(r"(?<!\w)" + CURRENCY_PATTERN + r"(?!\w)")


def currency_code(text: str) -> str | None:
    return text if text in CURRENCIES else _INDEX.get(_key(text))


def currency_label(code: str, language: str) -> str:
    return code if language == "en" else get_currency_name(code, locale=language)
