"""Source offsets for bilingual prose and optional extractive OpenIE."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import Any

from .resources import VOCABULARY, rules

_ABBREVIATION_LOOKBACK = 12

_END = re.compile(r"""[.!?؟۔…]+["'”’»)\]]*(?=\s|$)|\n[ \t]*\n+""")
_DOTTED_INITIALS = re.compile(r"(?<!\w)(?:[A-Zء-ي]\.[ \t]*)+[A-Zء-ي]\.")
_ABBREVIATIONS = VOCABULARY["abbreviations"]


def sentence_spans(text: str, languages: list[str]) -> Iterator[tuple[int, int]]:
    """Half-open Unicode offsets in the original block. Preserve soft line wraps."""
    abbreviations = set().union(*(_ABBREVIATIONS[lang] for lang in languages))
    start = 0
    protected = {i for m in _DOTTED_INITIALS.finditer(text) for i in range(*m.span()) if text[i] == "."}
    for match in _END.finditer(text):
        if match.group() == ".":
            prefix = text[max(start, match.start() - _ABBREVIATION_LOOKBACK) : match.end()]
            word = prefix.split()[-1].casefold()
            if match.start() in protected:
                continue
            if word in abbreviations or ("en" in languages and re.fullmatch(r"(?:[A-Z]\.)+", prefix.split()[-1])):
                continue
        end = match.start() if match.group().startswith("\n") else match.end()
        part = text[start:end]
        if part.strip():
            yield start + len(part) - len(part.lstrip()), start + len(part.rstrip())
        start = match.end()
    tail = text[start:]
    if tail.strip():
        yield start + len(tail) - len(tail.lstrip()), start + len(tail.rstrip())


def passages(text: str, languages: list[str], limit: int) -> Iterator[list[tuple[int, int]]]:
    """Keep a long sentence intact even if it exceeds the target."""
    group: list[tuple[int, int]] = []
    for start, end in sentence_spans(text, languages):
        if group and (end - group[0][0] > limit or text[group[-1][1] : start].count("\n") > 1):
            yield group
            group = []
        group.append((start, end))
    if group:
        yield group


_PROMPT = rules("prompts")["relations"]


def extract_relations(
    sentences: list[dict[str, Any]], generate: Callable[[str], str]
) -> tuple[list[dict[str, Any]], int]:
    """Check references and literal support. This cannot establish semantic entailment."""
    sources = {s["id"]: s["text"] for s in sentences}
    data = [{"id": key, "text": value} for key, value in sources.items()]
    try:
        response = generate(_PROMPT + json.dumps(data, ensure_ascii=False))
    except Exception:
        return [], 1
    try:
        records = json.loads(response)
    except (TypeError, ValueError):
        return [], 1
    if not isinstance(records, list):
        return [], 1
    accepted = []
    rejected = 0
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            rejected += 1
            continue
        refs = record.get("sentence_ids")
        qualifiers = record.get("qualifiers", {})
        if (
            not isinstance(refs, list)
            or not refs
            or not all(isinstance(ref, str) and ref in sources for ref in refs)
            or not isinstance(qualifiers, dict)
        ):
            rejected += 1
            continue
        fields = {k: record.get(k) for k in ("subject", "predicate", "object")}
        support = [sources[ref] for ref in dict.fromkeys(refs)]
        if not all(
            isinstance(v, str) and v.strip() and any(v in text for text in support)
            for v in (*fields.values(), *qualifiers.values())
        ):
            rejected += 1
            continue
        relation = {**fields, "qualifiers": qualifiers, "sentence_ids": list(dict.fromkeys(refs))}
        key = json.dumps(relation, sort_keys=True)
        if key not in seen:
            accepted.append(relation)
            seen.add(key)
    return accepted, rejected
