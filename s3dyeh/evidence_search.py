"""Deterministic, local retrieval text. Each numerical match stays within one cell."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from . import defaults
from .book import normalize_for_search
from .currencies import ARABIC_CURRENCY_NOUNS
from .digits import number_text
from .resources import UNIT_RULES, VOCABULARY, YEAR_PATTERN, catalog
from .semantic_facts import _scoped_units, _unit

if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument

Record = dict[str, Any]
_STATUS_AR = {k: catalog("ar")["evidence.status_"+k] for k in UNIT_RULES["status_patterns"]}
_TOKEN = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?|[^\W\d_]+|%")
_STOP = set(
    VOCABULARY["search_stop_words"]
)
_PREFIXED = {**VOCABULARY["search_prefixes"], **{"بال" + n: n for n in ARABIC_CURRENCY_NOUNS}}


def _lines(parts: list[str]) -> str:
    return "\n".join(dict.fromkeys(number_text(s.strip()) for s in parts if s.strip()))


def _description(fact: Record, lang: str, *, subject: bool) -> str:
    ar = lang == "ar"
    parts = []
    if subject:
        for heading in fact.get("section_labels", []):
            if re.search("[ء-ي]" if ar else "[a-zA-Z]", heading["value"]):
                parts.append(heading["value"])
        parts.append(fact.get(f"subject_{lang}", ""))
    if measure := fact.get("measure"):
        labels = [s.strip() for s in re.split(r"\n| / ", measure) if s.strip()]
        selected = [s for s in labels if re.search("[ء-ي]" if ar else "[a-zA-Z]", s) or not re.search("[a-zA-Zء-ي]", s)]
        parts.extend(selected or labels)
    if period := fact.get("period_label"):
        if subject and not ar:
            parts = [fact["indicator"]]
        parts.append(period)
    elif year := fact.get("year"):
        parts.append(catalog(lang)["evidence.year"].format(year=year))
    label = " ".join(dict.fromkeys(s for s in parts if s and s not in {"%", "٪"}))
    value = fact["value"].strip()
    unit = fact.get(f"unit_{lang}", "").replace("\n", " ")
    if unit and not value.endswith(("%", "٪")) and unit not in label:
        value += " " + unit
    if status := fact.get("data_status"):
        value += catalog(lang)["evidence.status"].format(status=_STATUS_AR[status] if ar else status)
    return number_text(f"{label}: {value}" if label else value)


def row_text(p: Record, facts: list[Record]) -> str:
    """Describe only the supplied cells, including rows without a named subject."""
    first = facts[0]
    subjects = [first.get("subject_ar", ""), first.get("subject_en", "")]
    lang = "ar" if subjects[0] or (not subjects[1] and re.search("[ء-ي]", first.get("measure", ""))) else "en"
    values = " | ".join(_description(f, lang, subject=False) for f in facts)
    return _lines([*p.get("retrieval_context", p["row_context"]), *subjects, values])


def prepare_search_text(out: PreIngestionDocument) -> None:
    rows = defaultdict(list)
    for f in out.table_facts:
        if "numeric_value" not in f:
            continue
        lang = "ar" if f.get("subject_ar") or re.search("[ء-ي]", f.get("measure", "")) else "en"
        if f.get("subject_en") and not f.get("subject_ar"):
            lang = "en"
        f["embedding_text"] = _description(f, lang, subject=True) + "."
        if (f.get("subject_en") or f.get("indicator")) and lang == "ar":
            f["embedding_text_en"] = _description(f, "en", subject=True) + "."
        rows[f["passage_id"]].append(f)
    released = {p["id"]: p for p in out.retrieval_passages()}
    for pid, p in released.items():
        if "qr_code" in p:
            labels = [catalog(lang)["ui.qr_code"] for lang in ("ar", "en")]
            p["embedding_text"] = "\n".join([*p["section_path"], *labels, p["text"]])
            continue
        body = p["text"]
        facts = rows.get(pid)
        if facts and (facts[0].get("subject_ar") or facts[0].get("subject_en")):
            body = row_text(p, facts)
        p["embedding_text"] = _lines([*p["section_path"], body])
    for c in out.chunks:
        if c["chunk_type"] in {"table_row", "qr_code"}:
            c["embedding_text"] = released[c["passage_ids"][0]]["embedding_text"]
        else:
            c["embedding_text"] = _lines([*c["section_path"], c["text"]])


def _tokens(key: str) -> set[str]:
    aliases = VOCABULARY["search_term_aliases"]
    return {aliases.get(word, word.replace(",", "")) for word in _TOKEN.findall(key)}


def _query(key: str) -> set[str]:
    return {_PREFIXED.get(w, w) for w in _tokens(key) if w not in _STOP}


def _rank(hits: list[tuple[int, Record]]) -> list[Record]:
    return [hit for _, hit in sorted(hits, key=lambda pair: pair[0], reverse=True)]


def _rows(out: PreIngestionDocument) -> Iterator[tuple[Record, list[Record]]]:
    rows = defaultdict(list)
    for f in out.table_facts:
        if "embedding_text" in f:
            rows[f["passage_id"]].append(f)
    for p in out.retrieval_passages():
        facts = rows.get(p["id"], [])
        yield p, facts


def _row_terms(p: Record, facts: list[Record]) -> set[str]:
    # The row already contains the literal labels. Only generated aliases
    # and section titles can supply additional terms.
    extra = set(p["section_path"])
    extra.update(p.get("retrieval_context", []))
    if "qr_code" in p:
        extra.add(p["embedding_text"])
    for f in facts:
        for name in ("unit_ar", "unit_en", "data_status", "currency", "normalized_value", "embedding_text_en"):
            if name in f:
                extra.add(f[name])
        if "data_status" in f:
            extra.add(_STATUS_AR[f["data_status"]])
            extra.add(VOCABULARY["status_prefix"])
        if "year" in f:
            extra.add(str(f["year"]))
    return _tokens(p["normalized_text"]) | _tokens(normalize_for_search(" ".join(extra)))


def _candidates(out: PreIngestionDocument, terms: set[str]) -> Iterator[tuple[Record, list[Record]]]:
    for p, facts in _rows(out):
        if terms <= _row_terms(p, facts):
            yield p, facts


def _period_scope(text: str) -> str:
    """Distinguish a single month's flow from a cumulative figure ending in that month."""
    monthly = re.search(r"\b(?:خلال شهر|during (?:the )?month)\b", text)
    cumulative = re.search(r"\b(?:حتى نهاية|until the end of|year to date)\b", text)
    if bool(monthly) == bool(cumulative):
        return ""
    return "monthly" if monthly else "cumulative"


def _matching_cells(p: Record, facts: list[Record], key: str, terms: set[str]) -> Iterator[tuple[int, Record]]:
    years = {int(w) for w in terms if re.fullmatch(YEAR_PATTERN, w)}
    titles = [s for s in p.get("retrieval_context", p["row_context"]) if not _unit(s) and not _scoped_units(s)]
    context = normalize_for_search(" ".join([*p["section_path"], *titles]))
    context_words = {w for w in _tokens(context) if w.isalpha()}
    scope = _period_scope(key)
    for f in facts:
        if years and "year" in f and years != {f["year"]}:
            continue
        text = normalize_for_search(
            " ".join(
                [
                    f["embedding_text"],
                    f.get("embedding_text_en", ""),
                    f.get("measure", ""),
                    f.get("currency", ""),
                    f.get("data_status", ""),
                    f.get("unit_ar", ""),
                    f.get("unit_en", ""),
                    f.get("normalized_value", ""),
                ]
            )
        )
        words = _tokens(text)
        if terms <= words | context_words:
            if scope and (printed := _period_scope(context + " " + text)) and printed != scope:
                continue
            score = defaults.EXACT_CELL_SCORE * (key in text) + defaults.MATCHED_TERM_SCORE * len(terms & words)
            yield score, f


def _find_cells(
    candidates: Callable[[set[str]], Iterator[tuple[Record, list[Record]]]], query: str
) -> list[Record]:
    key = normalize_for_search(query)
    terms = _query(key)
    if not terms:
        return []
    return _rank(
        [match for p, facts in candidates(terms) if facts for match in _matching_cells(p, facts, key, terms)]
    )


def search_facts(out: PreIngestionDocument, query: str) -> list[Record]:
    """Match all content words against a single numeric fact and its nonnumeric context."""
    return _find_cells(lambda terms: _candidates(out, terms), query)


class FactSearch:
    """Reusable word postings for one read-only export. Verify each candidate cell as usual."""

    def __init__(self, out: PreIngestionDocument) -> None:
        self.rows = [(p, facts) for p, facts in _rows(out) if facts]
        self.postings: dict[str, set[int]] = defaultdict(set)
        for i, (p, facts) in enumerate(self.rows):
            for word in _row_terms(p, facts):
                self.postings[word].add(i)

    def _candidates(self, terms: set[str]) -> Iterator[tuple[Record, list[Record]]]:
        groups = sorted((self.postings.get(word, set()) for word in terms), key=len)
        if groups and groups[0]:
            for i in sorted(set.intersection(*groups)):
                yield self.rows[i]

    def __call__(self, query: str) -> list[Record]:
        return _find_cells(self._candidates, query)


def search_passages(out: PreIngestionDocument, query: str) -> list[Record]:
    key = normalize_for_search(query)
    if not key:
        return []
    terms = _query(key)
    numbers = {w for w in terms if w[:1] in "+-" or w[:1].isdigit()}
    # Preserve substring lookup for phrases, abbreviations and partial words.
    direct = {p["id"]: p for p in out.retrieval_passages() if key in p["normalized_text"] and not numbers}
    if not terms:
        return list(direct.values())
    hits = [(defaults.EXACT_PASSAGE_SCORE, p) for p in direct.values()]
    for p, facts in _candidates(out, terms):
        if p["id"] in direct:
            continue
        score = defaults.EXACT_PASSAGE_SCORE if key in p["normalized_text"] else 1
        if facts and len(terms) > 1:
            best = max((s for s, _ in _matching_cells(p, facts, key, terms)), default=None)
            if best is None:
                continue
            score += best
        hits.append((score, p))
    return _rank(hits)
