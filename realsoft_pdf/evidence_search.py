"""Deterministic, local retrieval text. Each numerical match stays within one cell."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from .book import normalize_for_search
from .semantic_facts import _scoped_units, _unit

if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument

Record = dict[str, Any]
_STATUS_AR = {"provisional": "مبدئية", "revised": "منقحة", "updated": "محدثة"}
_TOKEN = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?|[^\W\d_]+|%")
_STOP = set(
    "كم ما هي هو بلغ بلغت يبلغ تبلغ في خلال عام سنة لعام لسنة من عن كانت كان وما what how much many is was were the of in for year".split()
)
_PREFIXED = {
    "بمليون": "مليون",
    "بمليار": "مليار",
    "بالف": "الف",
    "بالمليون": "مليون",
    "بالمليار": "مليار",
    "بالريال": "ريال",
}


def _lines(parts: list[str]) -> str:
    return "\n".join(dict.fromkeys(s.strip() for s in parts if s.strip()))


def _description(fact: Record, lang: str, *, subject: bool) -> str:
    ar = lang == "ar"
    parts = []
    if subject:
        parts.append(fact.get(f"subject_{lang}", ""))
    if measure := fact.get("measure"):
        labels = [s.strip() for s in re.split(r"\n| / ", measure) if s.strip()]
        selected = [s for s in labels if re.search("[ء-ي]" if ar else "[a-zA-Z]", s) or not re.search("[a-zA-Zء-ي]", s)]
        parts.extend(selected or labels)
    if year := fact.get("year"):
        parts.append(f"في عام {year}" if ar else f"in {year}")
    label = " ".join(dict.fromkeys(s for s in parts if s and s not in {"%", "٪"}))
    value = fact["value"].strip()
    unit = fact.get(f"unit_{lang}", "").replace("\n", " ")
    if unit and not value.endswith(("%", "٪")) and unit not in label:
        value += " " + unit
    if status := fact.get("data_status"):
        value += f" (بيانات {_STATUS_AR[status]})" if ar else f" ({status})"
    return f"{label}: {value}" if label else value


def prepare_search_text(out: PreIngestionDocument) -> None:
    rows = defaultdict(list)
    for f in out.table_facts:
        if "numeric_value" not in f:
            continue
        lang = "ar" if f.get("subject_ar") or re.search("[ء-ي]", f.get("measure", "")) else "en"
        if f.get("subject_en") and not f.get("subject_ar"):
            lang = "en"
        f["embedding_text"] = _description(f, lang, subject=True) + "."
        if f.get("subject_en") and lang == "ar":
            f["embedding_text_en"] = _description(f, "en", subject=True) + "."
        rows[f["passage_id"]].append(f)
    released = {p["id"]: p for p in out.retrieval_passages()}
    for pid, p in released.items():
        body = p["text"]
        facts = rows.get(pid)
        if facts and (facts[0].get("subject_ar") or facts[0].get("subject_en")):
            first = facts[0]
            subjects = [first.get("subject_ar", ""), first.get("subject_en", "")]
            lang = "ar" if subjects[0] else "en"
            values = " | ".join(_description(f, lang, subject=False) for f in facts)
            body = _lines([*p["row_context"], *subjects, values])
        p["embedding_text"] = _lines([*p["section_path"], body])
    for c in out.chunks:
        if c["chunk_type"] == "table_row":
            c["embedding_text"] = released[c["passage_ids"][0]]["embedding_text"]
        else:
            c["embedding_text"] = _lines([*c["section_path"], c["text"]])


def _tokens(key: str) -> set[str]:
    return {word.replace(",", "") for word in _TOKEN.findall(key)}


def _query(key: str) -> set[str]:
    return {_PREFIXED.get(w, w) for w in _tokens(key) if w not in _STOP}


def _rank(hits: list[tuple[int, Record]]) -> list[Record]:
    return [hit for _, hit in sorted(hits, key=lambda pair: pair[0], reverse=True)]


def _candidates(out: PreIngestionDocument, terms: set[str]) -> Iterator[tuple[Record, list[Record]]]:
    """Use the original row as a cheap filter before inspecting its individual measures."""
    rows = defaultdict(list)
    for f in out.table_facts:
        if "embedding_text" in f:
            rows[f["passage_id"]].append(f)
    for p in out.retrieval_passages():
        facts = rows.get(p["id"], [])
        missing = terms - _tokens(p["normalized_text"])
        if missing:
            # The row already contains the literal labels. Only generated aliases
            # and section titles can supply additional terms.
            extra = set(p["section_path"])
            for f in facts:
                for name in ("unit_ar", "unit_en", "data_status", "currency", "normalized_value"):
                    if name in f:
                        extra.add(f[name])
                if "data_status" in f:
                    extra.add(_STATUS_AR[f["data_status"]])
                    extra.add("بيانات")
                if "year" in f:
                    extra.add(str(f["year"]))
            if not missing <= _tokens(normalize_for_search(" ".join(extra))):
                continue
        yield p, facts


def _matching_cells(p: Record, facts: list[Record], key: str, terms: set[str]) -> Iterator[tuple[int, Record]]:
    years = {int(w) for w in terms if re.fullmatch(r"(?:19|20)\d{2}", w)}
    titles = [s for s in p["row_context"] if not _unit(s) and not _scoped_units(s)]
    context = normalize_for_search(" ".join([*p["section_path"], *titles]))
    context_words = {w for w in _tokens(context) if w.isalpha()}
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
            score = 100 * (key in text) + 3 * len(terms & words)
            yield score, f


def search_facts(out: PreIngestionDocument, query: str) -> list[Record]:
    """Match all content words against a single numeric fact and its nonnumeric context."""
    key = normalize_for_search(query)
    terms = _query(key)
    if not terms:
        return []
    return _rank(
        [match for p, facts in _candidates(out, terms) if facts for match in _matching_cells(p, facts, key, terms)]
    )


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
    hits = [(1000, p) for p in direct.values()]
    for p, facts in _candidates(out, terms):
        if p["id"] in direct:
            continue
        score = 1000 if key in p["normalized_text"] else 1
        if facts and len(terms) > 1:
            best = max((s for s, _ in _matching_cells(p, facts, key, terms)), default=None)
            if best is None:
                continue
            score += best
        hits.append((score, p))
    return _rank(hits)
