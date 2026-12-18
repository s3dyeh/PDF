"""Conservative enrichment of released statistical cells, without another parse."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, localcontext
from functools import lru_cache
from typing import Any, NamedTuple

from . import defaults
from .book import normalize_for_search
from .currencies import MENTION, currency_code, currency_label
from .resources import UNIT_RULES, VOCABULARY, YEAR_PATTERN, catalog

_UNIT_CONTEXT_LIMIT = 160

Record = dict[str, Any]
_MIXED_CURRENCY = re.compile(MENTION.pattern + r".*[/+]")
_ALIASES = UNIT_RULES["aliases"]
_SCALE_ALIASES = {int(k): v for k, v in UNIT_RULES["scale_aliases"].items()}
_PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(f"(?P<u{i}>{pattern})" for i, pattern in {**_ALIASES, **_SCALE_ALIASES}.items())
    + r")(?!\w)"
)
_MARK = re.compile(r"⁽([⁰¹²³⁴⁵⁶⁷⁸⁹]+)⁾|\((\d{1,2})\)|([⁰¹²³⁴⁵⁶⁷⁸⁹]+)|(\*{1,2})")
_STATUS = UNIT_RULES["status_patterns"]


class Unit(NamedTuple):
    code: str
    scale: int

    def label(self, language: str) -> str:
        text = catalog(language)
        scale = text[f"evidence.scale_{self.scale}"]
        if self.code in UNIT_RULES["currencies"]:
            name = currency_label(self.code, language)
        else:
            name = text[f"evidence.unit_{self.code or 'none'}"]
        return " ".join(filter(None, (scale, name)))


@lru_cache(maxsize=defaults.UNIT_CACHE_SIZE)
def _unit(text: str) -> Unit | None:
    """Require a whole unit expression. Never interpret a currency word in a title alone."""
    marker = VOCABULARY["thousands_marker"]
    currencies = {currency_code(m[0]) for m in MENTION.finditer(text)} if text else set()
    if None in currencies or len(currencies) > 1:
        return None
    if currencies:
        text = MENTION.sub(" ", text)
    text = normalize_for_search(text).replace(".", "").replace(marker, f" {marker} ").strip()
    text = re.sub(VOCABULARY["unit_prefix_pattern"], "", text)
    # The bilingual strip may spell out the multiplier on only one side.
    if not currencies and re.fullmatch(r"(?:مل[يی]ون قدم مكعب\s+)?(?:mnscf|mmscf)", text):
        return Unit("scf", 1_000_000)
    matches = {m.lastgroup[1:] for m in _PATTERN.finditer(text)}
    codes = {key for key in matches if not key.isdigit()} | currencies
    scales = {int(key) for key in matches if key.isdigit()}
    if not (matches or currencies) or len(codes) > 1 or len(scales) > 1 or _PATTERN.sub("", text).strip(" ()/-"):
        return None
    if "percent" in codes and scales:
        return None
    return Unit(next(iter(codes), ""), next(iter(scales), 1))


def monetary_unit(text: str) -> Unit | None:
    unit = _unit(text)
    return unit if unit and unit.code in UNIT_RULES["currencies"] else None


_SCALE_WORD = "(?:" + "|".join(_SCALE_ALIASES.values()) + ")"
_SCALE_BEFORE = re.compile(r"(?<!\w)" + _SCALE_WORD + r"\.?\s*$", re.I)
_SCALE_AFTER = re.compile(r"^\s*" + _SCALE_WORD + r"(?!\w)", re.I)


def printed_currency(text: str) -> tuple[str, Unit] | None:
    """Retain an original label only if every monetary mention agrees on code and scale."""
    labels = {}
    for match in MENTION.finditer(text):
        start, end = match.span()
        if prefix := _SCALE_BEFORE.search(text[:start]):
            start = prefix.start()
        elif suffix := _SCALE_AFTER.match(text[end:]):
            end += suffix.end()
        label = text[start:end].strip()
        if not (unit := monetary_unit(label)):
            return None
        labels.setdefault(unit, label)
    if len(labels) != 1:
        return None
    unit, label = labels.popitem()
    return label, unit


def scale_divisors(unit: Unit) -> list[int]:
    """Plausible larger display scales. Geometry and printed values must still agree."""
    return [scale // unit.scale for scale in _SCALE_ALIASES if scale > unit.scale and scale % unit.scale == 0]


def _labels(fact: Record) -> list[str]:
    if "entity" in fact:
        return [fact["entity"]]
    return [label["value"] for label in fact.get("row_labels", [])]


def _label_text(text: str) -> str:
    # Roman row numbers can occur on both sides of a bilingual table.
    return re.sub(r"^[IVX]+\.\s+", "", text.strip()).rstrip(" :-–")


def _subjects(fact: Record, labels: list[str]) -> None:
    for lang, script in (("ar", "[ء-ي]"), ("en", "[a-zA-Z]")):
        values = []
        for label in labels:
            for line in label.splitlines():
                clean = _label_text(line)
                if re.search(script, clean) and not _unit(clean):
                    values.append(clean)
        if values:
            fact[f"subject_{lang}"] = " / ".join(dict.fromkeys(values))


def _paired_subjects(facts: list[Record], widths: dict[str, int]) -> dict[str, list[Record]]:
    """Recognize bilingual edge labels even when neither column name is a known dimension."""
    edges = defaultdict(list)
    for f in facts:
        if f["column"] not in {0, widths[f["table_id"]] - 1} or "numeric_value" in f:
            continue
        if not _unit(f["value"]) and re.search(r"[a-zA-Zء-ي]{2}", f["value"]):
            edges[f["passage_id"]].append(f)
    paired = {}
    for pid, labels in edges.items():
        names = [_label_text(f["value"]) for f in labels]
        scripts = {(bool(re.search("[ء-ي]", name)), bool(re.search("[a-zA-Z]", name))) for name in names}
        if scripts == {(True, False), (False, True)}:
            paired[pid] = labels
    return paired


_SCOPE = UNIT_RULES["measure_scope"]


def _scoped_units(text: str) -> dict[str, Unit]:
    found = {}
    for line in re.split(r"[\n،,;؛]", text):
        key, separator, label = line.partition(":")
        scope = _SCOPE.get(normalize_for_search(key))
        if separator and scope and (unit := _unit(label)):
            if scope in found and found[scope] != unit:
                return {}
            found[scope] = unit
    return found


def _markers(text: str) -> set[str]:
    return {normalize_for_search(m.group(m.lastindex)) for m in _MARK.finditer(text)}


def _notes(passages: list[Record]) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Only adjacent notes on the same page with an explicit marker and a short status label."""
    notes = defaultdict(lambda: defaultdict(list))
    table = None
    for p in passages:
        if "table_id" in p:
            table, page = p["table_id"], p["page"]
            continue
        if not table or p["page"] != page or p.get("requires_review") or p["role"] not in {"text", "footnote", "unit"}:
            table = None
            continue
        if p["role"] == "unit":
            continue
        found = False
        for line in p["text"].splitlines():
            markers = _markers(line)
            if len(markers) != 1:
                continue
            label = normalize_for_search(_MARK.sub("", line)).strip(" .:-")
            label = re.sub(VOCABULARY["status_prefix_pattern"], "", label)
            for status, pattern in _STATUS.items():
                if re.fullmatch(pattern, label):
                    notes[table][next(iter(markers))].append((status, p["id"]))
                    found = True
        if not found:
            table = None
    return notes


def _parenthesized_units(text: str) -> set[Unit]:
    # Keep the printed thousands marker intact. Bare 000 outside a
    # parenthesized unit may be an identifier.
    units = set()
    for part in re.findall(r"\(([^()]+)\)", text):
        marked = re.sub(r"^000(?=\s|$)", VOCABULARY["thousands_marker"], part.strip())
        if unit := _unit(marked):
            units.add(unit)
    return units


def _section_unit(fact: Record) -> Unit | None:
    """Only inherit a matching unit on both margins of the nearest heading."""
    labels = fact.get("section_labels", [])
    if not labels:
        return None
    nearest = max(h["row"] for h in labels)
    units = [_parenthesized_units(h["value"]) for h in labels if h["row"] == nearest]
    if len(units) == 2 and len(units[0]) == 1 and units[0] == units[1]:
        return next(iter(units[0]))
    return None


def _measurement(fact: Record, labels: list[str], context_units: dict[Unit, str]) -> None:
    choices: dict[Unit, str] = {}
    for source, texts in (("column", fact["column_path"]), ("row", labels)):
        for text in texts:
            if unit := _unit(text):
                choices[unit] = source
                continue
            if _MIXED_CURRENCY.search(text):
                return
            for unit in _parenthesized_units(text):
                choices[unit] = source
    if fact["value"].strip().endswith(("%", "٪")):
        choices = {Unit("percent", 1): "cell"}
    elif fact.get("unit") in {"%", "٪"} or any(s.lstrip().startswith(("%", "٪")) for s in labels):
        choices = {
            Unit("percent", 1): "column" if "%" in normalize_for_search(" ".join(fact["column_path"])) else "row"
        }
    elif not choices:
        if re.search(VOCABULARY["rate_pattern"], normalize_for_search(" ".join([*labels, *fact["column_path"]]))):
            return
        choices = context_units
        if not choices and not fact.get("unit") and (unit := _section_unit(fact)):
            choices = {unit: "section"}
        if not choices and (unit := _unit(fact.get("unit", ""))):
            choices = {unit: "table"}
    # Combine a row scale with a single printed unit, never two distinct
    # units or conflicting multipliers. A count heading alone cannot turn
    # a rate, ratio or index into a count.
    scales = {u.scale for u in choices if not u.code}
    if scales:
        if len(scales) != 1 or re.search(
            VOCABULARY["rate_pattern"], normalize_for_search(" ".join([*labels, *fact["column_path"]]))
        ):
            return
        scale = next(iter(scales))
        typed = {u for u in choices if u.code} or set(context_units)
        if typed:
            if len(typed) != 1:
                return
            base = next(iter(typed))
            if base.scale not in (1, scale) or base.code == "percent":
                return
            choices = {Unit(base.code, scale): choices[Unit("", scale)]}
    if len(choices) != 1:
        return
    unit, source = next(iter(choices.items()))
    kind = unit.code or "scale"
    if unit.code in UNIT_RULES["currencies"]:
        fact["currency"] = unit.code
        kind = "currency"
    with localcontext() as ctx:
        ctx.prec = defaults.NORMALIZATION_PRECISION
        value = Decimal(fact["numeric_value"]) * unit.scale
    explicit = source in {"column", "row", "cell"} and (unit.code or unit.scale != 1) and fact.get("unit") not in {"%", "٪"}
    if kind == "currency" or explicit:
        fact["unit"] = unit.label("ar")
    else:
        fact.setdefault("unit", unit.label("ar"))
    fact.update(
        unit_kind=kind,
        unit_ar=unit.label("ar"),
        unit_en=unit.label("en"),
        unit_source=source,
        scale=unit.scale,
        normalized_value=format(value, "f"),
    )


def enrich_facts(passages: list[Record], facts: list[Record], tables: list[Record]) -> None:
    released = {p["id"]: p for p in passages if not p.get("requires_review")}
    paired = _paired_subjects(facts, {t["id"]: len(t["column_paths"]) for t in tables})
    inferred = {t["id"]: t.get("inferred_label_columns", []) for t in tables}
    units = {}
    scoped = {}
    inside = defaultdict(list)
    for table in tables:
        # An in-grid unit may occupy a separate merged row above the body.
        # Only use labels that also survived in released row context.
        row = next((released[pid] for pid in table["passage_ids"] if pid in released), None)
        if not row:
            continue
        for r in table["context_rows"]:
            label = " ".join(v.strip() for v in table["cells"][r] if v.strip())
            if label not in row.get("row_context", []):
                continue
            location = (table["page"], f"{table['locator']}:row:{r}")
            if unit := _unit(label):
                units[location] = unit
            elif specifics := _scoped_units(label):
                scoped[location] = specifics
            else:
                continue
            inside[table["id"]].append(location)
    for p in released.values():
        if p["role"] not in {"unit", "caption", "text"} or len(p["text"]) > _UNIT_CONTEXT_LIMIT:
            continue
        location = (p["page"], p["locator"])
        if unit := _unit(p["text"]):
            units[location] = unit
        elif specifics := _scoped_units(p["text"]):
            scoped[location] = specifics
    notes = _notes(passages)
    for fact in facts:
        p = released.get(fact["passage_id"])
        if p and fact.get("period_label"):
            fact.update(source_page=p["source_page"], citation=p["citation"])
        if not p or "numeric_value" not in fact:
            continue
        fact.update(source_page=p["source_page"], citation=p["citation"])
        labels = _labels(fact)
        # One inferred edge must not suppress the opposite language when
        # both labels survived on this exact row.
        if p["id"] in paired and not any("source_line" in x for x in fact.get("row_labels", [])) and (
            not labels or fact.get("entity_column") in inferred[fact["table_id"]]
            or any(
                f["column"] == fact.get("entity_column") and f["row"] == fact.get("entity_row")
                for f in paired[p["id"]]
            )
        ):
            labels = [f["value"] for f in paired[p["id"]]]
            fact["subject_fact_ids"] = [f["id"] for f in paired[p["id"]]]
            fact["row_labels"] = [
                {"row": f["row"], "column": f["column"], "value": f["value"]} for f in paired[p["id"]]
            ]
        _subjects(fact, labels)
        if labels and all(re.fullmatch(r"\s*\d+\s*(?:[-–]\s*\d+|\+)\s*", x) for x in labels):
            fact.update(subject_ar=labels[0], subject_en=labels[0])
        # Overprinted text can duplicate every glyph on both edges.
        if len(labels) == 2 and all(re.fullmatch(r"(?:(\w)\1){4,}", s) for s in labels):
            pair = [s[::2] for s in labels]
            if {s.casefold() for s in pair} in ({"total", "الجملة"}, {"total", "الإجمالي"}):
                _subjects(fact, pair)
        locators = [*p.get("context_locators", []), p.get("unit_locator")]
        locations = [(p["page"], loc) for loc in locators]
        locations.extend(inside[fact["table_id"]])
        context_units = {units[key]: key[1] for key in locations if key in units}
        if any(key in scoped for key in locations):
            scopes = {_SCOPE.get(normalize_for_search(s)) for label in fact["column_path"] for s in label.splitlines()}
            specific = {
                unit: key[1] for key in locations for scope, unit in scoped.get(key, {}).items() if scope in scopes
            }
            context_units = specific or context_units
        _measurement(fact, labels, {} if "measure_row" in fact else context_units)
        markers = _markers(" ".join(fact["column_path"]))
        if len(markers) == 1:
            marker = markers.pop()
            years = {
                int(match[1])
                for label in fact["column_path"]
                if (match := re.fullmatch(r"(" + YEAR_PATTERN + r")", normalize_for_search(_MARK.sub("", label))))
            }
            if len(years) == 1:
                fact.setdefault("year", years.pop())
            matches = notes.get(fact["table_id"], {}).get(marker, [])
            if len({status for status, _ in matches}) == 1:
                fact.update(data_status=matches[0][0], status_marker=marker, status_passage_id=matches[0][1])
