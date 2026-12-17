"""Conservative enrichment of released statistical cells, without another parse."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, localcontext
from functools import lru_cache
from typing import Any, NamedTuple

from .book import normalize_for_search

Record = dict[str, Any]
_SCALES = {
    1: ("", ""),
    1000: ("ألف", "thousand"),
    1000000: ("مليون", "million"),
    1000000000: ("مليار", "billion"),
}
_NAMES = {
    "OMR": ("ريال عماني", "OMR"),
    "USD": ("دولار أمريكي", "USD"),
    "JOD": ("دينار أردني", "JOD"),
    "AED": ("درهم إماراتي", "AED"),
    "SAR": ("ريال سعودي", "SAR"),
    "count": ("عدد", "count"),
    "percent": ("%", "%"),
    "ton": ("طن", "ton"),
    "kg": ("كغ", "kg"),
    "km": ("كم", "km"),
    "MW": ("ميجاوات", "MW"),
    "MWh": ("ميجاوات ساعة", "MWh"),
    "": ("", ""),
}
_ALIASES = {
    "OMR": r"omr|r\s*o|ر\s*ع|ريال عماني|ريالات عمانية|omani rials?",
    "USD": r"usd|us dollars?|دولار امريكي",
    "JOD": r"jod|دينار اردني|jordanian dinars?",
    "SAR": r"sar|ريال سعودي|saudi riyals?",
    "AED": r"aed|درهم اماراتي|uae dirhams?",
    "count": r"عدد|no|count|number",
    "percent": r"%|percent(?:age)?|بالمائة|بالمئة|نسبة مئوية",
    "ton": r"طن|(?:metric )?ton(?:ne)?s?",
    "kg": r"kg|كغ",
    "km": r"km|كم",
    "MW": r"mw|ميجاوات",
    "MWh": r"mwh|ميجاوات ساعة",
}
_SCALE_ALIASES = {
    1000: r"الف|الاف|thousands?|\(000\)",
    1000000: r"مليون|ملايين|millions?|mn",
    1000000000: r"مليار|مليارات|billions?|bn",
}
_PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(f"(?P<u{i}>{pattern})" for i, pattern in {**_ALIASES, **_SCALE_ALIASES}.items())
    + r")(?!\w)"
)
_MARK = re.compile(r"⁽([⁰¹²³⁴⁵⁶⁷⁸⁹]+)⁾|\((\d{1,2})\)|([⁰¹²³⁴⁵⁶⁷⁸⁹]+)|(\*{1,2})")
_STATUS = {
    "provisional": r"provisional|preliminary|مبدئي[ةه]?|اولي[ةه]?",
    "revised": r"revised|مراجع[ةه]?|معدل[ةه]?|منقح[ةه]?",
    "updated": r"updated|محدث[ةه]?",
}


class Unit(NamedTuple):
    code: str
    scale: int

    def label(self, lang: int) -> str:
        return " ".join(filter(None, (_SCALES[self.scale][lang], _NAMES[self.code][lang])))


@lru_cache(maxsize=1024)
def _unit(text: str) -> Unit | None:
    """Require a whole unit expression. Never interpret a currency word in a title alone."""
    text = normalize_for_search(text).replace(".", "").replace("(000)", " (000) ").strip()
    text = re.sub(r"^(?:unit|الوحدة)\s*[:\-]\s*", "", text)
    matches = {m.lastgroup[1:] for m in _PATTERN.finditer(text)}
    codes = {key for key in matches if not key.isdigit()}
    scales = {int(key) for key in matches if key.isdigit()}
    if not matches or len(codes) > 1 or len(scales) > 1 or _PATTERN.sub("", text).strip(" ()/-"):
        return None
    if "percent" in codes and scales:
        return None
    return Unit(next(iter(codes), ""), next(iter(scales), 1))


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


_SCOPE = {
    "القيمة": "value",
    "value": "value",
    "الوزن": "weight",
    "weight": "weight",
    "الكمية": "quantity",
    "quantity": "quantity",
}


def _scoped_units(text: str) -> dict[str, Unit]:
    found = {}
    for line in re.split(r"[\n،,;؛]",text):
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
            label = re.sub(r"^(?:بيانات|ارقام|data)\s+", "", label)
            for status, pattern in _STATUS.items():
                if re.fullmatch(pattern, label):
                    notes[table][next(iter(markers))].append((status, p["id"]))
                    found = True
        if not found:
            table = None
    return notes


def _measurement(fact: Record, labels: list[str], defaults: dict[Unit, str]) -> None:
    choices: dict[Unit, str] = {}
    for source, texts in (("column", fact["column_path"]), ("row", labels)):
        for text in texts:
            if unit := _unit(text):
                choices[unit] = source
                continue
            if re.search(r"\b(?:USD|OMR|AED|JOD|SAR)\b.*[/+]", text, re.I):
                return
            for part in re.findall(r"\(([^()]+)\)", text):
                if unit := _unit(part):
                    choices[unit] = source
    if fact["value"].strip().endswith(("%", "٪")):
        choices = {Unit("percent", 1): "cell"}
    elif fact.get("unit") in {"%", "٪"} or any(s.lstrip().startswith(("%","٪")) for s in labels):
        choices = {
            Unit("percent", 1): "column" if "%" in normalize_for_search(" ".join(fact["column_path"])) else "row"
        }
    elif not choices:
        if re.search(
            r"\b(?:rate|ratio|index|نسبة|معدل|مؤشر)\b", normalize_for_search(" ".join([*labels, *fact["column_path"]]))
        ):
            return
        choices = defaults
        if not choices and (unit := _unit(fact.get("unit", ""))):
            choices = {unit: "table"}
    if len(choices) != 1:
        return
    unit, source = next(iter(choices.items()))
    kind = unit.code or "scale"
    if unit.code in {"OMR", "USD", "SAR", "AED", "JOD"}:
        fact["currency"] = unit.code
        kind = "currency"
    with localcontext() as ctx:
        ctx.prec = 60  # literal_number accepts at most 40 characters
        value = Decimal(fact["numeric_value"]) * unit.scale
    if source in {"column","row","cell"} and unit.code and fact.get("unit") not in {"%","٪"}:
        fact["unit"]=unit.label(0)
    else:
        fact.setdefault("unit", unit.label(0))
    fact.update(
        unit_kind=kind,
        unit_ar=unit.label(0),
        unit_en=unit.label(1),
        unit_source=source,
        scale=unit.scale,
        normalized_value=format(value, "f"),
    )


def enrich_facts(passages: list[Record], facts: list[Record], tables: list[Record]) -> None:
    released = {p["id"]: p for p in passages if not p.get("requires_review")}
    paired = _paired_subjects(facts, {t["id"]: len(t["column_paths"]) for t in tables})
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
        if p["role"] not in {"unit", "caption", "text"} or len(p["text"]) > 160:
            continue
        location = (p["page"], p["locator"])
        if unit := _unit(p["text"]):
            units[location] = unit
        elif specifics := _scoped_units(p["text"]):
            scoped[location] = specifics
    notes = _notes(passages)
    for fact in facts:
        p = released.get(fact["passage_id"])
        if not p or "numeric_value" not in fact:
            continue
        fact.update(source_page=p["source_page"], citation=p["citation"])
        labels = _labels(fact)
        if not labels and p["id"] in paired:
            labels = [f["value"] for f in paired[p["id"]]]
            fact["subject_fact_ids"] = [f["id"] for f in paired[p["id"]]]
        _subjects(fact, labels)
        locators = [*p.get("context_locators", []), p.get("unit_locator")]
        locations = [(p["page"], loc) for loc in locators]
        locations.extend(inside[fact["table_id"]])
        defaults = {units[key]: key[1] for key in locations if key in units}
        if any(key in scoped for key in locations):
            scopes = {_SCOPE.get(normalize_for_search(s)) for label in fact["column_path"] for s in label.splitlines()}
            specific = {
                unit: key[1] for key in locations for scope, unit in scoped.get(key, {}).items() if scope in scopes
            }
            defaults = specific or defaults
        _measurement(fact, labels, defaults)
        markers = _markers(" ".join(fact["column_path"]))
        if len(markers) == 1:
            marker = markers.pop()
            years = {
                int(match[1])
                for label in fact["column_path"]
                if (match := re.fullmatch(r"((?:19|20)\d{2})", normalize_for_search(_MARK.sub("", label))))
            }
            if len(years) == 1:
                fact.setdefault("year", years.pop())
            matches = notes.get(fact["table_id"], {}).get(marker, [])
            if len({status for status, _ in matches}) == 1:
                fact.update(data_status=matches[0][0], status_marker=marker, status_passage_id=matches[0][1])
