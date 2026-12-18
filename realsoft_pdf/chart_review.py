"""Read-only checks of individual points on charts that failed whole-chart verification."""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import Any

from . import defaults
from .book import search_key
from .currencies import MENTION
from .digits import normalize_digits
from .resources import VOCABULARY, YEAR_PATTERN
from .semantic_facts import printed_currency
from .statistical_checks import literal_number, year

_TABLE_SEARCH_PAGES = 10

_MIN_TRAJECTORY_POINTS = 3
_MIN_TRAJECTORY_AGREEMENT = 0.6

Record = dict[str, Any]


def _name(raw: str) -> str:
    return re.sub(r"[\W_]+", "", search_key(re.sub(r"^[IVX]+\.\s+", "", raw)))


def _ref(t: Record, row: int, col: int) -> Record:
    return {"locator": t["locator"], "table_id": t["id"], "row": row, "column": col, "value": t["cells"][row][col]}


def _years(line: Record, periods: list[str], tables: list[Record], figure: Record) -> list[Record]:
    """Only compare the same named metric, period and scale. Require a unique matching trajectory."""
    name = _name(line.get("possible_label") or line.get("label", "").split("/")[-1])
    estimates = line.get("estimates", [])
    tolerance = line.get("resolution")
    if not name or not tolerance or len(estimates) != len(periods):
        return []
    options = {}
    target = printed_currency(figure["text"])
    if not target and MENTION.search(figure["text"]):
        return []
    for table in tables:
        distance = abs(table["page"] - figure["page"])
        caption = " ".join([*table.get("caption_text", []), table.get("unit_label", "")])
        source = printed_currency(caption)
        if not source and MENTION.search(caption):
            continue
        divisor = 1
        if source and target:
            if source[1].code != target[1].code or target[1].scale % source[1].scale:
                continue
            divisor = target[1].scale // source[1].scale
        elif distance > 1:
            continue
        for r, row in enumerate(table["cells"]):
            if not row or _name(row[0]) != name:
                continue
            candidate = []
            for c, path in enumerate(table["column_paths"]):
                if c >= len(row) or "%" in "".join(path) or "٪" in "".join(path):
                    continue
                years = [str(year(v)) for v in path if year(v)]
                if len(years) != 1 or years[0] not in periods or (v := literal_number(row[c])) is None:
                    continue
                i = periods.index(years[0])
                agrees = abs(float(v) / divisor - estimates[i]) <= tolerance
                candidate.append(
                    {
                        "category": years[0],
                        "status": "consistent" if agrees else "conflict",
                        "source": _ref(table, r, c),
                        "divisor": divisor,
                    }
                )
            if len(candidate) < _MIN_TRAJECTORY_POINTS or sum(
                p["status"] == "consistent" for p in candidate
            ) < _MIN_TRAJECTORY_AGREEMENT * len(candidate):
                continue
            for point in candidate:
                options.setdefault(point["category"], []).append(point)
    return [values[0] for values in options.values() if len(values) == 1]


def _movement_rows(rows: list[list[str]], airport: int, passengers: bool) -> tuple[int, int] | None:
    """Identify a printed arrivals/departures pair without crossing an airport boundary."""
    first = airport + 1
    if passengers:
        heading = None
        for index in range(first, len(rows)):
            if not rows[index]:
                continue
            label = rows[index][0]
            if VOCABULARY["airport"] in search_key(label):
                break
            if _name(label) == VOCABULARY["passengers"]:
                if heading is not None:
                    return None
                heading = index
        if heading is None:
            return None
        first = heading + 1
    pair = (first, first + 1)
    if pair[-1] >= len(rows):
        return None
    for index, key in zip(pair, ("arrival", "departure"), strict=True):
        if len(rows[index]) < 2 or _name(rows[index][0]).rstrip("s") != VOCABULARY[key]:
            return None
    return pair


def _airport(figure: Record, line: Record, periods: list[str], tables: list[Record]) -> list[Record]:
    """Compare the separately reported arrivals and departures. Never assume transit is included."""
    text = search_key(figure["text"])
    if VOCABULARY["airport"] not in text or not line.get("legend") or not line.get("resolution"):
        return []
    label = _name(line["label"].split("/")[-1])
    if not label:
        return []
    passengers = VOCABULARY["passengers"] in text and VOCABULARY["thousands_marker"] in text
    if not passengers and VOCABULARY["flights"] not in text:
        return []
    candidates = []
    for t in tables:
        period = str(t.get("reference_year", ""))
        if (
            period not in periods
            or len(t["column_paths"]) < 2
            or t["column_paths"][1] != [VOCABULARY["total_heading"]]
            or VOCABULARY["international_flights"] not in search_key(" ".join(t.get("caption_text", [])))
        ):
            continue
        rows = t["cells"]
        for i, row in enumerate(rows):
            if not row or not _name(row[0]).startswith(label) or VOCABULARY["airport"] not in search_key(row[0]):
                continue
            pair = _movement_rows(rows, i, passengers)
            if not pair:
                continue
            values = [literal_number(rows[j][1]) for j in pair]
            if None in values or len(line.get("estimates", [])) != len(periods):
                continue
            divisor = defaults.THOUSANDS_PER_MILLION if passengers else 1
            delta = abs(float(sum(values)) / divisor - line["estimates"][periods.index(period)])
            candidates.append(
                dict(
                    category=period,
                    status="consistent" if delta <= line["resolution"] else "conflict",
                    operation="arrivals_plus_departures",
                    divisor=divisor,
                    operands=[_ref(t, j, 1) for j in pair],
                )
            )
    return candidates if len(candidates) == 1 else []


def _section_shares(points: list[Record], period: str, tables: list[Record]) -> None:
    """Keep SITC-derived shares distinct from the numbers printed on the pie."""
    options = [
        t
        for t in tables
        if VOCABULARY["sitc"] in search_key(" ".join(t.get("caption_text", [])))
        and len(t["column_paths"]) >= 5
        and VOCABULARY["import"] in search_key(" ".join(t["column_paths"][1])).split()
        and VOCABULARY["year"] in search_key(" ".join(t["column_paths"][-2])).split()
    ]
    if len(options) != 1:
        return
    table = options[0]
    sections = {}
    label = ""
    for i, row in enumerate(table["cells"]):
        if len(row) < 5:
            return
        if row[0].strip():
            label = search_key(row[0])
        if str(year(row[-2])) != period:
            continue
        code = re.findall(r"\b\d\b", label)
        key = "total" if label == "total" else code[0] if len(code) == 1 else ""
        value = literal_number(row[1])
        if not key or key in sections or value is None or value < 0:
            return
        sections[key] = (value, i)
    total = sections.pop("total", None)
    if (
        not total
        or not total[0]
        or set(sections) != set(VOCABULARY["section_codes"])
        or sum(x for x, _ in sections.values()) != total[0]
    ):
        return
    # SITC section numbers, independent of visual order and language.
    names = VOCABULARY["section_aliases"]
    keys = [names.get(re.sub("[^a-z]", "", p["category"].casefold())) for p in points]
    if set(keys) != set(names.values()) or len(set(keys)) != len(keys):
        return
    for point, key in zip(points, keys, strict=True):
        group = sorted(set(sections) - set(keys)) if key == "other" else [key]
        amount = sum(sections[k][0] for k in group)
        share = (amount * defaults.PERCENT / total[0]).quantize(Decimal("0.1"))
        point.update(
            derived_share=str(share),
            denominator=_ref(table, total[1], 1),
            operands=[_ref(table, sections[k][1], 1) for k in group],
        )
        if point["printed"]:
            point["status"] = "consistent" if literal_number(point["printed"]) == share else "conflict"


def _pie(f: Record, line: Record, categories: list[str], tables: list[Record]) -> list[Record]:
    periods = set(re.findall(r"\b" + YEAR_PATTERN + r"\b", normalize_digits(f["text"])))
    points = []
    for category, value in zip(categories, line.get("values", [])):
        point = {"category": category, "printed": value, "status": "printed" if value else "missing_label"}
        if any(normalize_digits(str(d["category"])) == category for d in line.get("discrepancies", [])):
            point["status"] = "conflict"
        points.append(point)
    if len(periods) == 1 and VOCABULARY["imports_by_sitc"] in search_key(f["text"]):
        _section_shares(points, periods.pop(), tables)
        return points
    if len(periods) != 1 or VOCABULARY["imports_by_region"] not in search_key(f["text"]):
        return points
    period = periods.pop()
    captions = {t["id"]: search_key(" ".join(t.get("caption_text", []))) for t in tables}
    for point in points:
        matches = []
        for t in tables:
            title = captions[t["id"]] + " " + captions.get(t.get("part", {}).get("previous_table_id"), "")
            if (
                VOCABULARY["imports"] not in title
                or not t["column_paths"]
                or t["column_paths"][0] != [VOCABULARY["region_country"]]
            ):
                continue
            for r, row in enumerate(t["cells"]):
                if not row or not (m := re.fullmatch(r"\d+\s+([A-Za-z ]+)(?:\s*\(.*\))?", row[0])):
                    continue
                if m[1].strip().casefold() not in search_key(point["category"]):
                    continue
                for pct, amount in t.get("percentage_pairs", []):
                    if str(year(t["column_paths"][amount][0])) == period and literal_number(row[pct]) is not None:
                        matches.append(_ref(t, r, pct))
        if len(matches) == 1:
            point["source"] = matches[0]
            if point["printed"]:
                point["status"] = (
                    "consistent"
                    if literal_number(matches[0]["value"]) == literal_number(point["printed"])
                    else "conflict"
                )
    return points


def point_audit(figure: Record, tables: list[Record]) -> Record:
    """Retain supporting cells only in review metadata. Never write model text into retrieval."""
    chart = figure.get("chart_data", {})
    categories = [normalize_digits(str(c)) for c in chart.get("categories", [])]
    nearby = [t for t in tables if not t["requires_review"] and abs(t["page"] - figure["page"]) <= _TABLE_SEARCH_PAGES]
    traces = []
    for line in chart.get("series", []):
        if line.get("kind") == "pie":
            points = _pie(figure, line, categories, nearby)
        elif line.get("method") == "source_table":
            points = [
                dict(category=cat, status="table_reference", source=ref)
                for cat, ref in zip(categories, line.get("sources", []))
            ]
        else:
            points = _airport(figure, line, categories, nearby) or _years(line, categories, nearby, figure)
        index = {p["category"]: p for p in points}
        traces.append(
            {
                "label": line.get("label", ""),
                "points": [index.get(c, dict(category=c, status="unsupported")) for c in categories],
            }
        )
    return {
        "review_only": True,
        "series": traces,
        "counts": dict(Counter(p["status"] for t in traces for p in t["points"])),
    }
