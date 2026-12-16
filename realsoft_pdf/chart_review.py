"""Read-only checks of individual points on charts that failed whole-chart verification."""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import Any

from .book import search_key
from .statistical_checks import literal_number, year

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
    for table in tables:
        distance = abs(table["page"] - figure["page"])
        caption = search_key(" ".join(table.get("caption_text", [])))
        outlet = (
            "customs outlets" in caption
            and "(000)" in caption
            and name in {"sea", "land", "air"}
            and "mn.r.o" in search_key(figure["text"]).replace(" ", "")
        )
        if distance > 1 and not outlet:
            continue
        divisor = 1000 if outlet else 1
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
            if len(candidate) < 3 or sum(p["status"] == "consistent" for p in candidate) < 0.6 * len(candidate):
                continue
            for point in candidate:
                options.setdefault(point["category"], []).append(point)
    return [values[0] for values in options.values() if len(values) == 1]


def _airport(figure: Record, line: Record, periods: list[str], tables: list[Record]) -> list[Record]:
    """Compare the separately reported arrivals and departures. Never assume transit is included."""
    text = search_key(figure["text"])
    if "airport" not in text or not line.get("legend") or not line.get("resolution"):
        return []
    label = _name(line["label"].split("/")[-1])
    passengers = "passengers" in text and "(000)" in text
    if not passengers and "flights" not in text:
        return []
    candidates = []
    for t in tables:
        period = str(t.get("reference_year", ""))
        if (
            period not in periods
            or len(t["column_paths"]) < 2
            or t["column_paths"][1] != ["Total"]
            or "international flights" not in search_key(" ".join(t.get("caption_text", [])))
        ):
            continue
        rows = t["cells"]
        for i, row in enumerate(rows):
            if not row or not _name(row[0]).startswith(label) or "airport" not in search_key(row[0]):
                continue
            a = i + (4 if passengers else 1)
            if a + 1 >= len(rows) or (passengers and _name(rows[a - 1][0]) != "passengers"):
                continue
            if not all(
                len(rows[j]) > 1 and _name(rows[j][0]).rstrip("s") == key
                for j, key in ((a, "arrival"), (a + 1, "departure"))
            ):
                continue
            values = [literal_number(rows[j][1]) for j in (a, a + 1)]
            if None in values or len(line.get("estimates", [])) != len(periods):
                continue
            divisor = 1000 if passengers else 1
            delta = abs(float(sum(values)) / divisor - line["estimates"][periods.index(period)])
            candidates.append(
                dict(
                    category=period,
                    status="consistent" if delta <= line["resolution"] else "conflict",
                    operation="arrivals_plus_departures",
                    divisor=divisor,
                    operands=[_ref(t, j, 1) for j in (a, a + 1)],
                )
            )
    return candidates if len(candidates) == 1 else []


def _section_shares(points: list[Record], period: str, tables: list[Record]) -> None:
    """Keep SITC-derived shares distinct from the numbers printed on the pie."""
    options = [
        t
        for t in tables
        if "sitc" in search_key(" ".join(t.get("caption_text", [])))
        and len(t["column_paths"]) >= 5
        and "import" in search_key(" ".join(t["column_paths"][1])).split()
        and "year" in search_key(" ".join(t["column_paths"][-2])).split()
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
        or set(sections) != set("0123456789")
        or sum(x for x, _ in sections.values()) != total[0]
    ):
        return
    # SITC section numbers, independent of visual order and language.
    names = {
        "foodliveanimal": "0",
        "chemicals": "5",
        "manufgoods": "6",
        "machtranspequip": "7",
        "miscmanuf": "8",
        "others": "other",
    }
    keys = [names.get(re.sub("[^a-z]", "", p["category"].casefold())) for p in points]
    if set(keys) != set(names.values()) or len(set(keys)) != len(keys):
        return
    for point, key in zip(points, keys, strict=True):
        group = sorted(set(sections) - set(keys)) if key == "other" else [key]
        amount = sum(sections[k][0] for k in group)
        share = (amount * 100 / total[0]).quantize(Decimal("0.1"))
        point.update(
            derived_share=str(share),
            denominator=_ref(table, total[1], 1),
            operands=[_ref(table, sections[k][1], 1) for k in group],
        )
        if point["printed"]:
            point["status"] = "consistent" if literal_number(point["printed"]) == share else "conflict"


def _pie(f: Record, line: Record, categories: list[str], tables: list[Record]) -> list[Record]:
    periods = set(re.findall(r"\b(?:19|20)\d{2}\b", f["text"]))
    points = []
    for category, value in zip(categories, line.get("values", [])):
        point = {"category": category, "printed": value, "status": "printed" if value else "missing_label"}
        if any(d["category"] == category for d in line.get("discrepancies", [])):
            point["status"] = "conflict"
        points.append(point)
    if len(periods) == 1 and "imports by sitc" in search_key(f["text"]):
        _section_shares(points, periods.pop(), tables)
        return points
    if len(periods) != 1 or "imports by region" not in search_key(f["text"]):
        return points
    period = periods.pop()
    captions = {t["id"]: search_key(" ".join(t.get("caption_text", []))) for t in tables}
    for point in points:
        matches = []
        for t in tables:
            title = captions[t["id"]] + " " + captions.get(t.get("part", {}).get("previous_table_id"), "")
            if "imports" not in title or not t["column_paths"] or t["column_paths"][0] != ["Region/Country"]:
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
    categories = chart.get("categories", [])
    nearby = [t for t in tables if not t["requires_review"] and abs(t["page"] - figure["page"]) <= 10]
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
